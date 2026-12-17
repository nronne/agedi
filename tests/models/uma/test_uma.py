"""Tests of the UMA backbone with a small, randomly initialised trunk.

The pretrained weights are gated, so they are not used here.
"""

import importlib.util
from functools import partial

import pytest
import torch
from ase.build import bulk, fcc111
from torch_geometric.data import Batch

from agedi.data import AtomsGraph
from agedi.models import ScoreModel
from agedi.models.conditionings import TimeConditioning
from agedi.models.graph_translator import degree_key

if importlib.util.find_spec("fairchem") is None:
    pytest.skip("needs fairchem-core", allow_module_level=True)

from agedi.api import register_model  # noqa: E402
from agedi.api._registry import _build_score_components, uma_factory  # noqa: E402
from agedi.models.uma import UMA, UMATranslator  # noqa: E402

CONFIG = {
    "model": "escnmd_moe_backbone",
    "num_experts": 4,
    "use_composition_embedding": True,
    "sphere_channels": 16,
    "edge_channels": 16,
    "hidden_channels": 16,
    "num_distance_basis": 16,
    "num_layers": 2,
    "lmax": 2,
    "mmax": 2,
    "cutoff": 5.0,
    "ff_type": "spectral",
    "chg_spin_emb_type": "rand_emb",
    "dataset_mapping": {name: name for name in ("omat", "oc20", "omol")},
    # As in the released models, which predict conservative forces.
    "direct_forces": False,
    "regress_forces": True,
}


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """A checkpoint in fairchem's format, whose averaged weights differ."""
    from fairchem.core.units.mlip_unit.api.inference import MLIPInferenceCheckpoint

    torch.manual_seed(0)
    config = {
        "_target_": "fairchem.core.models.base.HydraModel",
        "backbone": CONFIG,
        "heads": {"energy": {"module": "fairchem.core.models.uma.escn_md.MLP_EFS_Head"}},
        "model_id": "UMA-S-1.2.1",
    }
    from hydra.utils import instantiate

    model = instantiate(config)
    averaged = torch.optim.swa_utils.AveragedModel(model)
    raw = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for p in averaged.module.parameters():
            p.mul_(1.5)
    path = tmp_path_factory.mktemp("uma") / "tiny.pt"
    torch.save(
        MLIPInferenceCheckpoint(
            model_config=config,
            model_state_dict=raw,
            ema_state_dict=averaged.state_dict(),
            tasks_config=[],
        ),
        path,
    )
    return str(path), averaged.module.backbone.state_dict()


def make_model(checkpoint, trainable=True, type_map=None):
    from agedi.diffusion.noisers import CellPositions, Types

    torch.manual_seed(0)
    conditioning = TimeConditioning()
    register_model("tiny", partial(uma_factory, checkpoint=checkpoint[0], trainable=trainable))
    translator, representation, heads = _build_score_components(
        "tiny", 5.0, [CellPositions(), Types(type_map=type_map)], 8, 2,
        8 + conditioning.output_dim, 30,
    )
    model = ScoreModel(translator, representation, [conditioning], heads).double()
    torch.nn.init.normal_(model.heads[1].net.weight)
    return model


@pytest.fixture
def model(checkpoint):
    return make_model(checkpoint)


def structures():
    slab = fcc111("Au", (2, 2, 2), vacuum=5)
    slab.set_pbc(True)
    slab.numbers[:3] = 29
    crystal = bulk("Cu", "fcc", a=3.6, cubic=True)
    for seed, atoms in enumerate((slab, crystal)):
        atoms.rattle(0.1, seed=seed)
    return [slab, crystal]


def to_batch(atoms_list):
    batch = Batch.from_data_list(
        [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in atoms_list]
    )
    batch.time = torch.full((batch.num_nodes, 1), 0.3, dtype=torch.double)
    return batch


def run(model, atoms_list):
    out = model(to_batch(atoms_list))
    return out.pos_score.detach(), out.x_score.detach()


def test_averaged_weights_are_loaded(checkpoint):
    uma = UMA.from_checkpoint(checkpoint[0])
    for name, value in uma.trunk.state_dict().items():
        assert torch.equal(value, checkpoint[1][name]), name
    assert uma.trunk.model_id == "UMA-S-1.2.1"


def test_rotating_atoms_and_cell_rotates_the_score(model):
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))
    q = q * torch.det(q).sign()
    rotated = structures()
    for a in rotated:
        a.set_cell(a.cell.array @ q.numpy(), scale_atoms=True)
    pos, x = run(model, structures())
    pos_rotated, x_rotated = run(model, rotated)
    assert pos.abs().max() > 1e-3
    torch.testing.assert_close(pos_rotated, pos @ q, atol=1e-6, rtol=0)
    torch.testing.assert_close(x_rotated, x, atol=1e-6, rtol=0)


def test_score_is_invariant_to_translation_and_wrapping(model):
    moved = structures()
    for a in moved:
        a.positions += [0.7, -1.3, 2.1]
        a.positions[0] += a.cell.array[0]
    for expected, actual in zip(run(model, structures()), run(model, moved)):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


def test_structures_in_a_batch_are_independent(model):
    together = run(model, structures())
    alone = [run(model, [a]) for a in structures()]
    for i in range(2):
        torch.testing.assert_close(
            together[i], torch.cat([s[i] for s in alone]), atol=1e-6, rtol=0
        )


def test_type_indices_are_read_as_their_elements(checkpoint):
    plain = make_model(checkpoint, type_map=None)
    compact = make_model(checkpoint, type_map=[0, 29, 79])
    numbers, indices = to_batch(structures()), to_batch(structures())
    indices.x = torch.where(indices.x == 29, 1, 2)

    expected = plain.translator.translate_input(numbers)
    for batch in (indices, numbers):
        translated = compact.translator.translate_input(batch)
        assert torch.equal(translated["_atomic_numbers"], numbers.x)
    out = [plain.representation(t)["scalar_representation"] for t in (expected, translated)]
    torch.testing.assert_close(*out)


def test_masked_type_stays_masked():
    batch = to_batch(structures())
    batch.x = torch.zeros_like(batch.x)
    translated = UMATranslator(type_map=[0, 29, 79]).translate_input(batch)
    assert (translated["_atomic_numbers"] == 0).all()


@pytest.mark.parametrize("trainable", [True, False])
def test_only_a_trainable_trunk_is_updated(checkpoint, trainable):
    model = make_model(checkpoint, trainable=trainable)
    model.train()
    assert model.representation.trunk.training is trainable
    out = model(to_batch(structures()))
    out.pos_score.square().sum().backward()

    updated = [p.grad is not None for p in model.representation.trunk.parameters()]
    assert any(updated) is trainable
    assert all(p.grad.any() for p in model.heads[0].parameters())


def test_model_is_rebuilt_without_the_checkpoint(model):
    import yaml
    from hydra.utils import instantiate

    hparams = yaml.safe_load(yaml.safe_dump(model.get_hparams()))
    rebuilt = instantiate(hparams, _convert_="all").double()
    rebuilt.load_state_dict(model.state_dict())
    model.eval()
    rebuilt.eval()
    for expected, actual in zip(run(model, structures()), run(rebuilt, structures())):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("head", [0, 1])
def test_every_feature_of_the_trunk_reaches_every_head(model, head):
    batch = to_batch(structures())
    features = model.representation(model.translator.translate_input(batch))
    keys = [degree_key(degree) for degree in range(3)]
    for key in keys:
        assert features[key].shape[-1] == CONFIG["sphere_channels"]
        features[key] = features[key].detach().requires_grad_()

    time = torch.zeros(batch.num_nodes, 2, dtype=torch.double)
    scalars = torch.cat([features[keys[0]], time], dim=1)
    score = model.heads[head]({**features, keys[0]: scalars})
    for grad in torch.autograd.grad(score.square().sum(), [features[k] for k in keys]):
        assert (grad.flatten(0, -2).abs().amax(0) > 0).all()


def test_forward_leaves_the_batch_positions_alone(model):
    batch = to_batch(structures())
    model(batch)
    assert not batch.pos.requires_grad


def test_coinciding_and_isolated_atoms_give_finite_scores(model):
    from ase import Atoms

    cell = dict(cell=[30] * 3, pbc=True)
    coinciding = Atoms("Cu3", [[0, 0, 0], [0, 0, 0], [2, 0, 0]], **cell)
    for score in run(model, [coinciding, Atoms("Cu", **cell)]):
        assert score.isfinite().all()


def test_other_cutoff_is_rejected(checkpoint):
    with pytest.raises(ValueError, match="cutoff"):
        uma_factory(6.0, (), 8, 2, 10, 30, checkpoint=checkpoint[0])


def test_unknown_task_is_rejected(checkpoint):
    with pytest.raises(ValueError, match="task"):
        UMA.from_checkpoint(checkpoint[0], task="nope")


def make_conditioned_model(checkpoint, trainable):
    from agedi.diffusion.noisers import CellPositions, Types

    register_model("tiny", partial(uma_factory, checkpoint=checkpoint[0], trainable=trainable))
    conditioning = TimeConditioning()
    translator, representation, heads = _build_score_components(
        "tiny", 5.0, [CellPositions(), Types()], 8, 2, 8 + conditioning.output_dim, 30,
        conditioning_input="backbone",
    )
    return ScoreModel(translator, representation, [conditioning], heads).double()


def features(model, time):
    batch = to_batch(structures())
    batch.time = torch.full_like(batch.time, time)
    return model(batch).representation.scalar


@pytest.mark.parametrize("trainable", [True, False])
def test_time_enters_the_trunk_starting_from_the_pretrained_one(checkpoint, trainable):
    model = make_conditioned_model(checkpoint, trainable)
    pretrained = UMA.from_checkpoint(checkpoint[0]).double()
    expected = pretrained(model.translator.translate_input(to_batch(structures())))
    out = features(model, 0.3)
    torch.testing.assert_close(out.squeeze(-1), expected[degree_key(0)])

    out.square().sum().backward()
    weight = model.representation.conditioning.weight
    assert weight.grad.abs().max() > 0
    with torch.no_grad():
        weight.sub_(weight.grad / weight.grad.norm())
    assert not torch.allclose(features(model, 0.3), features(model, 0.6))
    assert not model.representation.trunk.sphere_embedding._forward_hooks


@pytest.mark.parametrize("trainable", [True, False])
def test_cell_and_fractional_heads(checkpoint, trainable):
    from agedi.diffusion.noisers import Cell, FractionalPositions, Types

    torch.manual_seed(0)
    conditioning = TimeConditioning()
    register_model("tiny", partial(uma_factory, checkpoint=checkpoint[0], trainable=trainable))
    torch.set_default_dtype(torch.double)
    try:
        translator, representation, heads = _build_score_components(
            "tiny", 5.0, [FractionalPositions(), Cell(), Types()], 8, 2,
            8 + conditioning.output_dim, 30,
        )
    finally:
        torch.set_default_dtype(torch.float)
    model = ScoreModel(translator, representation, [conditioning], heads).double()
    torch.nn.init.normal_(model.heads[2].net.weight)
    # The term that is a function of the cell needs a symmetric cell, which a rotated
    # structure does not have; leave it out of the comparison.
    cell_net = model.heads[1].cell_net
    original = cell_net[-1].weight.data.clone(), cell_net[-1].bias.data.clone()
    torch.nn.init.zeros_(cell_net[-1].weight)
    torch.nn.init.zeros_(cell_net[-1].bias)

    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))
    q = q * torch.det(q).sign()
    rotated = structures()
    for a in rotated:
        a.set_cell(a.cell.array @ q.numpy(), scale_atoms=True)
    out, out_rotated = model(to_batch(structures())), model(to_batch(rotated))
    assert out.cell_score.shape == (2, 3, 3) and out.cell_score.abs().max() > 1e-3
    for key, expected in (
        ("frac_score", out.frac_score),
        ("cell_score", q.T @ out.cell_score @ q),
        ("x_score", out.x_score),
    ):
        torch.testing.assert_close(out_rotated[key], expected, atol=1e-6, rtol=1e-6)

    cell_net[-1].weight.data, cell_net[-1].bias.data = original
    out = model(to_batch(structures()))
    sum(out[f"{key}_score"].square().sum() for key in ("frac", "cell", "x")).backward()
    assert all(p.grad is not None and p.grad.any() for p in model.heads.parameters())
    assert any(p.grad is not None for p in model.representation.parameters()) == trainable
