import importlib.util

import pytest
import torch
from ase.build import bulk, fcc111
from torch_geometric.data import Batch

from agedi.api._registry import _build_score_components
from agedi.data import AtomsGraph
from agedi.models import ScoreModel
from agedi.models.conditionings import TimeConditioning
from agedi.models.graph_translator import degree_key

# Not importorskip: importing mace itself changes the environment, see below.
if importlib.util.find_spec("mace") is None:
    pytest.skip("needs mace-torch", allow_module_level=True)

NAME = "MACE"


def make_model(name, n_rbf=8):
    torch.manual_seed(0)
    conditioning = TimeConditioning()
    # e3nn stores its coupling coefficients in the default precision.
    torch.set_default_dtype(torch.double)
    try:
        translator, representation, heads = _build_score_components(
            name, 5.0, ("CellPositions", "Types"), 8, 2, 8 + conditioning.output_dim, n_rbf
        )
    finally:
        torch.set_default_dtype(torch.float)
    model = ScoreModel(translator, representation, [conditioning], heads).double()
    # The types head starts at zero, which would make its tests vacuous.
    torch.nn.init.normal_(model.heads[1].net.weight)
    return model


def structures():
    slab = fcc111("Au", (2, 2, 2), vacuum=5)
    slab.set_pbc(True)
    slab.numbers[:3] = 29
    crystal = bulk("Cu", "fcc", a=3.6, cubic=True)
    # One atom per cell: its neighbours are all images of itself.
    single = bulk("Al", "bcc", a=3.6)
    for seed, atoms in enumerate((slab, crystal, single)):
        atoms.rattle(0.1, seed=seed)
    return [slab, crystal, single]


def run(model, atoms_list, time=0.3):
    graphs = [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in atoms_list]
    batch = Batch.from_data_list(graphs)
    batch.time = torch.full((batch.num_nodes, 1), time, dtype=torch.double)
    out = model(batch)
    return out.pos_score.detach(), out.x_score.detach()


def to_batch(atoms_list):
    batch = Batch.from_data_list(
        [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in atoms_list]
    )
    batch.time = torch.full((batch.num_nodes, 1), 0.3, dtype=torch.double)
    return batch


def rotation():
    q, r = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))
    q = q * torch.sign(torch.diagonal(r))
    return q if torch.det(q) > 0 else -q


@pytest.fixture
def model():
    return make_model(NAME)


def test_rotating_atoms_and_cell_rotates_the_score(model):
    q = rotation()
    rotated = structures()
    for a in rotated:
        a.set_cell(a.cell.array @ q.numpy(), scale_atoms=True)

    pos, x = run(model, structures())
    pos_rotated, x_rotated = run(model, rotated)
    # An untrained MACE gives small scores, so compare on their own scale.
    scale = pos.abs().max()
    assert scale > 1e-6
    torch.testing.assert_close(pos_rotated / scale, pos @ q / scale, atol=1e-6, rtol=0)
    torch.testing.assert_close(x_rotated, x, atol=1e-11, rtol=1e-6)


def test_score_is_invariant_to_translation_and_wrapping(model):
    moved = structures()
    for a in moved:
        a.positions += [0.7, -1.3, 2.1]
        a.positions[0] += a.cell.array[0] - 2 * a.cell.array[1]

    for expected, actual in zip(run(model, structures()), run(model, moved)):
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-6)


def test_score_follows_atom_permutation(model):
    slab = structures()[0]
    order = torch.randperm(len(slab))
    for expected, actual in zip(run(model, [slab]), run(model, [slab[order.numpy()]])):
        torch.testing.assert_close(actual, expected[order], atol=1e-11, rtol=1e-6)


def test_structures_in_a_batch_are_independent(model):
    together = run(model, structures())
    slab, *others = structures()
    alone = run(model, [slab]), run(model, others)
    for i in range(2):
        torch.testing.assert_close(
            together[i], torch.cat([s[i] for s in alone]), atol=1e-11, rtol=1e-6
        )


def test_score_depends_on_time(model):
    early, late = run(model, structures(), 0.1), run(model, structures(), 0.9)
    assert not torch.allclose(early[0], late[0])


def test_every_parameter_is_trained(model):
    batch = Batch.from_data_list(
        [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in structures()]
    )
    batch.time = torch.full((batch.num_nodes, 1), 0.3, dtype=torch.double)
    out = model(batch)
    (out.pos_score.square().sum() + out.x_score.square().sum()).backward()
    unused = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert unused == []


def test_model_is_rebuilt_from_hparams(model):
    from hydra.utils import instantiate

    rebuilt = instantiate(model.get_hparams(), _convert_="all").double()
    rebuilt.load_state_dict(model.state_dict())
    for expected, actual in zip(run(model, structures()), run(rebuilt, structures())):
        torch.testing.assert_close(actual, expected)


def test_backbone_is_differentiable_in_positions(model):
    batch = Batch.from_data_list(
        [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in structures()[:2]]
    )
    pos = batch.pos.clone().requires_grad_()
    out = model.representation(model.translator.translate_input(batch, positions=pos))
    (grad,) = torch.autograd.grad(out["scalar_representation"].square().sum(), pos)
    assert grad.isfinite().all() and grad.abs().max() > 0


def test_unknown_head_is_rejected():
    with pytest.raises(ValueError, match="no score head"):
        _build_score_components(NAME, 5.0, ("nope",), 16, 1, 18, 8)


def test_score_is_smooth_when_a_neighbour_crosses_the_cutoff(model):
    from ase import Atoms

    def at(distance):
        a = Atoms("Cu3", [[0, 0, 0], [0, 2.5, 0], [distance, 0, 0]], cell=[30] * 3, pbc=True)
        return run(model, [a])[0]

    torch.testing.assert_close(at(5 - 1e-5), at(5 + 1e-5), atol=1e-11, rtol=0)


def test_coinciding_and_isolated_atoms_give_finite_scores(model):
    from ase import Atoms

    cell = dict(cell=[30] * 3, pbc=True)
    coinciding = Atoms("Cu3", [[0, 0, 0], [0, 0, 0], [2, 0, 0]], **cell)
    for score in run(model, [coinciding, Atoms("Cu", **cell)]):
        assert score.isfinite().all()


def test_non_periodic_structure_without_cell(model):
    from ase.build import molecule

    q = rotation()
    mol, rotated = molecule("CH3OH"), molecule("CH3OH")
    rotated.positions = rotated.positions @ q.numpy()
    pos, _ = run(model, [mol])
    torch.testing.assert_close(run(model, [rotated])[0], pos @ q, atol=1e-11, rtol=1e-6)


def test_hidden_degree_two_features_reach_the_score(model):
    before = run(model, structures())[0]
    # Remove the l=2 features that the first layer hands to the second.
    n = model.representation.n_atom_basis

    def drop_l2(module, args, output):
        assert output.shape[1] == n * (1 + 3 + 5)
        return torch.cat([output[:, : 4 * n], torch.zeros_like(output[:, 4 * n :])], 1)

    model.representation.products[0].register_forward_hook(drop_l2)
    assert not torch.allclose(run(model, structures())[0], before)


@pytest.mark.parametrize("head", [0, 1])
def test_every_layer_and_degree_reaches_every_head(model, head):
    batch = to_batch(structures())
    translated = model.translator.translate_input(batch)
    features = model.representation(translated)
    keys = [degree_key(degree) for degree in range(3)]
    n = model.representation.n_atom_basis
    for key in keys:
        assert features[key].shape[-1] == 2 * n
        features[key] = features[key].detach().requires_grad_()

    time = torch.zeros(batch.num_nodes, 2, dtype=torch.double)
    scalars = torch.cat([features[keys[0]], time], dim=1)
    score = model.heads[head]({**features, keys[0]: scalars})
    for grad in torch.autograd.grad(score.square().sum(), [features[k] for k in keys]):
        assert (grad.flatten(0, -2).abs().amax(0) > 0).all()


def test_active_parameters_are_those_with_a_gradient(model):
    # Without the single-atom crystal: its inversion symmetry makes the gradient of
    # the odd-degree weights of its element vanish.
    batch = Batch.from_data_list(
        [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in structures()[:2]]
    )
    batch.time = torch.full((batch.num_nodes, 1), 0.3, dtype=torch.double)
    out = model(batch)
    (out.pos_score.square().sum() + out.x_score.square().sum()).backward()

    backbone = model.representation
    with_gradient = sum(int((p.grad != 0).sum()) for p in backbone.parameters())
    n_elements = len(batch.x.unique())
    assert backbone.n_active_parameters(n_elements) == with_gradient


def test_features_stay_bounded_for_close_atoms(model):
    with torch.no_grad():
        for p in model.representation.products.parameters():
            p.mul_(10)
    batch = Batch.from_data_list(
        [AtomsGraph.from_atoms(a, 5.0, torch.double) for a in structures()]
    )
    # Squeeze the structures to a third of their size, keeping the neighbours.
    batch.cell = batch.cell / 3
    batch.shift_vectors = batch.shift_vectors / 3
    translated = model.translator.translate_input(batch, positions=batch.pos / 3)
    out = model.representation(translated)

    for features in (out["scalar_representation"], out["vector_representation"]):
        mean_square = features.flatten(1).square().sum(1) / features.shape[-1]
        assert mean_square.max() > 0.1 and mean_square.max() <= 1


def test_importing_mace_keeps_safe_checkpoint_loading():
    import subprocess
    import sys

    code = (
        "import os, agedi.models.mace;"
        "assert 'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD' not in os.environ"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
