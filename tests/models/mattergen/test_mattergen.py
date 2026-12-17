"""Tests of the MatterGen port that need neither its weights nor its code.

The outputs were compared with MatterGen itself on the published weights; here a small
random model checks the structure, the symmetries and the conversions.
"""

import pytest
import torch
import yaml
from ase.build import bulk
from click.testing import CliRunner
from torch_geometric.data import Batch

from agedi import convert_mattergen, load_diffusion, load_mattergen, sample
from agedi.api.mattergen import MATTERGEN_ELEMENTS, _build
from agedi.cli.main import cli
from agedi.data import AtomsGraph
from agedi.diffusion.noisers.types import LogLinearNoiseSchedule
from agedi.models.mattergen import MatterGenTimeConditioning, TypesScore
from agedi.models.mattergen.graph import capped_edges, symmetric_edges
from agedi.models.mattergen.translator import TIME
from agedi.models.graph_translator import SCALAR

WIDTH = 16


def make_config():
    return {
        "lightning_module": {
            "diffusion_module": {
                "corruption": {
                    "discrete_corruptions": {"atomic_numbers": {}},
                    "sdes": {
                        "cell": {
                            "vpsde_config": {
                                "beta_max": 20,
                                "beta_min": 0.1,
                                "limit_density": 0.05771451654022283,
                                "limit_var_scaling_constant": 0.25,
                            }
                        },
                        "pos": {"sigma_max": 5.0},
                    },
                },
                "model": {
                    "hidden_dim": WIDTH,
                    "gemnet": {
                        "cutoff": 5.0,
                        "emb_size_atom": WIDTH,
                        "emb_size_edge": WIDTH,
                        "max_cell_images_per_dim": 5,
                        "max_neighbors": 20,
                        "num_blocks": 2,
                    },
                },
            }
        }
    }


def make_checkpoint():
    """A random checkpoint in MatterGen's format, from the inverse renaming."""
    torch.manual_seed(0)
    state = {}
    for key, value in _build(make_config()).score_model.state_dict().items():
        if ".radial_basis." in key:
            continue
        name = key.replace("representation.", "gemnet.").replace(
            "heads.2.net", "fc_atom"
        )
        if name.startswith("fc_atom") or name == "gemnet.atom_emb.weight":
            value = value.roll(-1, 0)
        name = name.replace("atom_emb.weight", "atom_emb.embeddings.weight")
        state["diffusion_module.model." + name] = value
    # Parts that AGeDi ignores.
    for name in (
        "noise_level_encoding.div_term",
        "gemnet.radial_basis.rbf.offset",
        "gemnet.out_blocks.0.seq_energy.0.linear.weight",
        "gemnet.out_blocks.0.dense_rbf.linear.weight",
    ):
        state["diffusion_module.model." + name] = torch.zeros(1)
    return {"state_dict": state, "config": make_config()}


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "last.ckpt"
    torch.save(make_checkpoint(), path)
    return path


@pytest.fixture
def diffusion(checkpoint):
    return load_mattergen(checkpoint, device="cpu")


def make_batch(time=0.3, dtype=torch.double):
    structures = [
        bulk("NaCl", "rocksalt", a=5.6),
        bulk("Cu", "fcc", a=3.6, cubic=True),
        # One atom per cell: its neighbours are all images of itself.
        bulk("Al", "bcc", a=3.0),
    ]
    for seed, atoms in enumerate(structures):
        atoms.rattle(0.1, seed=seed)
    batch = Batch.from_data_list(
        [AtomsGraph.from_atoms(a, 5.0, dtype) for a in structures]
    )
    batch.time = torch.full((batch.num_nodes, 1), time, dtype=dtype)
    return batch


def scores(diffusion, batch):
    with torch.no_grad():
        out = diffusion.score_model.double()(batch)
    return out.frac_score, out.cell_score, out.x_score


def test_weights_are_renamed_and_renumbered(checkpoint, diffusion):
    raw = torch.load(checkpoint, weights_only=True)["state_dict"]
    embedding = raw["diffusion_module.model.gemnet.atom_emb.embeddings.weight"]
    bias = raw["diffusion_module.model.fc_atom.bias"]
    network, head = diffusion.score_model.representation, diffusion.score_model.heads[2]
    # MatterGen: element Z in row Z - 1, the mask in row 100.
    assert torch.equal(network.atom_emb.weight[29], embedding[28])
    assert torch.equal(network.atom_emb.weight[0], embedding[100])
    assert torch.equal(head.net.bias[29], bias[28])
    assert torch.equal(head.net.bias[0], bias[100])


@pytest.mark.parametrize("change", ["missing", "unknown", "conditional"])
def test_checkpoints_that_do_not_fit_are_rejected(tmp_path, change):
    data = make_checkpoint()
    prefix = "diffusion_module.model."
    if change == "missing":
        del data["state_dict"][prefix + "gemnet.int_blocks.1.dense_ca.linear.weight"]
    elif change == "unknown":
        data["state_dict"][prefix + "gemnet.new.weight"] = torch.zeros(1)
    else:
        data["state_dict"][prefix + "property_embeddings_adapt.x.weight"] = torch.zeros(
            1
        )
    torch.save(data, tmp_path / "bad.ckpt")
    with pytest.raises(ValueError, match="does not fit|unconditional"):
        load_mattergen(tmp_path / "bad.ckpt", device="cpu")


def test_converted_directory_gives_the_same_model(checkpoint, diffusion, tmp_path):
    path = convert_mattergen(checkpoint, tmp_path / "model")
    loaded = load_diffusion(path, device="cpu")
    for a, b in zip(scores(diffusion, make_batch()), scores(loaded, make_batch())):
        assert torch.equal(a, b)
    assert loaded.n_atoms_distribution == diffusion.n_atoms_distribution
    assert yaml.safe_load((path / "hparams.yaml").read_text())
    with pytest.raises(FileExistsError):
        convert_mattergen(checkpoint, path)


def test_command_line(checkpoint, tmp_path):
    target = tmp_path / "model"
    result = CliRunner().invoke(
        cli, ["convert-mattergen", str(checkpoint), str(target)]
    )
    assert result.exit_code == 0, result.output
    assert (target / "checkpoints" / "last_model.ckpt").exists()


def test_structures_in_a_batch_are_independent(diffusion):
    frac, cell, types = scores(diffusion, make_batch())
    single = Batch.from_data_list([make_batch().to_data_list()[0]])
    single.time = torch.full((2, 1), 0.3, dtype=torch.double)
    frac_1, cell_1, types_1 = scores(diffusion, single)
    assert torch.allclose(frac[:2], frac_1)
    assert torch.allclose(cell[:1], cell_1)
    assert torch.allclose(types[:2], types_1)


def test_translation_and_permutation(diffusion):
    reference = scores(diffusion, make_batch())
    batch = make_batch()
    batch.frac = (batch.frac + torch.tensor([0.13, 0.27, 0.41], dtype=torch.double)) % 1
    batch.update_graph()
    for a, b in zip(reference, scores(diffusion, batch)):
        assert torch.allclose(a, b)


def test_cell_score_is_symmetric(diffusion):
    cell = scores(diffusion, make_batch())[1]
    assert cell.abs().max() > 0
    assert torch.allclose(cell, cell.transpose(1, 2))


def test_edges_are_the_nearest_and_come_in_opposite_pairs():
    batch = make_batch()
    cell = batch.cell.view(-1, 3, 3)
    size = batch.n_atoms.view(-1)
    every = capped_edges(batch.pos, cell, size, 5.0, 10_000, 5)
    capped = capped_edges(batch.pos, cell, size, 5.0, 20, 5)

    def length(source, target, shifts):
        offsets = torch.einsum("ei,eij->ej", shifts.double(), cell[batch.batch[target]])
        return (batch.pos[source] + offsets - batch.pos[target]).norm(dim=-1)

    # The uncapped list is AGeDi's neighbour list.
    assert len(every[0]) == batch.edge_index.shape[1]
    for atom in range(batch.num_nodes):
        expected = length(*every)[every[1] == atom].sort().values[:20]
        found = length(*capped)[capped[1] == atom].sort().values
        assert torch.allclose(found, expected)

    source, target, shifts = symmetric_edges(*capped)
    half = len(source) // 2
    assert torch.equal(source.roll(half), target)
    assert torch.equal(shifts.roll(half, 0), -shifts)


def test_flat_cells_do_not_need_infinitely_many_images():
    cell = torch.tensor([[[3.0, 0, 0], [0, 3.0, 0], [0, 0, 0]]])
    _, _, shifts = capped_edges(torch.zeros(1, 3), cell, torch.tensor([1]), 5.0, 50, 5)
    assert shifts.abs().max() <= 5


def test_isolated_atoms_give_finite_scores(diffusion):
    graph = AtomsGraph.from_atoms(bulk("Cu", "fcc", a=40.0), 5.0, torch.double)
    batch = Batch.from_data_list([graph])
    batch.time = torch.full((1, 1), 0.5, dtype=torch.double)
    frac, cell, types = scores(diffusion, batch)
    assert not frac.any() and not cell.any()
    assert torch.isfinite(types).all()


def test_time_encoding():
    t = torch.tensor([[0.25], [1.0]])
    c = MatterGenTimeConditioning(8).get_conditioning(t).squeeze(-1)
    rates = 10000.0 ** (-torch.arange(0, 8, 2) / 8)
    assert torch.allclose(c[:, 0::2], torch.sin(t * rates))
    assert torch.allclose(c[:, 1::2], torch.cos(t * rates))


def test_schedule_masks_a_linear_fraction():
    schedule = LogLinearNoiseSchedule(1e-3)
    t = torch.linspace(0, 1, 11, dtype=torch.double).requires_grad_()
    sigma = schedule.total_noise(t)
    assert torch.allclose(1 - torch.exp(-sigma), 0.999 * t)
    (rate,) = torch.autograd.grad(sigma.sum(), t)
    assert torch.allclose(schedule.rate_noise(t), rate)


def test_types_score_is_the_ratio_of_the_marginals():
    head = TypesScore(4, n_classes=6).double().train()
    features = torch.randn(3, 4, dtype=torch.double)
    t = torch.tensor([[0.01], [0.5], [1.0]], dtype=torch.double)
    score = head({SCALAR: features, TIME: t})
    masked = 0.999 * t
    p = torch.softmax(head.net(features)[:, 1:], dim=-1)
    assert torch.allclose(score[:, 1:].exp(), p * (1 - masked) / masked)


def test_excluded_elements_apply_in_evaluation_only():
    head = TypesScore(4, n_classes=6, allowed_elements=[1, 3])
    batch = {SCALAR: torch.randn(2, 4), TIME: torch.full((2, 1), 0.5)}
    allowed = torch.tensor([True, False, True, False, False])
    assert (head.eval()(batch)[:, 1:].exp()[:, ~allowed] < 1e-8).all()
    assert (head.train()(batch)[:, 1:].exp()[:, ~allowed] > 1e-8).all()


def test_sampling_generates_allowed_elements(diffusion):
    torch.manual_seed(0)
    atoms = sample(
        diffusion,
        n_samples=3,
        n_atoms="train",
        pbc=[True, True, True],
        steps=5,
        progress_bar=False,
    )
    assert len(atoms) == 3
    assert all(set(a.numbers) <= set(MATTERGEN_ELEMENTS) for a in atoms)


def test_all_parts_of_the_network_are_trained(diffusion):
    diffusion.train()
    batch = make_batch(dtype=torch.float)
    batch.x[0] = 1
    torch.manual_seed(0)
    batch.time = torch.full((batch.num_nodes, 1), 0.9)
    batch = diffusion.score_model(diffusion.forward_step(batch))
    sum(noiser.loss(batch) for noiser in diffusion.noisers).backward()
    without = [n for n, p in diffusion.named_parameters() if p.grad is None]
    assert not without
