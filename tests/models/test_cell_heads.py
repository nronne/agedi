"""Fractional-position and cell heads of GemNet, CSPNet and MACE.

Those of UMA are tested with its other heads, as they need another environment.
"""

import importlib.util

import numpy as np
import pytest
import torch
from ase import Atoms
from torch_geometric.data import Batch

from agedi.api import create_diffusion
from agedi.data import AtomsGraph
from agedi.diffusion.noisers import Cell, CellPositions, FractionalPositions, Types
from agedi.models.gemnet import GemNet
from agedi.models.graph_heads import to_fractional
from agedi.models.graph_translator import CELL, IDX_M

BACKBONES = ["GemNet", "CSPNet"]
# The directory tests/models/mace can pass for the package, but has no origin.
if getattr(importlib.util.find_spec("mace"), "origin", None) is not None:
    BACKBONES.append("MACE")
needs_mace = pytest.mark.skipif("MACE" not in BACKBONES, reason="needs mace-torch")


def make_model(name, dof="full"):
    torch.manual_seed(0)
    extent = {} if dof == "full" else {"extent_per_atom": 5.0}
    # e3nn stores its coupling coefficients in the default precision.
    torch.set_default_dtype(torch.double)
    try:
        diffusion = create_diffusion(
            model=name,
            noisers=[FractionalPositions(), Cell(dof=dof, **extent), Types()],
            feature_size=8 if name == "MACE" else 16,
            n_blocks=2, n_rbf=8, device="cpu",
        )
    finally:
        torch.set_default_dtype(torch.float)
    model = diffusion.score_model.double()
    torch.nn.init.normal_(model.heads[2].net.weight)
    return model


def structures(q=np.eye(3)):
    out = []
    for seed, n in enumerate((1, 3, 4)):
        rng = np.random.default_rng(seed)
        cell = np.diag([3.5, 4.0, 5.0]) + rng.normal(0, 0.3, (3, 3))
        # Symmetric, as the cells that the Cell noiser produces.
        cell = 0.5 * (cell + cell.T) @ q
        numbers = rng.choice([8, 22], n)
        out.append(Atoms(numbers, scaled_positions=rng.random((n, 3)), cell=cell, pbc=True))
    return out


def run(model, atoms_list):
    graphs = [AtomsGraph.from_atoms(a, 6.0, torch.double) for a in atoms_list]
    batch = Batch.from_data_list(graphs)
    batch.time = torch.full((batch.num_nodes, 1), 0.3, dtype=torch.double)
    return model(batch)


def rotation():
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))
    return q * torch.det(q)


@pytest.mark.parametrize("name", BACKBONES)
def test_shapes_and_symmetry(name):
    out = run(make_model(name), structures())
    assert out.frac_score.shape == (8, 3) and out.cell_score.shape == (3, 3, 3)
    assert out.frac_score.abs().max() > 1e-4 and out.cell_score.abs().max() > 1e-4
    torch.testing.assert_close(out.cell_score, out.cell_score.transpose(1, 2))


@pytest.mark.parametrize("name", BACKBONES)
def test_fractional_score_is_invariant_to_rotation(name):
    model, q = make_model(name), rotation()
    expected = run(model, structures()).frac_score
    actual = run(model, structures(q.numpy())).frac_score
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("name", [name for name in BACKBONES if name != "CSPNet"])
def test_cell_score_rotates_with_the_structure(name):
    model, q = make_model(name), rotation()
    if name == "MACE":
        # Its other term, a function of the cell, needs the cell to be symmetric.
        torch.nn.init.zeros_(model.heads[1].cell_net[-1].weight)
        torch.nn.init.zeros_(model.heads[1].cell_net[-1].bias)
    expected = run(model, structures()).cell_score
    actual = run(model, structures(q.numpy())).cell_score
    torch.testing.assert_close(actual, q.T @ expected @ q, atol=1e-8, rtol=1e-6)


def test_gemnet_cell_score_is_matter_gens_mean_over_edges():
    model = make_model("GemNet")
    outputs = []
    for block in model.representation.lattice_outputs:
        block.register_forward_hook(lambda module, args, out: outputs.append(out))
    out = run(model, structures())

    assert len(outputs) == 3
    phi = sum(outputs) @ model.heads[1].net.linear.weight[0]
    i, j = out.edge_index
    vec = out.pos[j] - out.pos[i] + out.shift_vectors
    vec = vec / vec.norm(dim=1, keepdim=True)
    for graph, score in enumerate(out.cell_score):
        edges = out.batch[i] == graph
        tensor = phi[edges].view(-1, 1, 1) * vec[edges].unsqueeze(2) * vec[edges].unsqueeze(1)
        torch.testing.assert_close(score, tensor.mean(0))


@pytest.mark.parametrize("dof, power", [("full", 1 / 3), ("inplane", 1 / 2)])
def test_cspnet_heads_are_diff_csps(dof, power):
    model = make_model("CSPNet", dof)
    out = run(model, structures())
    h = out.representation.scalar.squeeze(2)
    torch.testing.assert_close(out.frac_score, h @ model.heads[0].net.weight.T)
    for graph, n in enumerate((1, 3, 4)):
        matrix = model.heads[1].net(h[out.batch == graph].mean(0)).view(3, 3)
        noise = matrix @ out.cell.view(-1, 3, 3)[graph] / n**power
        torch.testing.assert_close(out.cell_score[graph], (noise + noise.T) / 2)


@pytest.mark.parametrize("name", BACKBONES)
def test_cell_score_distinguishes_lattice_vectors(name):
    cell = Atoms("Cu", cell=[3.0, 4.0, 5.0], pbc=True)
    diagonal = run(make_model(name), [cell]).cell_score[0].diagonal()
    assert (diagonal[0] - diagonal[1]).abs() > 1e-4


@pytest.mark.parametrize("name", BACKBONES)
def test_every_parameter_is_trained(name):
    model = make_model(name)
    out = run(model, structures())
    sum(out[f"{key}_score"].square().sum() for key in ("frac", "cell", "x")).backward()
    # MACE has weights for every element, also for those that do not occur here.
    parameters = (model.heads if name == "MACE" else model).named_parameters()
    unused = [n for n, p in parameters if p.grad is None or not p.grad.any()]
    assert unused == []


@pytest.mark.parametrize("name", BACKBONES)
def test_model_is_rebuilt_from_hparams(name):
    from hydra.utils import instantiate

    model = make_model(name)
    rebuilt = instantiate(model.get_hparams(), _convert_="all").double()
    rebuilt.load_state_dict(model.state_dict())
    expected, actual = run(model, structures()), run(rebuilt, structures())
    for key in ("frac_score", "cell_score"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("name", BACKBONES)
def test_frozen_cell_gets_a_zero_score(name):
    model = make_model(name, "frozen")
    assert not run(model, structures()).cell_score.any()
    assert list(model.heads[1].parameters()) == []
    # Angles to the cell would break the symmetry of clusters in a fixed box.
    assert not getattr(model.representation, "lattice", False)


@pytest.mark.parametrize("name", BACKBONES)
@pytest.mark.parametrize("shape", [(2, 2, 2), (0.1, 0.1, 0.1), (5, 5, 0.1), (5, 5, 1e-3)])
def test_scores_are_bounded_in_collapsed_cells(name, shape):
    atoms = structures()[2]
    usual = run(make_model(name), [atoms])
    atoms.set_cell(np.diag(shape), scale_atoms=True)
    collapsed = run(make_model(name), [atoms])
    for key in ("frac_score", "cell_score"):
        assert collapsed[key].isfinite().all()
        assert collapsed[key].abs().max() < 50 * usual[key].abs().max()


def test_gemnet_features_are_bounded_in_dense_structures():
    """The loss spiked by orders of magnitude before the sums were bounded."""
    torch.manual_seed(0)
    kwargs = {"n_atom_basis": 16, "n_interactions": 1, "n_rbf": 8, "avg_num_neighbors": 5.0}
    plain = GemNet(**kwargs).double()
    bounded = GemNet(**kwargs, lattice=True).double()
    scales = {}
    for key, backbone in (("plain", plain), ("bounded", bounded)):
        backbone.interactions[0].atom_update.register_forward_hook(
            lambda module, args, out, key=key: scales.update({key: args[-1]})
        )
        atoms = structures()[2]
        atoms.set_cell(np.eye(3) * 2.5, scale_atoms=True)
        batch = Batch.from_data_list([AtomsGraph.from_atoms(atoms, 6.0, torch.double)])
        backbone(make_model("GemNet").translator.translate_input(batch))
    assert (scales["bounded"] < 0.3 * scales["plain"]).all()


def test_conversion_to_fractional_coordinates():
    vectors = torch.randn(4, 3, dtype=torch.double)
    cell = torch.tensor(np.array(structures()[2].cell)).unsqueeze(0)
    batch = {CELL: cell, IDX_M: torch.zeros(4, dtype=torch.long)}
    exact = vectors @ torch.linalg.inv(cell[0])
    error = (to_fractional(vectors, batch) - exact).abs().max()
    assert error < 0.04 * exact.abs().max()

    batch[CELL] = torch.zeros_like(cell)
    assert not to_fractional(vectors, batch).any()


@pytest.mark.parametrize("name", BACKBONES)
def test_cell_works_with_cartesian_positions_only_if_frozen(name):
    noisers = [CellPositions(), Cell(dof="frozen")]
    create_diffusion(model=name, noisers=noisers, feature_size=8, n_blocks=1, device="cpu")
    with pytest.raises(ValueError, match="cannot be combined"):
        create_diffusion(
            model=name, noisers=[CellPositions(), Cell()],
            feature_size=8, n_blocks=1, device="cpu",
        )


@pytest.mark.parametrize("name", BACKBONES)
@pytest.mark.parametrize("dof", ["full", "inplane"])
def test_train_save_load_sample(tmp_path, monkeypatch, name, dof):
    from agedi.functional import load_diffusion, sample, train_from_atoms

    # Starting data-loading processes takes much longer than the training.
    monkeypatch.setattr("agedi.api.dataset.min", lambda *_: 0, raising=False)
    data = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        cell = np.diag([4.0, 4.5, 12.0])
        cell[0, 1] = 0.3
        frac = rng.random((2 + seed % 2, 3))
        data.append(Atoms("C" * len(frac), scaled_positions=frac, cell=cell, pbc=True))
        data[-1].numbers[0] = 8
    train_from_atoms(
        data, model=name, noisers=["FractionalPositions", "Cell", "Types"], cell_dof=dof,
        feature_size=8, n_blocks=1, batch_size=4, epochs=1,
        log_dir=str(tmp_path), accelerator="cpu",
    )
    model = load_diffusion(next(tmp_path.rglob("hparams.yaml")).parent, device="cpu")
    torch.manual_seed(0)
    for sampler in ("em", "heun"):
        out = sample(
            model, n_samples=4, batch_size=2, steps=10, n_atoms="train", sampler=sampler
        )
        assert len(out) == 4
        for atoms in out:
            assert np.isfinite(atoms.positions).all() and atoms.cell.volume != 0
            assert set(atoms.numbers) <= {6, 8}
            if dof == "inplane":
                np.testing.assert_allclose(atoms.cell[2], [0, 0, 12.0], rtol=1e-6)


@needs_mace
def test_equivariant_cell_score_restores_cells_beyond_the_cutoff():
    """Where no atoms interact, the score must still depend on the cell."""
    model = make_model("MACE")
    scores = []
    for side in (20.0, 40.0):
        out = run(model, [Atoms("Cu", cell=[side, side, side + 5], pbc=True)])
        assert out.edge_index.shape[1] == 0
        scores.append(out.cell_score[0])
    assert (scores[0] - scores[1]).abs().max() > 1e-2
    assert (scores[0][0, 0] - scores[0][2, 2]).abs() > 1e-3


@needs_mace
def test_equivariant_cell_score_follows_a_permutation_of_the_axes():
    """Exchanging the axes keeps the cell symmetric, so both terms must follow."""
    model, p = make_model("MACE"), torch.eye(3, dtype=torch.double)[[1, 2, 0]]
    permuted = structures()
    for a in permuted:
        a.positions = a.positions @ p.numpy()
        a.cell = p.numpy().T @ np.array(a.cell) @ p.numpy()
    expected = p.T @ run(model, structures()).cell_score @ p
    actual = run(model, permuted).cell_score
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-6)


@needs_mace
def test_equivariant_cell_score_contains_the_edge_tensors():
    """Degree two becomes ``r r^T - 1/3``, in the components of the cell."""
    from agedi.models._e3nn import o3

    head = make_model("MACE").heads[1]
    r = torch.nn.functional.normalize(torch.randn(3, dtype=torch.double), dim=0)
    y = o3.spherical_harmonics(2, r, normalize=False, normalization="component")
    matrix = torch.einsum("m,abm->ab", y / 5**0.5, head._to_matrix)
    expected = torch.outer(r, r) - torch.eye(3, dtype=torch.double) / 3
    torch.testing.assert_close(matrix, expected, atol=1e-7, rtol=1e-6)


@needs_mace
def test_equivariant_inplane_cell_score_ignores_the_vacuum():
    model = make_model("MACE", "inplane")
    scores = []
    for height in (20.0, 30.0):
        atoms = Atoms("CC", positions=[[0, 0, 9], [1.2, 1, 9.5]], cell=[3, 4, height], pbc=True)
        scores.append(run(model, [atoms]).cell_score[0, :2, :2])
    torch.testing.assert_close(scores[0], scores[1], atol=1e-8, rtol=1e-6)
