"""Tests for the FractionalPositions and Cell noisers and their heads."""

import math

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from schnetpack.representation import PaiNN
from torch_geometric.data import Batch

from agedi.api._registry import _cell_kwargs_from_data
from agedi.data import AtomsGraph
from agedi.diffusion.distributions.wrapped import wrap_unit, wrapped_normal_score
from agedi.diffusion.noisers import Cell, CellPositions, FractionalPositions, Types
from agedi.diffusion.sdes import VE, VP
from agedi.functional import create_diffusion, sample, train_from_atoms
from agedi.api.sampling import sample_n_atoms
from agedi.models.schnetpack import NormalizedPaiNN
from agedi.utils.lattice import free_components, symmetrize_cell

SAMPLERS = ["em", "ancestral", "pc", "heun", "ddim", "heun_ode"]


def crystal(n=3, seed=0, cell=None):
    rng = np.random.default_rng(seed)
    if cell is None:
        cell = np.diag([4.0, 5.0, 6.0]) + rng.normal(0, 0.3, (3, 3))
    return Atoms(
        numbers=rng.choice([8, 22, 38], n),
        scaled_positions=rng.random((n, 3)),
        cell=cell,
        pbc=True,
    )


def sheet(n=3, seed=0, c=18.0):
    """2D structure: a and b in the xy plane, c along z."""
    rng = np.random.default_rng(seed)
    cell = np.zeros((3, 3))
    cell[:2, :2] = [[3.2, 0.4], [-1.5, 2.9]] + rng.normal(0, 0.1, (2, 2))
    cell[2, 2] = c
    frac = rng.random((n, 3))
    frac[:, 2] = 0.5 + 0.1 * (frac[:, 2] - 0.5)
    return Atoms("C" * n, scaled_positions=frac, cell=cell, pbc=True)


def make_batch(structures, t=0.5):
    batch = Batch.from_data_list([AtomsGraph.from_atoms(a) for a in structures])
    batch.time = torch.full((batch.x.shape[0], 1), t)
    return batch


def rotation(seed=0, about_z=False):
    if about_z:
        c, s = math.cos(0.7), math.sin(0.7)
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def torus_distance(a, b):
    d = a - b
    return (d - d.round()).abs().max()


def rotated(atoms, q):
    out = atoms.copy()
    out.set_cell(np.asarray(atoms.cell) @ q, scale_atoms=False)
    out.positions = atoms.positions @ q
    return out


# ----------------------------------------------------------------------
# Wrapped normal
# ----------------------------------------------------------------------


@pytest.mark.parametrize("sigma", [0.02, 0.2, 0.49, 0.51, 0.8, 3.0])
def test_wrapped_score_matches_converged_sum(sigma):
    x = torch.linspace(-0.97, 1.96, 50, dtype=torch.float64).view(-1, 1)
    mean = torch.full_like(x, 0.3)
    k = torch.arange(-60, 61, dtype=torch.float64)
    y = x.clone().requires_grad_()
    log_p = torch.logsumexp(-((y - mean + k) ** 2) / (2 * sigma**2), dim=-1)
    exact = torch.autograd.grad(log_p.sum(), y)[0]
    got = wrapped_normal_score(x, mean, torch.full_like(x, sigma))
    torch.testing.assert_close(got, exact, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("sigma", [0.05, 0.3, 0.7])
def test_wrapped_score_is_periodic_per_component(sigma):
    x = torch.rand(20, 3, dtype=torch.float64)
    mean = torch.rand(20, 3, dtype=torch.float64)
    s = torch.full((20, 1), sigma, dtype=torch.float64)
    reference = wrapped_normal_score(x, mean, s)
    for axis in range(3):
        shift = torch.zeros(3, dtype=torch.float64)
        shift[axis] = 1.0
        torch.testing.assert_close(wrapped_normal_score(x + shift, mean, s), reference)
        torch.testing.assert_close(wrapped_normal_score(x, mean - shift, s), reference)


def test_wrap_unit_excludes_one():
    x = wrap_unit(torch.tensor([-1e-9, 1.0, 2.25, -0.25]))
    assert (x >= 0).all() and (x < 1).all()


# ----------------------------------------------------------------------
# FractionalPositions
# ----------------------------------------------------------------------


@pytest.mark.parametrize("t", [0.0, 0.3, 1.0])
def test_frac_samples_are_in_unit_cell(t):
    batch = make_batch([crystal(4, i) for i in range(50)], t)
    FractionalPositions().noise(batch)
    assert (batch.frac >= 0).all() and (batch.frac < 1).all()
    torch.testing.assert_close(batch.pos, batch.frac_to_pos(batch.frac))


def test_frac_noise_scales_with_atom_count():
    noiser = FractionalPositions()
    sigma = noiser._sigma(make_batch([crystal(1), crystal(8)], 0.4), torch.full((9, 1), 0.4))
    torch.testing.assert_close(sigma[0] / sigma[-1], torch.tensor([2.0]))


def test_frac_rejects_unsuitable_input():
    with pytest.raises(ValueError, match="variance-exploding"):
        FractionalPositions(sde=VP())
    atoms = crystal()
    atoms.pbc = [True, True, False]
    with pytest.raises(ValueError, match="periodic"):
        FractionalPositions().noise(make_batch([atoms]))


def test_frac_frozen_atoms_do_not_move():
    batch = make_batch([crystal(4)], 0.8)
    batch.mask_pos = torch.tensor([True, False, True, False])
    before = batch.frac.clone()
    noiser = FractionalPositions()
    noiser.noise(batch)
    moved = (batch.frac - before).abs().amax(-1) > 0
    assert moved.tolist() == [False, True, False, True]
    assert not batch.frac_noise[[0, 2]].any()
    batch["frac_score"] = torch.randn(4, 3)
    before = batch.frac.clone()
    noiser.denoise(batch, torch.tensor(0.01), last=False)
    assert torch.equal(batch.frac[[0, 2]], before[[0, 2]])


# ----------------------------------------------------------------------
# Cell
# ----------------------------------------------------------------------


def test_symmetrize_cell():
    cell = torch.tensor(np.stack([np.asarray(crystal(seed=i).cell) for i in range(5)]))
    sym, rot = symmetrize_cell(cell)
    torch.testing.assert_close(sym, sym.transpose(1, 2))
    torch.testing.assert_close(sym @ rot, cell)
    torch.testing.assert_close(sym @ sym, cell @ cell.transpose(1, 2))
    turned, _ = symmetrize_cell(cell @ torch.tensor(rotation()))
    torch.testing.assert_close(turned, sym)


def cell_noiser(dof):
    if dof == "inplane":
        return Cell(dof=dof, extent_per_atom=3.0, height=18.0)
    return Cell(dof=dof)


@pytest.mark.parametrize("dof", ["full", "inplane"])
def test_noising_the_cell_keeps_frac_and_rebuilds_edges(dof):
    make = crystal if dof == "full" else sheet
    batch = make_batch([make(seed=i) for i in range(4)], 0.6)
    frac, edges, cell = batch.frac.clone(), batch.edge_index.clone(), batch.cell.clone()
    cell_noiser(dof).noise(batch)
    batch.update_graph()
    assert not torch.allclose(cell, batch.cell)
    assert torus_distance(batch.frac, frac) < 1e-5
    assert edges.shape != batch.edge_index.shape or not torch.equal(edges, batch.edge_index)


def test_full_cell_stays_symmetric():
    batch = make_batch([crystal(seed=i) for i in range(4)], 0.6)
    noiser = Cell()
    noiser.noise(batch)
    noise = torch.randn(4, 3, 3)
    batch["cell_score"] = noise + noise.transpose(1, 2)
    noiser.denoise(batch, torch.tensor(0.01), last=False)
    cell = batch.cell.view(-1, 3, 3)
    assert torch.equal(cell, cell.transpose(1, 2))


@pytest.mark.parametrize("step", ["noise", "denoise", "probability_flow_step"])
def test_inplane_keeps_c_exactly(step):
    batch = make_batch([sheet(seed=i, c=15.0 + i) for i in range(4)], 0.6)
    noiser = cell_noiser("inplane")
    before = batch.cell.view(-1, 3, 3).clone()
    batch["cell_score"] = torch.randn(4, 3, 3)
    if step == "noise":
        noiser.noise(batch)
    elif step == "denoise":
        noiser.denoise(batch, torch.tensor(0.01), last=False)
    else:
        noiser.probability_flow_step(batch, torch.tensor(0.01))
    after = batch.cell.view(-1, 3, 3)
    assert torch.equal(after[:, 2], before[:, 2])
    assert torch.equal(after[:, :2, 2], before[:, :2, 2])
    assert not torch.allclose(after[:, :2, :2], before[:, :2, :2])


def test_frozen_cell_is_bit_identical():
    batch = make_batch([crystal(seed=i) for i in range(3)], 0.6)
    noiser = Cell(dof="frozen")
    cell, pos = batch.cell.clone(), batch.pos.clone()
    noiser.noise(batch)
    batch["cell_score"] = torch.randn(3, 3, 3)
    noiser.denoise(batch, torch.tensor(0.01), last=False)
    assert torch.equal(batch.cell, cell) and torch.equal(batch.pos, pos)
    assert noiser.loss(batch) == 0


def test_inplane_rejects_tilted_cell():
    with pytest.raises(ValueError, match="xy plane"):
        cell_noiser("inplane").noise(make_batch([crystal()]))
    with pytest.raises(ValueError, match="extent_per_atom"):
        Cell(dof="inplane")


@pytest.mark.parametrize("dof, d", [("full", 3), ("inplane", 2)])
def test_cell_prior(dof, d):
    noiser = cell_noiser(dof)
    cells = []
    for _ in range(3000):
        graph = AtomsGraph.empty()
        graph.n_atoms = torch.tensor([[8]])
        noiser.initialize_graph(graph)
        cells.append(graph.cell)
    cells = torch.stack(cells)
    side = (8 * noiser.extent_per_atom) ** (1 / d)
    mean = torch.eye(d) * side
    torch.testing.assert_close(cells.mean(0)[:d, :d], mean, atol=0.03 * side, rtol=0)
    std = torch.full((d, d), 0.1932 * side)
    torch.testing.assert_close(cells.std(0)[:d, :d], std, atol=0.01 * side, rtol=0)
    if dof == "inplane":
        assert (cells[:, 2] == torch.tensor([0, 0, 18.0])).all()


def test_default_prior_std_matches_mattergen():
    # 0.5 n^(1/3) Å at MatterGen's MP-20 density.
    noiser = Cell(extent_per_atom=1 / 0.05771451654022283)
    side = noiser.extent_per_atom ** (1 / 3)
    assert noiser.relative_std * side == pytest.approx(0.5, rel=1e-3)


def test_forward_marginal_at_t1_is_the_prior():
    batch = make_batch([crystal(4, seed=i) for i in range(400)], 1.0)
    noiser = Cell()
    noiser.noise(batch)
    values = noiser._encode(batch, batch.cell.view(-1, 3, 3))
    assert values.mean(0).abs().max() < 0.2
    assert (values.std(0) - 1).abs().max() < 0.15


# ----------------------------------------------------------------------
# Both
# ----------------------------------------------------------------------


@pytest.mark.parametrize("dof", ["full", "inplane"])
def test_vanishing_step_is_the_identity(dof):
    make = crystal if dof == "full" else sheet
    batch = make_batch([make(seed=i) for i in range(4)], 0.3)
    frac, cell = FractionalPositions(), cell_noiser(dof)
    cell.noise(frac.noise(batch))
    before = batch.frac.clone(), batch.cell.clone()
    batch["frac_score"], batch["cell_score"] = torch.randn(12, 3), torch.randn(4, 3, 3)
    for noiser in (cell, frac):
        noiser.denoise(batch, torch.tensor(1e-12), last=False)
    assert torus_distance(batch.frac, before[0]) < 1e-4
    torch.testing.assert_close(batch.cell, before[1], atol=1e-4, rtol=0)


@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize("dof", ["full", "inplane"])
def test_exact_score_recovers_the_data(sampler, dof):
    """With one training structure the exact score is known in closed form."""
    target = crystal(3) if dof == "full" else sheet(3)
    graph = AtomsGraph.from_atoms(target)
    sym, _ = symmetrize_cell(graph.cell.view(-1, 3, 3), dof)
    noisers = [FractionalPositions(), cell_noiser(dof)]
    model = create_diffusion(noisers=noisers, feature_size=8, n_blocks=1, device="cpu")

    class Exact(torch.nn.Module):
        heads = model.score_model.heads

        def sample_mode(self):
            pass

        def forward(self, batch):
            frac, cell = noisers
            n = batch.num_graphs
            sigma = frac._sigma(batch, batch.time)
            clean = graph.frac.repeat(n, 1)
            batch["frac_score"] = -sigma * wrapped_normal_score(batch.frac, clean, sigma)
            t = cell._graph_time(batch, batch.time).clamp(min=1e-4)
            base = batch.cell.view(-1, 3, 3)
            noise = cell.sde.noise(
                cell._encode(batch, sym.expand(n, 3, 3)), cell._encode(batch, base), t
            )
            rows, cols = free_components(dof)
            out = torch.zeros(n, 3, 3)
            out[:, rows, cols] = noise
            out[:, cols, rows] = noise
            batch["cell_score"] = out
            return batch

    model.score_model = Exact()
    torch.manual_seed(0)
    out = model.sample(
        8, n_atoms=3, atomic_numbers=target.numbers.tolist(), steps=300, eps=0.005,
        sampler=sampler,
        cell=np.diag([1, 1, 18.0]) if dof == "inplane" else None,
    )
    for result in out:
        torch.testing.assert_close(result.cell, sym[0], atol=0.15, rtol=0)
        assert torus_distance(result.frac, graph.frac) < 0.04


def test_cell_cannot_join_cartesian_positions():
    with pytest.raises(ValueError, match="Cartesian"):
        create_diffusion(noisers=["CellPositions", "Cell"])
    create_diffusion(noisers=[CellPositions(), Cell(dof="frozen")])


# ----------------------------------------------------------------------
# Heads
# ----------------------------------------------------------------------


def scored(model, structures):
    model.score_model.training_mode()
    return model.score_model(make_batch(structures))


@pytest.mark.parametrize("dof", ["full", "inplane"])
def test_scores_under_rotation(dof):
    torch.manual_seed(0)
    model = create_diffusion(
        noisers=[FractionalPositions(), cell_noiser(dof)],
        feature_size=16, n_blocks=2, device="cpu",
    ).double()
    for parameter in model.score_model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=0.1)
    make = crystal if dof == "full" else sheet
    structures = [make(3, seed=i) for i in range(3)]
    q = rotation(1, about_z=dof == "inplane")

    def run(data):
        batch = make_batch(data)
        for key in ("pos", "cell", "shift_vectors", "time"):
            batch._store[key] = batch._store[key].double()
        return model.score_model(batch)

    a, b = run(structures), run([rotated(s, q) for s in structures])
    assert a["cell_score"].shape == (3, 3, 3)
    d = 3 if dof == "full" else 2
    block = a["cell_score"][:, :d, :d]
    torch.testing.assert_close(block, block.transpose(1, 2))
    for got, expected in (
        (b["cell_score"][:, :d, :d], block),
        (b["frac_score"], a["frac_score"]),
    ):
        size = expected.abs().max()
        assert size > 1e-5
        assert (got - expected).abs().max() < 1e-3 * size


def test_cell_score_distinguishes_lattice_vectors():
    """Permuting the axes must permute the output, not leave it unchanged."""
    torch.manual_seed(0)
    model = create_diffusion(
        noisers=[FractionalPositions(), Cell()], feature_size=16, n_blocks=2, device="cpu"
    )
    torch.nn.init.normal_(model.score_model.heads[1].edge_net[-1].weight)
    a = scored(model, [Atoms("Cu", cell=[3.0, 4.0, 5.0], pbc=True)])["cell_score"][0]
    b = scored(model, [Atoms("Cu", cell=[4.0, 3.0, 5.0], pbc=True)])["cell_score"][0]
    assert (a[0, 0] - a[1, 1]).abs() > 1e-4
    torch.testing.assert_close(b.diagonal(), a.diagonal()[[1, 0, 2]], atol=1e-5, rtol=1e-3)


# ----------------------------------------------------------------------
# Wiring
# ----------------------------------------------------------------------


def test_sample_n_atoms():
    torch.manual_seed(0)
    sizes = sample_n_atoms({2: 1, 5: 3}, 4000)
    assert set(sizes) == {2, 5}
    assert sizes.count(5) / 4000 == pytest.approx(0.75, abs=0.03)
    with pytest.raises(ValueError):
        sample_n_atoms({}, 1)


def test_cell_statistics():
    cu = bulk("Cu", "fcc", a=3.6)
    assert _cell_kwargs_from_data([cu, cu * 2], "full")["extent_per_atom"] == pytest.approx(
        3.6**3 / 4
    )
    kwargs = _cell_kwargs_from_data([sheet(c=16.0), sheet(c=20.0)], "inplane")
    assert kwargs["height"] == pytest.approx(18.0)
    with pytest.raises(ValueError, match="unit cell"):
        _cell_kwargs_from_data([Atoms("H")], "full")


def _check_samples(out, data, dof, cell):
    for atoms in out:
        assert np.isfinite(atoms.positions).all()
        assert set(atoms.numbers) <= set(np.concatenate([a.numbers for a in data]))
        if dof == "frozen":
            np.testing.assert_array_equal(np.asarray(atoms.cell), cell.astype(np.float32))
        else:
            assert abs(atoms.cell.volume) > 0
        if dof == "inplane":
            np.testing.assert_array_equal(atoms.cell[2], [0, 0, 18.0])


@pytest.mark.parametrize("with_types", [True, False])
@pytest.mark.parametrize("dof", ["full", "inplane", "frozen"])
def test_train_save_load_sample(tmp_path, monkeypatch, dof, with_types):
    from agedi.functional import load_diffusion

    # Starting data-loading processes takes much longer than the training.
    monkeypatch.setattr("agedi.api.dataset.min", lambda *_: 0, raising=False)
    make = sheet if dof == "inplane" else crystal
    data = [make(2 + i % 3, seed=i) for i in range(12)]
    if not with_types:
        for atoms in data:
            atoms.numbers[:] = 6
    train_from_atoms(
        data,
        noisers=["FractionalPositions", "Cell"] + ["Types"] * with_types,
        cell_dof=dof, feature_size=8, n_blocks=1, batch_size=4, epochs=1,
        log_dir=str(tmp_path), accelerator="cpu",
    )
    path = next(tmp_path.rglob("hparams.yaml")).parent
    model = load_diffusion(path, device="cpu")
    assert model.n_atoms_distribution == {2: 4, 3: 4, 4: 4}
    assert model.noisers[1].dof == dof
    assert model.noisers[0].get_hparams() == FractionalPositions().get_hparams()

    cell = np.asarray(data[0].cell) if dof == "frozen" else None
    # The other samplers do not work with the reduced element list of Types.
    for sampler in ("em", "heun") if with_types else SAMPLERS:
        torch.manual_seed(0)
        size = {"n_atoms": "train"} if with_types else {"atomic_numbers": [6, 6, 6]}
        out = sample(
            model, n_samples=10, batch_size=4, steps=10, cell=cell, sampler=sampler, **size
        )
        assert len(out) == 10
        sizes = {len(a) for a in out}
        assert (sizes <= {2, 3, 4} and len(sizes) > 1) if with_types else sizes == {3}
        _check_samples(out, data, dof, cell)


def test_frac_template_with_fixed_cell():
    model = create_diffusion(noisers=["FractionalPositions"], feature_size=8, n_blocks=1, device="cpu")
    template = AtomsGraph.from_atoms(crystal(3))
    out = model.sample(2, template=template, n_atoms=2, atomic_numbers=[8, 8], steps=5)
    for graph in out:
        torch.testing.assert_close(graph.pos[:3], template.pos, atol=1e-4, rtol=0)
        assert len(graph.x) == 5


def test_generated_cell_rejects_templates_cells_and_inpainting():
    model = create_diffusion(
        noisers=["FractionalPositions", "Cell"], feature_size=8, n_blocks=1, device="cpu"
    )
    graph = AtomsGraph.from_atoms(crystal(3))
    with pytest.raises(ValueError, match="Templates"):
        model.sample(1, template=graph, n_atoms=1, atomic_numbers=[8], steps=3)
    with pytest.raises(ValueError, match="do not pass"):
        model.sample(1, cell=np.eye(3), n_atoms=1, atomic_numbers=[8], steps=3)
    with pytest.raises(ValueError, match="generate the cell"):
        model.inpaint(graph, torch.tensor([True, False, False]), steps=3)


def test_types_object_still_configurable():
    assert Types().fixed_parameterization is False
    assert isinstance(FractionalPositions().sde, VE)


def test_overfull_structures_keep_their_nearest_neighbours():
    normal, dense = crystal(3), crystal(3, cell=np.diag([1.0, 1.2, 0.9]))
    flat = crystal(2, cell=np.diag([4.0, 4.0, 0.01]))
    alone = AtomsGraph.from_atoms(normal)
    with pytest.warns(UserWarning, match="more neighbours"):
        batch = Batch.from_data_list([AtomsGraph.from_atoms(normal)] * 3)
        batch._store["cell"] = torch.tensor(
            np.concatenate([a.cell for a in (normal, dense, normal)]), dtype=torch.float
        )
        batch._store["pos"] = torch.tensor(
            np.concatenate([a.positions for a in (normal, dense, normal)]), dtype=torch.float
        )
        batch.update_graph()
        AtomsGraph.from_atoms(flat)

    source, target = batch.edge_index
    graph = batch.batch[source]
    assert torch.equal(graph, batch.batch[target])
    distance = (batch.pos[target] - batch.pos[source] + batch.shift_vectors).norm(dim=-1)
    for i in (0, 2):
        assert (graph == i).sum() == alone.edge_index.shape[1]
    assert distance.max() <= 6.0 + 1e-4
    counts = torch.bincount(source)
    assert counts.max() <= 192 and counts[3:6].min() > 80
    # Everything inside the reduced radius is there, nothing outside it.
    dense_max = distance[graph == 1].max()
    assert dense_max < 4.0


def test_fully_frozen_structure_gives_finite_loss():
    batch = make_batch([crystal(3), crystal(3, seed=1)])
    batch.mask = torch.tensor([True] * 3 + [False] * 3)
    batch.time = torch.full((6, 1), 0.5)
    frac, cell = FractionalPositions(), Cell()
    cell.noise(frac.noise(batch))
    batch["frac_score"], batch["cell_score"] = torch.zeros(6, 3), torch.zeros(2, 3, 3)
    assert frac.loss(batch).isfinite() and cell.loss(batch).isfinite()


def test_corrector_at_time_zero_is_finite():
    batch = make_batch([crystal(seed=i) for i in range(3)], 0.0)
    batch["frac_score"] = torch.randn(9, 3)
    FractionalPositions().langevin_step(batch, 1e-3)
    assert batch.pos.isfinite().all()
    sym, _ = symmetrize_cell(batch.cell.view(-1, 3, 3))
    batch.cell = sym.reshape(-1, 3)
    before = batch.cell.clone()
    batch["cell_score"] = torch.randn(3, 3, 3)
    Cell().langevin_step(batch, 1e-3)
    assert (batch.cell - before).abs().max() < 0.2


@pytest.mark.parametrize("side", [1e-1, 1e-3, 1e-5])
def test_collapsed_cells_still_get_a_graph(side):
    with pytest.warns(UserWarning, match="more neighbours"):
        graph = AtomsGraph.from_atoms(crystal(2, cell=np.eye(3) * side))
    assert 0 < torch.bincount(graph.edge_index[0]).max() <= 192


def _toy_model(dof="full"):
    torch.manual_seed(0)
    return create_diffusion(
        noisers=[FractionalPositions(), Cell(dof=dof, extent_per_atom=20.0)],
        feature_size=32, n_blocks=3, device="cpu",
    )


def test_only_generated_cells_use_the_normalized_network():
    assert isinstance(_toy_model().score_model.representation, NormalizedPaiNN)
    frozen = _toy_model("frozen").score_model.representation
    assert type(frozen) is PaiNN


def test_features_stay_bounded_in_dense_cells():
    """Plain PaiNN overflows on the dense cells that the diffusion visits."""
    model = _toy_model().score_model
    with torch.no_grad():
        for p in model.representation.interactions.parameters():
            p.mul_(30)
    batch = model(make_batch([crystal(4, cell=np.eye(3) * 2.5)], 0.5))
    rep = batch.representation
    assert rep.scalar.abs().max() < 100
    assert (rep.vector.square().sum(-1).mean(-1) <= 1.001).all()


def test_joint_training_is_stable():
    """Training diverged within 500 steps before features were normalised."""
    model = _toy_model()
    data = [crystal(2, seed=i % 2, cell=np.eye(3) * (3.4 + i % 2)) for i in range(32)]
    optimizer = torch.optim.Adam(model.score_model.parameters(), lr=1e-3)
    losses = []
    for _ in range(300):
        batch = make_batch(data)
        model.sample_time(batch)
        batch = model.score_model(model.forward_step(batch))
        loss = sum(n.loss_scaling * n.loss(batch) for n in model.noisers)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.score_model.parameters(), 10.0)
        optimizer.step()
        losses.append(loss.item())
    assert max(losses) < 30
    assert np.mean(losses[-50:]) < 0.7 * np.mean(losses[:10])
