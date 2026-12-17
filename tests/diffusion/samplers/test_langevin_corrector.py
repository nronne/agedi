"""The Langevin corrector against MatterGen's formula and against exact marginals."""

import numpy as np
import pytest
import torch
from ase import Atoms
from click.testing import CliRunner
from torch_geometric.data import Batch

from agedi.api import create_diffusion, inpaint, sample
from agedi.cli.main import cli
from agedi.data import AtomsGraph
from agedi.diffusion.noisers import Cell, CellPositions, FractionalPositions, Types
from agedi.diffusion.noisers.base import Noiser
from agedi.diffusion.sdes import VE, VP
from agedi.utils.lattice import free_components

T, DT, SNR = 0.5, torch.tensor(0.01), 0.2


def make_batch(n_graphs=500, n_atoms=4, t=T, **kwargs):
    torch.manual_seed(0)
    atoms = Atoms(
        "Cu" * n_atoms, scaled_positions=[[0.3, 0.5, 0.6]] * n_atoms, cell=[5, 6, 7], pbc=True
    )
    # A tiny cutoff, because the atoms coincide and need no neighbours.
    batch = Batch.from_data_list([AtomsGraph.from_atoms(atoms, 1e-3, **kwargs)] * n_graphs)
    batch.time = torch.full((n_graphs * n_atoms, 1), t)
    return batch


def mattergen_step(x, score, noise, alpha, snr, n_graphs):
    """LangevinCorrector.step_given_score of MatterGen, for equally large graphs."""
    grad_norm = score.reshape(n_graphs, -1).norm(dim=1).mean()
    noise_norm = noise.reshape(n_graphs, -1).norm(dim=1).mean()
    step = (snr * noise_norm / grad_norm) ** 2 * 2 * alpha
    return x + step * score + (2 * step) ** 0.5 * noise


def matrix(noiser, components):
    rows, cols = free_components(noiser.dof)
    out = torch.zeros(len(components), 3, 3)
    out[:, rows, cols] = components
    out[:, cols, rows] = components
    return out


@pytest.mark.parametrize("sde", [VE(), VP()])
def test_positions_match_mattergen(sde):
    noiser = CellPositions(sde=sde, prediction_type="epsilon")
    batch = make_batch(n_graphs=3)
    x, epsilon = batch.pos.clone(), torch.randn(12, 3)
    batch.add_batch_attr("pos_score", epsilon, type="node")
    t = torch.tensor(T)
    score = -epsilon / sde.var(t).sqrt()
    alpha = (sde.mean(t) / sde.mean(t - DT)) ** 2

    w = noiser.distribution.get_callable(batch)
    torch.manual_seed(1)
    noise = w(torch.zeros_like(x), torch.ones_like(x))
    torch.manual_seed(1)
    noiser.langevin_correction(batch, DT, SNR)
    torch.testing.assert_close(batch.pos, mattergen_step(x, score, noise, alpha, SNR, 3))


def test_cell_matches_mattergen():
    noiser = Cell(extent_per_atom=15.0)
    batch = make_batch(n_graphs=3)
    x = batch.cell.view(-1, 3, 3).clone()
    epsilon = torch.randn(3, 6)
    batch.add_batch_attr("cell_score", matrix(noiser, epsilon), type="graph")
    t = torch.tensor(T)
    scale = noiser.relative_std * noiser._limit(batch)
    score = matrix(noiser, -epsilon / noiser.sde.var(t).sqrt() / scale)
    alpha = (noiser.sde.mean(t) / noiser.sde.mean(t - DT)) ** 2

    w = noiser.distribution.get_callable(batch)
    torch.manual_seed(1)
    noise = matrix(noiser, w(torch.zeros(3, 6), torch.ones(3, 6)))
    torch.manual_seed(1)
    noiser.langevin_correction(batch, DT, SNR)
    expected = mattergen_step(x, score, noise, alpha, SNR, 3)
    torch.testing.assert_close(batch.cell.view(-1, 3, 3), expected, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("prediction_type", ["score", "epsilon"])
@pytest.mark.parametrize("sde", [VE(), VP()])
def test_positions_converge_to_the_marginal(sde, prediction_type):
    noiser = CellPositions(sde=sde, prediction_type=prediction_type)
    batch = make_batch()
    sigma = sde.var(torch.tensor(T)).sqrt()
    mean = sde.mean(torch.tensor(T)) * batch.pos[0].clone()
    batch.pos = (mean + 3 * sigma).expand(2000, 3).clone()  # far off, and without any spread
    for _ in range(150):
        z = (batch.pos - mean) / sigma
        output = z if prediction_type == "epsilon" else -z / sigma**2
        batch.add_batch_attr("pos_score", output, type="node")
        noiser.langevin_correction(batch, DT, SNR)
    z = (batch.pos - mean) / sigma
    torch.testing.assert_close(z.mean(0), torch.zeros(3), atol=0.12, rtol=0)
    torch.testing.assert_close(z.std(0), torch.ones(3), atol=0.08, rtol=0)


def test_fractional_positions_converge_and_stay_in_the_cell():
    noiser = FractionalPositions()
    batch = make_batch(t=0.3)
    sigma = noiser._sigma(batch, batch.time)
    # A mean at the cell boundary, so that atoms cross it.
    batch.frac = torch.full_like(batch.frac, 0.02)
    for _ in range(150):
        d = batch.frac - 0.99
        batch.add_batch_attr("frac_score", (d - d.round()) / sigma, type="node")
        noiser.langevin_correction(batch, DT, SNR)
        assert (batch.frac >= 0).all() and (batch.frac < 1).all()
    d = batch.frac - 0.99
    z = (d - d.round()) / sigma
    torch.testing.assert_close(z.mean(0), torch.zeros(3), atol=0.12, rtol=0)
    torch.testing.assert_close(z.std(0), torch.ones(3), atol=0.08, rtol=0)


@pytest.mark.parametrize("dof", ["full", "inplane"])
def test_cell_converges_to_the_marginal(dof):
    # Narrow enough for the polar decomposition not to change the cells.
    noiser = Cell(dof=dof, extent_per_atom=15.0, relative_std=0.05)
    batch = make_batch(n_graphs=2000, n_atoms=1)
    c = batch.cell.view(-1, 3, 3)[:, :, 2].clone()
    sigma = noiser.sde.var(torch.tensor(T)).sqrt()
    mean = torch.zeros(len(free_components(dof)[0]))
    start = (mean + 3 * sigma).expand(2000, -1)
    batch.cell = noiser._decode(batch, start, batch.cell.view(-1, 3, 3)).reshape(-1, 3)
    for _ in range(150):
        z = (noiser._encode(batch, batch.cell.view(-1, 3, 3)) - mean) / sigma
        batch.add_batch_attr("cell_score", matrix(noiser, z), type="graph")
        noiser.langevin_correction(batch, DT, SNR)
    cell = batch.cell.view(-1, 3, 3)
    z = (noiser._encode(batch, cell) - mean) / sigma
    torch.testing.assert_close(z.mean(0), mean, atol=0.12, rtol=0)
    torch.testing.assert_close(z.std(0), torch.ones_like(mean), atol=0.08, rtol=0)
    torch.testing.assert_close(cell, cell.transpose(1, 2))
    if dof == "inplane":
        assert torch.equal(cell[:, :, 2], c)


def test_cell_is_replaced_by_its_symmetric_positive_form():
    noiser = Cell(extent_per_atom=15.0)
    batch = make_batch(n_graphs=200, n_atoms=1)
    batch.add_batch_attr("cell_score", torch.randn(200, 3, 3), type="graph")
    noiser.langevin_correction(batch, DT, 5.0)  # large enough to invert cells
    assert (torch.linalg.eigvalsh(batch.cell.view(-1, 3, 3)) > -1e-3).all()


@pytest.mark.parametrize("confined", [False, True])
def test_frozen_atoms_stay(confined):
    for cls, key in ((CellPositions, "pos"), (FractionalPositions, "frac")):
        if confined and key == "frac":
            continue
        noiser = cls()
        batch = make_batch(n_graphs=2, confinement=(1.0, 6.0) if confined else None)
        frozen = torch.tensor([True, False, False, True]).repeat(2)
        batch.mask = frozen
        batch.time = torch.where(frozen.view(-1, 1), 0.0, batch.time)
        before = getattr(batch, key).clone()
        batch.add_batch_attr(f"{key}_score", torch.randn(8, 3), type="node")
        noiser.langevin_correction(batch, DT, SNR)
        after = getattr(batch, key)
        torch.testing.assert_close(after[frozen], before[frozen])
        assert (after[~frozen] != before[~frozen]).all()


def test_zero_score_and_step_limit():
    noiser = CellPositions()
    batch = make_batch(n_graphs=2)
    before = batch.pos.clone()
    batch.add_batch_attr("pos_score", torch.zeros(8, 3), type="node")
    noiser.langevin_correction(batch, DT, SNR)
    torch.testing.assert_close(batch.pos, before)

    batch.add_batch_attr("pos_score", torch.full((8, 3), 1e-6), type="node")
    noiser.langevin_correction(batch, DT, SNR, max_step_size=1e-8)
    assert (batch.pos - before).abs().max() < 1e-2


def test_noisers_without_it_say_so():
    with pytest.raises(NotImplementedError, match="langevin_correction"):
        Noiser.langevin_correction(Types(), None, DT, SNR)


NOISERS = [
    {"noisers": ("CellPositions", "Types"), "type_map": [0, 8, 29]},
    {"noisers": ("CellPositions",), "sde": "vp", "prediction_type": "epsilon"},
    {"noisers": ("FractionalPositions", "Cell", "Types"), "type_map": [0, 8, 29]},
]


@pytest.mark.parametrize("kwargs", NOISERS)
def test_sampling(kwargs):
    torch.manual_seed(0)
    diffusion = create_diffusion(feature_size=8, n_blocks=1, device="cpu", **kwargs)
    fixed = {} if "Cell" in kwargs["noisers"] else {"cell": (8 * np.eye(3)).tolist(), "pbc": [True] * 3}
    content = {"n_atoms": 4} if "Types" in kwargs["noisers"] else {"formula": "Cu4"}
    common = dict(
        n_samples=2, steps=5, sampler="ancestral", progress_bar=False,
        sampler_kwargs=dict(corrector_steps=2), **content, **fixed,
    )
    for atoms in sample(diffusion, **common):
        assert len(atoms) == 4
        assert np.isfinite(atoms.positions).all()
        if "Types" in kwargs["noisers"]:
            assert set(atoms.numbers) <= {8, 29}

    plain = sample(diffusion, save_trajectory=True, **common)
    full = sample(diffusion, save_trajectory=True, save_corrector_frames=True, **common)
    assert len(full[0]) == len(plain[0]) + 5 * 2


def test_score_calls_and_order():
    diffusion = create_diffusion(feature_size=8, n_blocks=1, device="cpu")
    sampler = diffusion._resolve_sampler("ancestral", 0, 0.0, dict(corrector_steps=1))
    calls = []
    noiser = sampler.noisers[0]
    sampler.score_fn = lambda b: calls.append("score") or b
    noiser.langevin_correction = lambda b, *a: calls.append("correct") or b
    noiser.ancestral_step = lambda b, *a, **k: calls.append("predict") or b
    sampler.step(make_batch(n_graphs=1), DT, last=False)
    assert calls == ["score", "correct", "score", "predict"]


def test_invalid_options():
    diffusion = create_diffusion(feature_size=8, n_blocks=1, device="cpu")
    with pytest.raises(ValueError, match="negative"):
        diffusion._resolve_sampler("ancestral", 0, 0.0, dict(corrector_steps=-1))


@pytest.mark.parametrize("command", ["sample", "inpaint"])
def test_cli_options(command):
    out = CliRunner().invoke(cli, [command, "--help"], terminal_width=200).output
    assert "ancestral_corrector_steps" in out


def test_inpainting_keeps_the_other_atoms():
    torch.manual_seed(0)
    diffusion = create_diffusion(
        noisers=("CellPositions",), feature_size=8, n_blocks=1, device="cpu"
    )
    atoms = Atoms("Cu4", positions=2.5 * np.eye(4, 3), cell=[8, 8, 8], pbc=True)
    out = inpaint(
        diffusion, atoms, indices=[0], n_samples=1, steps=5, sampler="ancestral",
        sampler_kwargs=dict(corrector_steps=1), progress_bar=False,
    )[0]
    moved = out.positions - atoms.positions
    moved -= 8 * np.round(moved / 8)
    np.testing.assert_allclose(moved[1:], 0, atol=1e-3)
    assert np.abs(moved[0]).max() > 1e-2
