"""Ancestral steps with a perfect network land on the exact earlier marginal."""

import numpy as np
import pytest
import torch
from ase import Atoms
from torch_geometric.data import Batch

from agedi.api import create_diffusion, sample
from agedi.data import AtomsGraph
from agedi.diffusion.distributions import Categorical
from agedi.diffusion.noisers import Cell, CellPositions, FractionalPositions, Types
from agedi.diffusion.noisers.base import Noiser
from agedi.diffusion.samplers import AncestralSampler
from agedi.diffusion.sdes import VE, VP
from agedi.utils.lattice import free_components

N = 4000
T, DT = 0.8, torch.tensor(0.5)


def make_batch(n_graphs=N // 4, n_atoms=4, t=T):
    torch.manual_seed(0)
    atoms = Atoms(
        "Cu" * n_atoms, scaled_positions=[[0.3, 0.5, 0.6]] * n_atoms, cell=[5, 6, 7], pbc=True
    )
    # A tiny cutoff, because the atoms coincide and need no neighbours.
    batch = Batch.from_data_list([AtomsGraph.from_atoms(atoms, 1e-3)] * n_graphs)
    batch.time = torch.full((n_graphs * n_atoms, 1), t)
    return batch


def assert_marginal(x, mean, std):
    """Compare the statistics of *x* to a normal distribution, at five sigma."""
    torch.testing.assert_close(x.mean(0), mean, atol=5 * float(std) / len(x) ** 0.5, rtol=0)
    torch.testing.assert_close(x.std(0), std.expand(x.shape[1]), atol=0, rtol=0.06)


@pytest.mark.parametrize("sde", [VE(), VP()])
@pytest.mark.parametrize("prediction_type", ["score", "epsilon"])
def test_positions(sde, prediction_type):
    noiser = CellPositions(sde=sde, prediction_type=prediction_type)
    batch = make_batch()
    clean = batch.pos[0].clone()
    noiser.noise(batch)
    var = sde.var(batch.time)
    # The minimiser of the loss in the respective parameterization.
    output = batch.pos_noise if prediction_type == "epsilon" else -batch.pos_noise / var
    batch.add_batch_attr("pos_score", output, type="node")
    noiser.ancestral_step(batch, DT, last=False)

    s = torch.tensor(T) - DT
    assert_marginal(batch.pos, sde.mean(s) * clean, sde.var(s).sqrt())


def test_fractional_positions():
    # Narrow enough for wrapping not to matter, where a single step is exact.
    t, dt = 0.4, torch.tensor(0.3)
    noiser = FractionalPositions()
    batch = make_batch(t=t)
    clean = batch.frac[0].clone()
    noiser.noise(batch)
    batch.add_batch_attr("frac_score", batch.frac_noise, type="node")
    noiser.ancestral_step(batch, dt, last=False)

    assert (batch.frac >= 0).all() and (batch.frac < 1).all()
    d = batch.frac - clean
    std = noiser.sde.var(t - dt).sqrt() * 4 ** (-1 / 3)
    assert_marginal(d - d.round(), torch.zeros(3), std)


@pytest.mark.parametrize("dof", ["full", "inplane"])
def test_cell(dof):
    noiser = Cell(dof=dof, extent_per_atom=15.0)
    batch = make_batch(n_graphs=N, n_atoms=1)
    clean = noiser._encode(batch, batch.cell.view(-1, 3, 3))[0]
    c = batch.cell.view(-1, 3, 3)[:, :, 2].clone()
    noiser.noise(batch)
    rows, cols = free_components(dof)
    output = torch.zeros(N, 3, 3)
    output[:, rows, cols] = batch.cell_noise
    output[:, cols, rows] = batch.cell_noise
    batch.add_batch_attr("cell_score", output, type="graph")
    noiser.ancestral_step(batch, DT, last=False)

    cell = batch.cell.view(-1, 3, 3)
    s = torch.tensor(T) - DT
    assert_marginal(
        noiser._encode(batch, cell), noiser.sde.mean(s) * clean, noiser.sde.var(s).sqrt()
    )
    torch.testing.assert_close(cell, cell.transpose(1, 2))
    if dof == "inplane":
        assert torch.equal(cell[:, :, 2], c)


def log_score(noiser, probabilities, t):
    """Log of p(i) / p(masked) for clean types distributed as *probabilities*."""
    sigma = noiser.noise_schedule.total_noise(torch.tensor(t))
    return torch.tensor([1.0, *probabilities]).log() - torch.expm1(sigma).log()


def test_types():
    noiser = Types(type_map=[0, 8, 29], distribution=Categorical())
    batch = make_batch()
    p = [0.25, 0.75]
    batch.x = noiser._atomic_to_compact.new_tensor([1, 2, 2, 2]).repeat(N // 4)
    clean = batch.x.clone()
    sigma = noiser.noise_schedule.total_noise(batch.time).reshape(-1)
    batch.x = noiser.sample_transition(batch.x, sigma)
    noised = batch.x.clone()
    batch.add_batch_attr("x_score", log_score(noiser, p, T).expand(N, 3), type="node")
    noiser.ancestral_step(batch, DT, last=False)

    had_type = noised != 0
    assert torch.equal(batch.x[had_type], clean[had_type])
    masked = -torch.expm1(-noiser.noise_schedule.total_noise(torch.tensor(T) - DT))
    expected = torch.tensor([masked, *((1 - masked) * torch.tensor(p))])
    fractions = torch.bincount(batch.x, minlength=3) / N
    torch.testing.assert_close(fractions, expected, atol=0.04, rtol=0)

    noiser.ancestral_step(batch, DT, last=True)
    assert set(batch.x.tolist()) == {8, 29}


def test_types_respect_the_element_mask():
    noiser = Types(
        sampling_mask=torch.tensor([1, 0, 1, 0]), n_classes=4, distribution=Categorical()
    )
    batch = make_batch()
    batch.x = torch.zeros(N, dtype=torch.long)
    batch.add_batch_attr("x_score", torch.zeros(N, 4), type="node")
    noiser.ancestral_step(batch, DT, last=True)
    assert (batch.x == 2).all()


def test_atoms_at_time_zero_stay():
    for noiser, key in ((CellPositions(), "pos"), (FractionalPositions(), "frac")):
        batch = make_batch(n_graphs=1, t=0.0)
        before = getattr(batch, key).clone()
        batch.add_batch_attr(f"{key}_score", torch.ones(4, 3), type="node")
        noiser.ancestral_step(batch, DT, last=False)
        torch.testing.assert_close(getattr(batch, key), before)


def test_noisers_without_it_say_so():
    with pytest.raises(NotImplementedError, match="ancestral"):
        Noiser.ancestral_step(CellPositions(), None, DT, False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"noisers": ("Positions",)},
        {"noisers": ("CellPositions", "Types"), "type_map": [0, 8, 29]},
        {"noisers": ("CellPositions",), "sde": "vp", "prediction_type": "epsilon"},
        {"noisers": ("FractionalPositions", "Cell", "Types"), "type_map": [0, 8, 29]},
    ],
)
def test_sampling(kwargs):
    torch.manual_seed(0)
    diffusion = create_diffusion(feature_size=8, n_blocks=1, device="cpu", **kwargs)
    fixed = {} if "Cell" in kwargs["noisers"] else {"cell": (8 * np.eye(3)).tolist(), "pbc": [True] * 3}
    content = {"n_atoms": 4} if "Types" in kwargs["noisers"] else {"formula": "Cu4"}
    out = sample(
        diffusion, n_samples=2, steps=10, sampler="ancestral", progress_bar=False,
        **content, **fixed,
    )
    assert len(out) == 2
    for atoms in out:
        assert len(atoms) == 4
        assert torch.isfinite(torch.from_numpy(atoms.positions)).all()
        if "Types" in kwargs["noisers"]:
            assert set(atoms.numbers) <= {8, 29}


def test_alias():
    diffusion = create_diffusion(feature_size=8, n_blocks=1, device="cpu")
    assert isinstance(diffusion._resolve_sampler("ancestral", 0, 0.0), AncestralSampler)
