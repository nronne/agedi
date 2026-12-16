"""Frozen atoms keep t=0 when sampling; the type loss is weighted per atom."""

import pytest
import torch
from ase.build import fcc111
from torch_geometric.data import Batch

from agedi import create_diffusion
from agedi.data import AtomsGraph
from agedi.diffusion.noisers import Types

N_SLAB = 8


@pytest.fixture
def slab():
    atoms = fcc111("Cu", (2, 2, 2), vacuum=6.0)
    atoms.pbc = True
    return atoms


def record_times(diffusion):
    """Record (frozen times, free times) at every score-model call."""
    seen = []
    forward = diffusion.score_model.forward

    def wrapped(batch):
        seen.append((batch.time[batch.mask].clone(), batch.time[~batch.mask].clone()))
        return forward(batch)

    diffusion.score_model.forward = wrapped
    return seen


@pytest.mark.parametrize("sampler", ["em", "heun", "pc", "ddim", "heun_ode"])
def test_frozen_atoms_are_sampled_at_time_zero(slab, sampler):
    torch.manual_seed(0)
    diffusion = create_diffusion(
        noisers=["CellPositions", "Types"], feature_size=16, n_blocks=1
    )
    seen = record_times(diffusion)
    diffusion.sample(
        2, n_atoms=2, template=AtomsGraph.from_atoms(slab), steps=4,
        sampler=sampler, progress_bar=False,
    )
    assert seen
    assert all((frozen == 0).all() for frozen, _ in seen)
    assert (seen[0][1] == 1).all()


def test_partly_frozen_atoms_keep_their_time(slab):
    torch.manual_seed(0)
    diffusion = create_diffusion(
        noisers=["CellPositions", "Types"], feature_size=16, n_blocks=1
    )
    template = AtomsGraph.from_atoms(slab)
    template.mask_x = torch.zeros(N_SLAB, dtype=torch.bool)
    seen = record_times(diffusion)
    diffusion.sample(1, n_atoms=2, template=template, steps=3, progress_bar=False)
    frozen, free = seen[0]
    assert frozen.numel() == 0 and (free == 1).all()


@pytest.mark.parametrize("noiser", ["Positions", "CellPositions"])
@pytest.mark.parametrize("step", ["em", "ddpm"])
def test_epsilon_prediction_with_frozen_atoms_stays_finite(slab, noiser, step):
    """var(0) = 0 for VP must not leak from frozen into mobile atoms."""
    torch.manual_seed(0)
    diffusion = create_diffusion(
        noisers=[noiser], sde="vp", prediction_type="epsilon", sampler=step,
        feature_size=16, n_blocks=1,
    )
    structures = diffusion.sample(
        2, atomic_numbers=[8, 1], template=AtomsGraph.from_atoms(slab), steps=50,
        progress_bar=False,
    )
    for graph in structures:
        assert graph.pos.isfinite().all()


def test_time_setter_handles_single_atom_and_keeps_input(slab):
    graph = AtomsGraph.from_atoms(slab[:1])
    graph.mask = torch.tensor([True])
    t = torch.tensor([[0.7]])
    graph.time = t
    assert graph.time.shape == (1, 1) and graph.time.item() == 0
    assert t.item() == pytest.approx(0.7)


def test_type_loss_weights_each_atom_by_its_own_rate(slab):
    torch.manual_seed(0)
    noiser = Types()
    batch = Batch.from_data_list([AtomsGraph.from_atoms(slab) for _ in range(3)])
    batch.time = torch.tensor([0.1, 0.5, 0.9])[batch.batch].unsqueeze(1)
    noiser.noise(batch)
    # Registered as batch attributes so that to_data_list() keeps them.
    batch.add_batch_attr("x_noise", batch.x_noise)
    batch.add_batch_attr("x_score", torch.randn(len(batch.x), noiser.n_classes))
    assert (batch.x == 0).any()

    # The batch loss must equal the mean of the losses of its structures.
    separate = []
    for graph in batch.to_data_list():
        single = Batch.from_data_list([graph])
        separate.append(noiser.loss(single))
    assert noiser.loss(batch).item() == pytest.approx(
        torch.stack(separate).mean().item(), rel=1e-5
    )
