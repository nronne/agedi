"""Every sampler keeps the elements in the indices of the type_map until the end."""

import numpy as np
import pytest
import torch
from ase import Atoms

from agedi.api import create_diffusion, inpaint, sample

CELL = 6 * np.eye(3)
STEPS = 6
SAMPLERS = [
    ("em", {}),
    ("ancestral", dict(corrector_steps=1)),
    ("heun", {}),
    ("ddim", {}),
    ("heun_ode", {}),
    ("pc", dict(corrector_steps=2)),
    ("ffpc", dict(corrector_steps=2)),
    ("ffpc", dict(corrector_steps=1, terminal_steps=2)),
    ("ffpc", dict(corrector_steps=1, terminal_steps=2, terminal_dynamics="langevin_md")),
]


@pytest.fixture
def diffusion():
    torch.manual_seed(0)
    model = create_diffusion(
        noisers=("CellPositions", "Types"), type_map=[0, 11, 17],
        feature_size=8, n_blocks=1, device="cpu", force_field=True,
    )
    model.seen = []
    forward = model.score_model.forward

    def spy(batch, *args, **kwargs):
        model.seen.append(batch.x.clone())
        return forward(batch, *args, **kwargs)

    model.score_model.forward = spy
    return model


def options(sampler, sampler_kwargs):
    return dict(
        n_samples=4, steps=STEPS, sampler=sampler, sampler_kwargs=sampler_kwargs,
        progress_bar=False,
    )


@pytest.mark.parametrize("sampler, sampler_kwargs", SAMPLERS)
def test_sampling(diffusion, sampler, sampler_kwargs):
    out = sample(
        diffusion, n_atoms=4, cell=CELL.tolist(), pbc=[True] * 3,
        **options(sampler, sampler_kwargs),
    )
    assert max(int(x.max()) for x in diffusion.seen) <= 2
    for atoms in out:
        assert set(atoms.numbers) <= {11, 17}


@pytest.mark.parametrize("sampler, sampler_kwargs", SAMPLERS)
def test_inpainting(diffusion, sampler, sampler_kwargs):
    atoms = Atoms([11, 17, 17, 11], positions=2 * np.eye(4, 3) + 0.5, cell=CELL, pbc=True)
    for out in inpaint(diffusion, atoms, indices=[0], **options(sampler, sampler_kwargs)):
        assert out.numbers[0] in (11, 17)
        assert out.numbers[1:].tolist() == [17, 17, 11]
    assert max(int(x.max()) for x in diffusion.seen) <= 2


@pytest.mark.parametrize("sampler", ["pc", "ffpc"])
def test_correctors_see_the_elements_of_the_last_step(diffusion, sampler):
    out = sample(
        diffusion, n_atoms=4, cell=CELL.tolist(), pbc=[True] * 3,
        **options(sampler, dict(corrector_steps=2)),
    )
    final = torch.tensor(np.concatenate([atoms.numbers for atoms in out]))
    for seen in diffusion.seen[-2:]:
        assert torch.equal(torch.tensor([0, 11, 17])[seen], final)


@pytest.mark.parametrize("sampler", ["ddim", "heun_ode"])
def test_ode_samplers_choose_elements_gradually(diffusion, sampler):
    sample(
        diffusion, n_atoms=4, cell=CELL.tolist(), pbc=[True] * 3,
        **{**options(sampler, {}), "n_samples": 8, "steps": 100},
    )
    masked = [float((x == 0).float().mean()) for x in diffusion.seen]
    calls_per_step = len(masked) // 100
    assert masked[0] == 1
    assert masked[calls_per_step] > 0  # after the first step
