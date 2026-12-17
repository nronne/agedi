"""Every sampler keeps the elements in the indices of the type_map until the end."""

import numpy as np
import pytest
import torch
from ase import Atoms
from torch_geometric.data import Batch

from agedi import ForcefieldGuidanceConfig
from agedi.api import create_diffusion, inpaint, sample
from agedi.data import AtomsGraph
from agedi.diffusion.guidance import call_with_elements
from agedi.diffusion.novelty import (
    FeatureArchive,
    NoveltyGuidanceConfig,
    atom_features_from_structures,
    structure_features,
)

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


@pytest.mark.parametrize("print_timings", [False, True])
@pytest.mark.parametrize(
    "sampler, sampler_kwargs, guidance",
    [
        ("ffpc", dict(corrector_steps=2, terminal_steps=2), 0.0),
        ("em", {}, 1.0),
        ("ddim", {}, 1.0),
        ("pc", dict(corrector_steps=1), 1.0),
    ],
)
def test_force_field_sees_atomic_numbers(
    diffusion, sampler, sampler_kwargs, guidance, print_timings
):
    seen, forward = [], diffusion.regressor_model.forward

    def spy(batch, *args, **kwargs):
        seen.append(batch.x.clone())
        return forward(batch, *args, **kwargs)

    diffusion.regressor_model.forward = spy
    out = sample(
        diffusion, n_atoms=4, cell=CELL.tolist(), pbc=[True] * 3,
        ff_guidance=ForcefieldGuidanceConfig(guidance=guidance) if guidance else None,
        print_timings=print_timings, **options(sampler, sampler_kwargs),
    )
    assert len(seen) >= STEPS
    assert set(torch.cat(seen).tolist()) <= {0, 11, 17}
    assert torch.equal(seen[-1], torch.tensor(np.concatenate([a.numbers for a in out])))
    # The score network and the sampler still work on the indices.
    assert max(int(x.max()) for x in diffusion.seen) <= 2


def test_reverse_step_passes_atomic_numbers(diffusion):
    """The path that torch.compile uses."""
    seen, forward = [], diffusion.regressor_model.forward
    diffusion.regressor_model.forward = lambda batch: (
        seen.append(batch.x.clone()) or forward(batch)
    )
    atoms = Atoms([11, 17, 17, 11], positions=2 * np.eye(4, 3) + 0.5, cell=CELL, pbc=True)
    for last in (False, True):
        batch = Batch.from_data_list([AtomsGraph.from_atoms(atoms, 4.0)])
        batch.x = torch.tensor([1, 2, 2, 1])
        batch.time = torch.full((4, 1), 0.5)
        out = diffusion.reverse_step(batch, torch.tensor(0.1), 1.0, last=last)
        assert seen[-1].tolist() == [11, 17, 17, 11]
        assert out.x.tolist() == ([11, 17, 17, 11] if last else [1, 2, 2, 1])


def salt(numbers=(11, 17, 17, 11)):
    return Atoms(numbers, positions=2 * np.eye(4, 3) + 0.5, cell=CELL, pbc=True)


@pytest.mark.parametrize("print_timings", [False, True])
@pytest.mark.parametrize("sampler", ["em", "pc", "ancestral"])
def test_novelty_guidance_sees_indices(diffusion, sampler, print_timings):
    seen, translate = [], diffusion.score_model.translator.translate_input

    def spy(batch, *args, **kwargs):
        seen.append(batch.x.clone())
        return translate(batch, *args, **kwargs)

    diffusion.score_model.translator.translate_input = spy
    out = sample(
        diffusion, n_atoms=4, cell=CELL.tolist(), pbc=[True] * 3,
        novelty_guidance=NoveltyGuidanceConfig(guidance=1.0, sigma=0.5),
        novelty_reference=[salt()], print_timings=print_timings, **options(sampler, {}),
    )
    assert seen[0].tolist() == [1, 2, 2, 1]  # the reference
    assert max(int(x.max()) for x in seen) <= 2
    final = torch.tensor(np.concatenate([atoms.numbers for atoms in out]))
    assert set(final.tolist()) <= {11, 17}
    assert torch.equal(torch.tensor([0, 11, 17])[seen[-1]], final)


def test_reference_features_match_those_during_sampling(diffusion):
    batch = Batch.from_data_list([AtomsGraph.from_atoms(salt(), 4.0)])
    batch.x = torch.tensor([1, 2, 2, 1])
    batch.update_graph()
    with torch.no_grad():
        expected = structure_features(batch, diffusion.score_model)
    args = (diffusion.score_model, [salt()])
    archive = FeatureArchive.from_structures(*args, cutoff=4.0, noisers=diffusion.noisers)
    torch.testing.assert_close(archive.features, expected)
    (atoms,) = atom_features_from_structures(
        *args, cutoff=4.0, noisers=diffusion.noisers, normalize=False
    )
    mean = atoms.mean(0, keepdim=True)
    torch.testing.assert_close(mean / mean.norm(), expected)


def test_unknown_reference_elements_are_refused(diffusion):
    with pytest.raises(ValueError, match="29"):
        FeatureArchive.from_structures(
            diffusion.score_model, [salt((11, 17, 29, 11))], noisers=diffusion.noisers
        )


@pytest.mark.parametrize("copy", [False, True])
def test_call_with_elements_restores_them(diffusion, copy):
    batch = AtomsGraph.from_atoms(salt(), 4.0)
    seen = []

    def fn(graph):
        seen.append(graph.x.tolist())
        return graph.clone() if copy else graph

    out = call_with_elements(fn, batch, diffusion.noisers, to="indices")
    assert seen == [[1, 2, 2, 1]]
    assert out.x.tolist() == batch.x.tolist() == [11, 17, 17, 11]
