"""Saved trajectories must contain atomic numbers, not internal type indices."""

import numpy as np
import pytest
import torch
from ase.build import bulk

from agedi.data import AtomsGraph
from agedi.diffusion.noisers import Types
from agedi.diffusion.samplers import EulerMaruyamaSampler
from agedi.functional import create_diffusion

TYPE_MAP = [0, 8, 22, 38]


def _model(type_map=TYPE_MAP):
    torch.manual_seed(0)
    return create_diffusion(
        noisers=("CellPositions", "Types"), type_map=type_map,
        feature_size=8, n_blocks=1, device="cpu",
    )


def _elements(trajectories):
    return {z for t in trajectories for frame in t for z in frame.x.tolist()}


@pytest.mark.parametrize("sampler", ["em", "heun"])
def test_all_frames_have_atomic_numbers(sampler):
    out = _model().sample(
        4, n_atoms=6, cell=np.eye(3) * 6, steps=20, sampler=sampler, save_trajectory=True
    )
    assert _elements(out) <= set(TYPE_MAP)
    for trajectory in out:
        assert len(trajectory) == 20 + 1
        assert (trajectory[0].x == 0).all()  # undecided in the prior
        assert (trajectory[-1].x > 0).all()
        # Elements are final once chosen.
        chosen = trajectory[-2].x > 0
        torch.testing.assert_close(trajectory[-2].x[chosen], trajectory[-1].x[chosen])


def test_saving_a_trajectory_does_not_change_the_samples():
    results = []
    for save in (False, True):
        model = _model()
        torch.manual_seed(1)
        out = model.sample(
            3, n_atoms=5, cell=np.eye(3) * 6, steps=20, save_trajectory=save
        )
        results.append([t[-1] for t in out] if save else out)
    for a, b in zip(*results):
        torch.testing.assert_close(a.x, b.x)
        torch.testing.assert_close(a.pos, b.pos)


def test_inpainting_sub_steps_have_atomic_numbers():
    """These are recorded before the conversion even within the last step."""
    reference = AtomsGraph.from_atoms(bulk("SrO", "rocksalt", a=5.1, cubic=True))
    mask = torch.zeros(8, dtype=torch.bool)
    mask[:3] = True
    out = _model().inpaint(
        reference, mask, N=2, steps=8, n_resample=2, jump_length=2,
        save_trajectory=True, save_corrector_frames=True,
    )
    assert len(out[0]) > 9
    assert _elements(out) <= set(TYPE_MAP)
    for frame in out[0]:
        kept = frame.x[~mask]
        assert ((kept == reference.x[~mask]) | (kept == 0)).all()


@pytest.mark.parametrize("last", [False, True])
def test_captured_frames_are_converted_once(last):
    """After the final denoising step the batch holds atomic numbers already."""
    types = Types(type_map=TYPE_MAP)
    sampler = EulerMaruyamaSampler(lambda b: b, [types])
    sampler.save_corrector_frames = True
    graph = AtomsGraph.from_atoms(bulk("SrO", "rocksalt", a=5.1))
    graph["x"] = torch.tensor([38, 8] if last else [3, 1])
    from torch_geometric.data import Batch

    batch = Batch.from_data_list([graph])
    sampler._capture_frame(batch, last=last)
    assert sampler._pending_frames[0][0].x.tolist() == [38, 8]
    assert batch.x.tolist() == ([38, 8] if last else [3, 1])


def test_full_vocabulary_is_unchanged():
    out = _model(None).sample(2, n_atoms=4, cell=np.eye(3) * 6, steps=20, save_trajectory=True)
    chosen = out[0][-2].x > 0
    torch.testing.assert_close(out[0][-2].x[chosen], out[0][-1].x[chosen])
