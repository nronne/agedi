"""Per-modality masks: freezing positions and elements independently."""

import numpy as np
import pytest
import torch
from ase.build import add_adsorbate, fcc111
from ase.constraints import FixAtoms
from torch_geometric.data import Batch

from agedi import create_dataset, create_diffusion
from agedi.data import AtomsGraph, Dataset

N_SLAB = 8


@pytest.fixture
def slab():
    """Cu slab (fixed) with an O and an H adsorbate (free)."""
    atoms = fcc111("Cu", (2, 2, 2), vacuum=6.0)
    add_adsorbate(atoms, "O", 1.5, "fcc")
    add_adsorbate(atoms, "H", 2.5, "ontop")
    atoms.pbc = True
    atoms.set_constraint(FixAtoms(indices=list(range(N_SLAB))))
    return atoms


@pytest.fixture
def diffusion():
    torch.manual_seed(0)
    return create_diffusion(
        noisers=["CellPositions", "Types"], feature_size=16, n_blocks=1
    )


def make_batch(atoms, n=8, **masks):
    graphs = []
    for _ in range(n):
        graph = AtomsGraph.from_atoms(atoms)
        for name, mask in masks.items():
            setattr(graph, name, mask.clone())
        graphs.append(graph)
    return Batch.from_data_list(graphs)


def slab_mask(n_atoms=N_SLAB + 2):
    return torch.arange(n_atoms) < N_SLAB


# --------------------------------------------------------------------------
# Graph semantics
# --------------------------------------------------------------------------


def test_modalities_inherit_shared_mask(slab):
    graph = AtomsGraph.from_atoms(slab)
    graph.mask = slab_mask()
    for key in ("pos", "x", "frac"):
        assert torch.equal(graph.get_mask(key), slab_mask())
        assert not graph.has_modality_mask(key)


def test_mask_is_intersection_and_assignment_resets(slab):
    graph = AtomsGraph.from_atoms(slab)
    graph.mask_pos = slab_mask()
    assert not graph.mask.any()  # the elements are still free
    assert torch.equal(graph.get_mask("frac"), slab_mask())

    graph.mask_x = torch.arange(len(slab)) < 3
    assert torch.equal(graph.mask, torch.arange(len(slab)) < 3)

    graph.mask = slab_mask()
    assert not graph.has_modality_mask("pos")
    assert torch.equal(graph.mask_x, slab_mask())


def test_no_mask_at_all(slab):
    graph = AtomsGraph.from_atoms(slab, initialize_mask=False)
    assert not hasattr(graph, "mask")
    assert not graph.get_mask("pos").any()


def test_setters_use_their_own_mask(slab):
    graph = AtomsGraph.from_atoms(slab)
    graph.mask_pos = slab_mask()
    pos, x = graph.pos.clone(), graph.x.clone()
    graph.pos = pos + 1.0
    graph.x = torch.full_like(x, 5)
    assert torch.equal(graph.pos[:N_SLAB], pos[:N_SLAB])
    assert torch.equal(graph.pos[N_SLAB:], pos[N_SLAB:] + 1.0)
    assert (graph.x == 5).all()


def test_apply_mask_with_key(slab):
    graph = AtomsGraph.from_atoms(slab)
    graph.mask_x = slab_mask()
    n = len(slab)
    assert torch.equal(graph.apply_mask(torch.ones(n, 3), key="pos"), torch.ones(n, 3))
    masked = graph.apply_mask(torch.ones(n, 1), key="x")
    assert torch.equal(masked[:, 0] == 0, slab_mask())
    with pytest.raises(ValueError):
        graph.apply_mask(torch.ones(n + 1), key="x")


def test_batch_round_trip(slab):
    batch = make_batch(slab, n=3, mask_pos=slab_mask())
    for graph in batch.to_data_list():
        assert torch.equal(graph.mask_pos, slab_mask())
        assert not graph.mask_x.any()

    batch.mask = torch.zeros(len(batch.x), dtype=torch.bool)
    assert not batch.to_data_list()[0].has_modality_mask("pos")


# --------------------------------------------------------------------------
# Noising and loss
# --------------------------------------------------------------------------


def noised(diffusion, batch, t=0.8):
    batch.time = torch.full((len(batch.x), 1), t)
    batch = diffusion.forward_step(batch)
    return diffusion.score_model(batch)


def test_position_fixed_element_free(slab, diffusion):
    batch = make_batch(slab, mask_pos=slab_mask())
    pos, x, fixed = batch.pos.clone(), batch.x.clone(), batch.mask_pos.clone()
    batch = noised(diffusion, batch)

    assert (batch.time == 0.8).all()
    assert torch.equal(batch.pos[fixed], pos[fixed])
    assert (batch.pos_noise[fixed] == 0).all()
    assert not torch.allclose(batch.pos[~fixed], pos[~fixed])
    assert (batch.x[fixed] != x[fixed]).any()


def test_element_fixed_position_free(slab, diffusion):
    batch = make_batch(slab, mask_x=slab_mask())
    pos, x, fixed = batch.pos.clone(), batch.x.clone(), batch.mask_x.clone()
    batch = noised(diffusion, batch)

    assert torch.equal(batch.x[fixed], x[fixed])
    assert (batch.x[~fixed] != x[~fixed]).any()
    assert not torch.allclose(batch.pos[fixed], pos[fixed])


@pytest.mark.parametrize("name, key", [("mask_pos", "pos"), ("mask_x", "x")])
def test_frozen_modality_does_not_contribute_to_loss(slab, diffusion, name, key):
    batch = noised(diffusion, make_batch(slab, **{name: slab_mask()}))
    fixed = batch[name].clone()
    noiser = next(n for n in diffusion.noisers if n.key == key)
    reference = noiser.loss(batch).item()

    batch[key + "_score"] = batch[key + "_score"].detach().clone()
    batch[key + "_score"][fixed] += 3.0
    assert noiser.loss(batch).item() == pytest.approx(reference)
    batch[key + "_score"][~fixed] += 3.0
    assert noiser.loss(batch).item() != pytest.approx(reference)


def test_shared_mask_still_freezes_both(slab, diffusion):
    batch = make_batch(slab, mask=slab_mask())
    pos, fixed = batch.pos.clone(), batch.mask.clone()
    batch = noised(diffusion, batch)
    assert (batch.time[fixed] == 0).all()
    assert (batch.time[~fixed] == 0.8).all()
    assert torch.equal(batch.pos[fixed], pos[fixed])


# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method, pos_fixed, x_fixed",
    [
        ("MaskFixed", True, True),
        ("MaskFixedPositions", True, False),
        ("MaskFixedTypes", False, True),
    ],
)
@pytest.mark.parametrize("repeat", [None, 2])
def test_mask_methods(slab, method, pos_fixed, x_fixed, repeat):
    dataset = create_dataset(
        [slab] * 4, mask=method, batch_size=2, train_split=0.5, val_split=0.5,
        repeat=repeat,
    )
    if repeat is not None:
        dataset.set_phase(1)
    for graph in dataset.dataset:
        fixed = slab_mask().repeat(len(graph.x) // len(slab))
        assert torch.equal(graph.get_mask("pos"), fixed & pos_fixed)
        assert torch.equal(graph.get_mask("x"), fixed & x_fixed)


def test_mixed_mask_methods_collate(slab):
    """Graphs without a per-modality mask must not make others lose theirs."""
    dataset = Dataset(batch_size=4, n_train=0.5, n_val=0.5, num_workers=0)
    dataset.add_atoms_data([slab] * 2, mask_method="MaskFixed")
    dataset.add_atoms_data([slab] * 2, mask_method="MaskFixedPositions")
    dataset.setup()
    batch = Batch.from_data_list(dataset.dataset)
    assert torch.equal(batch.mask_pos, slab_mask().repeat(4))
    expected = torch.cat([slab_mask().repeat(2), torch.zeros(20, dtype=torch.bool)])
    assert torch.equal(batch.mask_x, expected)


# --------------------------------------------------------------------------
# Sampling on templates
# --------------------------------------------------------------------------


def sample_on_template(diffusion, template, sampler="em"):
    torch.manual_seed(0)
    return diffusion.sample(
        2, n_atoms=2, template=template, steps=5, sampler=sampler, progress_bar=False
    )


@pytest.mark.parametrize("sampler", ["em", "heun", "pc", "ddim", "heun_ode"])
@pytest.mark.parametrize("free", ["x", "pos"])
def test_template_with_one_free_modality(slab, diffusion, sampler, free):
    bare = slab[:N_SLAB]
    template = AtomsGraph.from_atoms(bare)
    setattr(template, f"mask_{free}", torch.arange(N_SLAB) >= 4)  # free first four

    for graph in sample_on_template(diffusion, template, sampler):
        dpos = np.abs(graph.pos.detach().numpy()[:N_SLAB] - bare.positions)
        same_x = graph.x.numpy()[:N_SLAB] == bare.numbers
        if free == "x":
            assert np.allclose(dpos, 0, atol=1e-4)
            assert same_x[4:].all() and not same_x[:4].all()
        else:
            assert same_x.all()
            assert np.allclose(dpos[4:], 0, atol=1e-4) and dpos[:4].max() > 0.1
        assert (graph.x > 0).all()


@pytest.mark.parametrize("initialize_mask", [True, False])
def test_template_mask_initialisation_is_irrelevant(slab, diffusion, initialize_mask):
    template = AtomsGraph.from_atoms(
        slab[:N_SLAB], initialize_mask=initialize_mask
    )
    for graph in sample_on_template(diffusion, template):
        assert (graph.x[:N_SLAB] == 29).all()
        assert graph.mask[:N_SLAB].all() and not graph.mask[N_SLAB:].any()


def test_template_with_type_map(slab):
    torch.manual_seed(0)
    diffusion = create_diffusion(
        noisers=["CellPositions", "Types"], feature_size=16, n_blocks=1,
        type_map=[0, 1, 8, 29],
    )
    template = AtomsGraph.from_atoms(slab[:N_SLAB])
    for graph in sample_on_template(diffusion, template):
        assert (graph.x[:N_SLAB] == 29).all()
        assert set(graph.x.tolist()) <= {1, 8, 29}

    template.mask_x = torch.zeros(N_SLAB, dtype=torch.bool)
    for graph in sample_on_template(diffusion, template):
        assert set(graph.x.tolist()) <= {1, 8, 29}

    unknown = AtomsGraph.from_atoms(fcc111("Pt", (2, 2, 2), vacuum=6.0))
    with pytest.raises(ValueError, match="type_map"):
        sample_on_template(diffusion, unknown)


def test_novelty_archive_pools_the_same_atoms_as_samples(slab, diffusion):
    """Template atoms with generated elements are mobile on both sides."""
    from agedi.diffusion.novelty import FeatureArchive, structure_features

    template_mask = torch.arange(N_SLAB) >= 4
    archive = FeatureArchive.from_structures(
        diffusion.score_model, [slab], n_template=N_SLAB, template_mask=template_mask
    )

    graph = AtomsGraph.from_atoms(slab)
    graph.mask_pos = slab_mask()
    graph.mask_x = torch.cat([template_mask, torch.zeros(2, dtype=torch.bool)])
    with torch.no_grad():
        features = structure_features(
            Batch.from_data_list([graph]), diffusion.score_model
        )
    assert torch.allclose(archive.features, features, atol=1e-6)


def test_novelty_guidance_keeps_fixed_positions(slab, diffusion):
    from agedi import sample
    from agedi.diffusion import NoveltyGuidanceConfig

    template = AtomsGraph.from_atoms(slab[:N_SLAB])
    template.mask_x = torch.zeros(N_SLAB, dtype=torch.bool)
    torch.manual_seed(0)
    structures = sample(
        diffusion, n_samples=2, n_atoms=2, template=template, steps=5,
        novelty_guidance=NoveltyGuidanceConfig(guidance=1.0, sigma=0.5),
        novelty_reference=[slab], progress_bar=False,
    )
    for atoms in structures:
        positions = atoms.get_positions()[:N_SLAB]
        assert np.allclose(positions, slab.positions[:N_SLAB], atol=1e-4)
