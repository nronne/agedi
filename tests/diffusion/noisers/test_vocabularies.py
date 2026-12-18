"""Separate element lists for atoms with fixed and with free positions."""

import pytest
import torch
from ase.build import add_adsorbate, fcc111
from ase.constraints import FixAtoms
from test_type_variants import TYPE_MAP, VARIANTS, make_graph, make_noiser

from agedi import create_diffusion, sample, train_from_atoms
from agedi.api._registry import _vocabularies_from_data
from agedi.data import AtomsGraph

SLAB, ADSORBATE = {29, 47, 8}, {1, 8}


def structures():
    data = []
    for metals in (("Cu", "Ag"), ("Cu", "Cu"), ("Ag", "O"), ("O", "Cu")):
        slab = fcc111("Cu", (1, 1, 2), vacuum=6.0, periodic=True)
        slab.symbols[:] = metals
        slab.constraints = FixAtoms(range(2))
        add_adsorbate(slab, "O", 1.5)
        add_adsorbate(slab, "H", 2.5)
        data.append(slab)
    return data


@pytest.mark.parametrize("corruption, loss", VARIANTS)
def test_disallowed_elements_have_no_influence(corruption, loss):
    """Neither loss nor samples depend on the output for elements of the other list."""
    noiser = make_noiser(corruption, loss, vocabularies=[[6, 8], [1, 8]])
    n = 2000
    fixed = torch.arange(n) < n // 2
    results = []
    for extra in (0.0, 5.0):
        torch.manual_seed(0)
        batch = make_graph(n)
        batch["x"] = torch.where(fixed, 6, 1)
        batch.mask_pos = fixed
        batch.time = torch.full((n, 1), 0.7)
        batch = noiser._noise(batch)
        assert set(batch.x[fixed].tolist()) <= {0, 2, 3}
        assert set(batch.x[~fixed].tolist()) <= {0, 1, 3}
        output = torch.randn(n, 4)
        output[fixed, 1] += extra
        output[~fixed, 2] += extra
        batch["x_score"] = output
        result = [noiser._loss(batch)]
        for step in (noiser._denoise, noiser.ancestral_step):
            for last in (False, True):
                graph = step(batch.clone(), torch.tensor(0.1), last=last)
                if last:
                    assert set(graph.x[fixed].tolist()) == {6, 8}
                    assert set(graph.x[~fixed].tolist()) == {1, 8}
                result.append(graph.x)
        results.append(result)
    for a, b in zip(*results):
        assert torch.equal(a, b)


def test_vocabularies_from_data():
    assert _vocabularies_from_data(structures()) == [[8, 29, 47], [1, 8]]
    free = structures()
    for atoms in free:
        atoms.constraints = []
    with pytest.raises(ValueError, match="FixAtoms"):
        _vocabularies_from_data(free)


@pytest.mark.parametrize("corruption, loss", VARIANTS)
def test_train_and_sample_on_slabs(corruption, loss, tmp_path):
    data = structures() * 4
    model, _, _ = train_from_atoms(
        data,
        noisers=["CellPositions", "Types"],
        mask="MaskFixedPositions",
        type_vocabularies="split",
        type_corruption=corruption,
        type_loss=loss,
        conditioning_input="backbone",
        feature_size=16,
        n_blocks=1,
        epochs=1,
        log_dir=str(tmp_path),
    )
    model.eval()
    template = AtomsGraph.from_atoms(data[0][:2])
    template.mask_x = torch.zeros(2, dtype=torch.bool)
    for sampler in ("em", "ancestral"):
        for atoms in sample(
            model, n_samples=20, n_atoms=3, template=template.clone(), steps=10,
            sampler=sampler, progress_bar=False,
        ):
            assert (abs(atoms.positions[:2] - data[0].positions[:2]) < 1e-4).all()
            assert set(atoms.numbers[:2]) <= SLAB
            assert set(atoms.numbers[2:]) <= ADSORBATE


def test_network_is_told_which_atoms_are_fixed():
    model = create_diffusion(
        noisers=["CellPositions", "Types"], type_map=TYPE_MAP,
        vocabularies=[[6, 8], [1, 8]], feature_size=16, n_blocks=1, device="cpu",
    )
    model.eval()
    torch.nn.init.normal_(model.score_model.heads[1].net.weight)
    graph = AtomsGraph.from_atoms(structures()[0])
    graph["x"] = torch.zeros(4, dtype=torch.long)
    outputs = []
    for fixed in (False, True):
        from torch_geometric.data import Batch

        batch = Batch.from_data_list([graph.clone()])
        batch.add_batch_attr("mask_pos", torch.full((4,), fixed))
        batch.add_batch_attr("time", torch.full((4, 1), 0.5))
        batch.update_graph()
        outputs.append(model.score_model(batch).x_score)
    assert not torch.allclose(*outputs)


def test_invalid_options():
    data = structures()
    with pytest.raises(ValueError, match="MaskFixedPositions"):
        train_from_atoms(data, noisers=["Types"], type_vocabularies="split")
    with pytest.raises(ValueError, match="n_classes"):
        train_from_atoms(
            data, noisers=["Types"], type_vocabularies="split",
            mask="MaskFixedPositions", n_classes=2,
        )
    with pytest.raises(ValueError, match="type_map"):
        make_noiser("absorbing", "d3pm", vocabularies=[[79], [1]])
    with pytest.raises(ValueError, match="neither empty"):
        make_noiser("absorbing", "d3pm", vocabularies=[[6], []])
    noiser = make_noiser("absorbing", "d3pm", vocabularies=[[6], [1]])
    with pytest.raises(NotImplementedError, match="Inpainting"):
        noiser.forward_marginal(make_graph(2), torch.tensor([1, 1]))
