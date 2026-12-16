"""Backbones that take the conditioning at their input instead of their output."""

import pytest
import torch
from ase.build import bulk
from torch_geometric.data import Batch

from agedi.api import create_diffusion
from agedi.data import AtomsGraph

BACKBONES = ["GemNet", "CSPNet"]


def make_model(name, **kwargs):
    torch.manual_seed(0)
    diffusion = create_diffusion(
        model=name,
        feature_size=16,
        n_blocks=1,
        n_rbf=8,
        noisers=("CellPositions", "Types"),
        conditioning="charge",
        conditioning_type="scalar",
        device="cpu",
        **kwargs,
    )
    model = diffusion.score_model
    torch.nn.init.normal_(model.heads[1].net.weight)
    return model


def make_batch(charge):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.1)
    batch = Batch.from_data_list([AtomsGraph.from_atoms(atoms)])
    batch.time = torch.full((4, 1), 0.3)
    batch.add_batch_attr("charge", torch.tensor([[charge]]), type="graph")
    return batch


def scores(model, charge):
    out = model(make_batch(charge))
    return out.pos_score.detach(), out.x_score.detach()


@pytest.mark.parametrize("name", BACKBONES)
def test_heads_see_only_the_backbone_features(name):
    model = make_model(name)
    out = model(make_batch(0.5))
    assert model.conditions_input
    assert out.representation.scalar.shape == (4, 16, 1)


@pytest.mark.parametrize("name", BACKBONES)
def test_property_reaches_both_scores(name):
    model = make_model(name, guidance_weight=1.0)
    model.sample_mode()
    for a, b in zip(scores(model, 0.1), scores(model, 2.0)):
        assert not torch.allclose(a, b)


@pytest.mark.parametrize("name", BACKBONES)
def test_guidance_extrapolates_from_the_unconditional_score(name):
    def guided(weight):
        model = make_model(name, guidance_weight=weight)
        model.sample_mode()
        return scores(model, 2.0)

    for s0, s1, s3 in zip(guided(0.0), guided(1.0), guided(3.0)):
        assert not torch.allclose(s0, s1)
        torch.testing.assert_close(s3, s0 + 3 * (s1 - s0), atol=1e-5, rtol=1e-4)


def test_late_conditioning_is_kept_for_other_backbones():
    assert not make_model("PaiNN").conditions_input


@pytest.mark.parametrize("name", BACKBONES)
def test_configuration_check_accepts_the_heads(name):
    from agedi.api._display import _check_head_dimensions

    assert _check_head_dimensions({"score_model": make_model(name).get_hparams()}) == []


def test_backbone_works_without_conditioning():
    model = make_model("GemNet")
    translated = model.translator.translate_input(make_batch(0.5))
    assert model.representation(translated)["scalar_representation"].isfinite().all()
