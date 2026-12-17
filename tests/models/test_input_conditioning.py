"""Backbones that take the conditioning at their input instead of their output."""

import pytest
import torch
from ase.build import bulk
from hydra.utils import instantiate
from torch_geometric.data import Batch

from agedi.api import create_diffusion, register_model
from agedi.data import AtomsGraph

BACKBONES = ["GemNet", "CSPNet", "PaiNN", "MACE"]


def make_model(name, conditioning_input="backbone", **kwargs):
    if name == "MACE":
        pytest.importorskip("mace")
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
        conditioning_input=conditioning_input,
        **kwargs,
    )
    model = diffusion.score_model
    torch.nn.init.normal_(model.heads[1].net.weight)
    return model


def make_batch(charge, time=0.3):
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    atoms.rattle(0.1)
    batch = Batch.from_data_list([AtomsGraph.from_atoms(atoms)])
    batch.time = torch.full((4, 1), time)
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


@pytest.mark.parametrize("name", ["PaiNN", "MACE"])
def test_late_conditioning_is_kept_as_default(name):
    model = make_model(name, conditioning_input=None)
    assert not model.conditions_input
    early = {f"representation.{n}" for n, _ in model.representation.named_parameters()}
    assert not any("conditioning" in n or "electronic" in n for n in early)


@pytest.mark.parametrize("encoding", ["simple", "sinusoidal"])
@pytest.mark.parametrize("name", BACKBONES)
def test_time_reaches_the_backbone_features(name, encoding):
    model = make_model(name, time_encoding=encoding, time_dim=8)
    a, b = (model(make_batch(0.5, t)).representation.scalar for t in (0.3, 0.6))
    assert not torch.allclose(a, b)


@pytest.mark.parametrize("name", BACKBONES)
def test_model_round_trips_through_its_hyperparameters(name):
    model = make_model(name, time_encoding="sinusoidal", time_dim=8)
    copy = instantiate(model.get_hparams(), _convert_="all")
    copy.load_state_dict(model.state_dict())
    # Property dropout is random in training.
    for m in (model, copy):
        m.sample_mode()
    for a, b in zip(scores(model, 0.5), scores(copy, 0.5)):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("noisers", [("CellPositions",), ("FractionalPositions", "Cell")])
def test_painn_takes_the_time_with_and_without_a_cell(noisers):
    diffusion = create_diffusion(
        feature_size=16, n_blocks=1, noisers=noisers, conditioning_input="backbone",
        device="cpu",
    )
    assert diffusion.score_model.conditions_input
    batch = make_batch(0.5)
    assert diffusion.loss(batch, 0)["loss"].isfinite()


@pytest.mark.parametrize("name", ["GemNet", "CSPNet"])
def test_backbones_without_late_conditioning_say_so(name):
    with pytest.raises(ValueError, match="only in the backbone"):
        make_model(name, conditioning_input="heads")


def test_unknown_options_are_rejected():
    with pytest.raises(ValueError, match="conditioning_input"):
        make_model("PaiNN", conditioning_input="both")
    with pytest.raises(ValueError, match="time_encoding"):
        make_model("PaiNN", time_encoding="fourier")


def test_custom_factories_need_not_know_the_option(monkeypatch):
    from agedi.api import _registry

    monkeypatch.setattr(_registry, "_MODEL_REGISTRY", dict(_registry._MODEL_REGISTRY))

    def factory(cutoff, heads, feature_size, n_blocks, head_dim, n_rbf):
        return _registry._painn_factory(
            cutoff, heads, feature_size, n_blocks, head_dim, n_rbf
        )

    register_model("custom", factory)
    assert not make_model("custom", conditioning_input=None).conditions_input
    with pytest.raises(ValueError, match="does not support"):
        make_model("custom")


@pytest.mark.parametrize("name", BACKBONES)
def test_configuration_check_accepts_the_heads(name):
    from agedi.api._display import _check_head_dimensions

    assert _check_head_dimensions({"score_model": make_model(name).get_hparams()}) == []


def test_backbone_works_without_conditioning():
    model = make_model("GemNet")
    translated = model.translator.translate_input(make_batch(0.5))
    assert model.representation(translated)["scalar_representation"].isfinite().all()
