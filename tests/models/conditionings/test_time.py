import pytest
import torch
from hydra.utils import instantiate

from agedi.models.conditionings import SinusoidalTimeConditioning, TimeConditioning


def test_encoding_is_that_of_a_transformer():
    t = torch.tensor([[0.0], [0.25], [1.0]])
    c = SinusoidalTimeConditioning(4, scale=10.0, max_period=100.0).get_conditioning(t)
    angles = torch.cat([10 * t, 10 * t / 10], dim=1)
    expected = torch.cat([angles.sin(), angles.cos()], dim=1).unsqueeze(-1)
    torch.testing.assert_close(c, expected)


def test_nearby_times_are_told_apart():
    t = torch.tensor([[0.500], [0.501]])
    simple, sinusoidal = (
        c.get_conditioning(t).squeeze(-1).diff(dim=0).norm()
        for c in (TimeConditioning(), SinusoidalTimeConditioning(128))
    )
    assert sinusoidal > 100 * simple


def test_rejects_odd_sizes():
    with pytest.raises(ValueError, match="even"):
        SinusoidalTimeConditioning(5)


def test_hyperparameters_and_state_round_trip():
    original = SinusoidalTimeConditioning(6, scale=1.0, max_period=50.0)
    copy = instantiate(original.get_hparams())
    copy.load_state_dict(original.state_dict())
    t = torch.rand(5, 1)
    assert torch.equal(copy.get_conditioning(t), original.get_conditioning(t))


def test_keeps_double_precision():
    c = SinusoidalTimeConditioning(8).get_conditioning(torch.rand(2, 1, dtype=torch.double))
    assert c.dtype == torch.double
