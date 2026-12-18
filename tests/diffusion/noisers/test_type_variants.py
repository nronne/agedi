"""Corruption processes and losses of the elements, checked against exact solutions.

Atoms with independent elements drawn from a known distribution have a closed-form
optimal network output.  With it, every loss must have zero gradient and every sampler
must reproduce the distribution.
"""

import pytest
import torch
import yaml
from ase.build import fcc111, molecule

from agedi import create_diffusion, sample
from agedi.data import AtomsGraph
from agedi.diffusion.noisers import OneHotTypes, Types
from agedi.diffusion.noisers.onehot import ONE_HOT

TYPE_MAP = [0, 1, 6, 8]
P0 = torch.tensor([0.0, 0.6, 0.3, 0.1])
DISCRETE = [(c, l) for c in ("absorbing", "uniform") for l in ("score_entropy", "d3pm")]
VARIANTS = [*DISCRETE, (None, "one_hot")]


def make_noiser(corruption, loss, **kwargs):
    if loss == "one_hot":
        return OneHotTypes(type_map=TYPE_MAP, **kwargs)
    return Types(type_map=TYPE_MAP, corruption=corruption, loss=loss, **kwargs)


def make_graph(n):
    numbers = torch.tensor(TYPE_MAP)[torch.multinomial(P0, n, replacement=True)]
    # Built from tensors: there is no need for neighbours, of which there would be many.
    return AtomsGraph(
        x=numbers,
        pos=torch.zeros(n, 3),
        cell=torch.eye(3),
        n_atoms=torch.tensor([[n]]),
        mask=torch.zeros(n, dtype=torch.bool),
    )


def optimal_output(noiser, batch):
    """Network output that minimises the loss for independent elements ``P0``."""
    x, n = batch.x, len(batch.x)
    if isinstance(noiser, OneHotTypes):
        mean, std = noiser._moments(batch.time)
        z = batch[ONE_HOT]
        log_p = P0.log() + mean * noiser.scale * z / std**2
        clean = noiser.scale * torch.softmax(log_p, dim=-1)
        return (z - mean * clean) / std
    keep = torch.exp(-noiser.noise_schedule.total_noise(batch.time))
    if noiser.corruption == "absorbing":
        marginal = torch.cat([1 - keep, keep * P0[1:]], dim=-1)
        eye = torch.eye(4)[x]
        likelihood = torch.where(x[:, None] == 0, 1 - keep, keep * eye)
    else:
        marginal = keep * P0 + (1 - keep) / 3
        marginal[:, 0] = 1e-9
        likelihood = keep * torch.eye(4)[x] + (1 - keep) / 3
    if noiser.loss_type == "score_entropy":
        return (marginal / marginal.gather(-1, x[:, None])).log()
    return (P0 * likelihood).clamp(min=1e-12).log()


@pytest.mark.parametrize("t", [0.0005, 0.3, 0.9])
@pytest.mark.parametrize("corruption, loss", VARIANTS)
def test_optimal_output_has_zero_gradient(corruption, loss, t):
    torch.manual_seed(0)
    n = 20_000
    noiser = make_noiser(corruption, loss)

    def gradients(shift):
        """Gradients with respect to a common shift per element, and their errors."""
        samples = []
        for _ in range(20):
            batch = make_graph(n)
            batch.time = torch.full((n, 1), t)
            batch = noiser._noise(batch)
            bias = torch.tensor([0.0, shift, 0.0, 0.0], requires_grad=True)
            batch["x_score"] = optimal_output(noiser, batch) + bias
            samples.append(torch.autograd.grad(noiser._loss(batch), bias)[0][1:])
        samples = torch.stack(samples)
        return samples.mean(0), samples.std(0) / len(samples) ** 0.5

    mean, error = gradients(0.0)
    assert (mean.abs() < 4 * error + 1e-5).all()
    mean, error = gradients(0.5)
    assert (mean.abs() > 5 * error).any()


@pytest.mark.parametrize("sampler", ["em", "ancestral"])
@pytest.mark.parametrize("corruption, loss", VARIANTS)
def test_sampling_with_optimal_output_gives_the_data(corruption, loss, sampler):
    torch.manual_seed(0)
    n, steps = 20_000, 300
    noiser = make_noiser(corruption, loss)
    batch = make_graph(n)
    batch.x = torch.zeros(n, dtype=torch.long)
    noiser.finalize_start(batch)
    times = torch.linspace(1, 1e-5, steps)
    dt = times[0] - times[1]
    for i, t in enumerate(times):
        batch.time = t.repeat(n, 1)
        batch["x_score"] = optimal_output(noiser, batch)
        step = noiser._denoise if sampler == "em" else noiser.ancestral_step
        batch = step(batch, dt, last=i == steps - 1)
    frequencies = torch.tensor([(batch.x == z).float().mean() for z in TYPE_MAP])
    assert frequencies[0] == 0
    assert torch.allclose(frequencies, P0, atol=0.025), frequencies


def test_uniform_forward_process():
    torch.manual_seed(0)
    n = 100_000
    noiser = make_noiser("uniform", "score_entropy")
    batch = make_graph(n)
    batch.time = torch.full((n, 1), 0.8)
    noised = noiser._noise(batch)
    keep = torch.exp(-noiser.noise_schedule.total_noise(torch.tensor(0.8)))
    expected = keep * P0[1:] + (1 - keep) / 3
    counts = torch.bincount(noised.x, minlength=4)
    assert counts[0] == 0
    assert torch.allclose(counts[1:] / n, expected, atol=0.01)


def test_d3pm_loss_matches_explicit_matrices():
    """The closed forms agree with Bayes' rule on the full transition matrices."""
    torch.manual_seed(0)
    logits = torch.randn(1, 4)
    p0 = torch.softmax(logits[0, 1:], dim=-1)
    t, steps = torch.tensor([[0.6]]), 10
    noiser = make_noiser("uniform", "d3pm", d3pm_steps=steps)
    total = noiser.noise_schedule.total_noise

    def matrix(sigma):
        return torch.exp(-sigma) * torch.eye(3) + (1 - torch.exp(-sigma)) / 3

    early, full = matrix(total(t - 0.1)), matrix(total(t))
    jump = matrix(total(t) - total(t - 0.1))
    x, x0 = 1, 0
    posteriors = jump[x] * early / full[:, x, None]  # rows: clean element
    true, predicted = posteriors[x0], p0 @ posteriors
    expected = steps * (true * (true / predicted).log()).sum()

    batch = make_graph(1)
    batch.time, batch["x"], batch["x_score"] = t, torch.tensor([x + 1]), logits
    loss = noiser.d3pm_loss(batch, torch.tensor([x0 + 1]))
    assert torch.allclose(loss, expected[None], rtol=1e-3)


def test_uniform_and_one_hot_keep_frozen_elements():
    for corruption, loss in VARIANTS[1:]:
        noiser = make_noiser(corruption, loss)
        batch = make_graph(5000)
        original = noiser.encode_state(batch.x.clone())
        batch.mask = torch.arange(5000) < 2500
        batch.time = torch.full((5000, 1), 1.0)
        noised = noiser._noise(batch)
        assert torch.equal(noised.x[:2500], original[:2500])
        noised["x_score"] = torch.randn(5000, 4)
        numbers = torch.tensor(TYPE_MAP)[original]
        for step in (noiser._denoise, noiser.ancestral_step):
            graph = noised.clone()
            graph = step(graph, torch.tensor(0.1), last=False)
            assert torch.equal(graph.x[:2500], original[:2500])
            graph = step(graph, torch.tensor(0.1), last=True)
            assert torch.equal(graph.x[:2500], numbers[:2500])


def _model(corruption, loss, **kwargs):
    return create_diffusion(
        noisers=["CellPositions", "Types"],
        type_map=TYPE_MAP,
        type_corruption=corruption,
        type_loss=loss,
        conditioning_input="backbone",
        feature_size=16,
        n_blocks=1,
        device="cpu",
        **kwargs,
    )


@pytest.mark.parametrize("corruption, loss", VARIANTS)
def test_hparams_round_trip(corruption, loss):
    from hydra.utils import instantiate

    model = _model(corruption, loss)
    config = yaml.safe_load(yaml.safe_dump(model.get_hparams()))
    rebuilt = instantiate(config, _convert_="all")
    rebuilt.load_state_dict(model.state_dict())
    assert rebuilt.get_hparams() == model.get_hparams()


@pytest.mark.parametrize("sampler", ["em", "heun", "pc", "ddim", "heun_ode", "ancestral"])
@pytest.mark.parametrize("corruption, loss", VARIANTS)
def test_all_samplers(corruption, loss, sampler):
    model = _model(corruption, loss)
    model.eval()
    structures = sample(
        model, n_samples=2, n_atoms=4, cell=[[6, 0, 0], [0, 6, 0], [0, 0, 6]],
        steps=4, sampler=sampler, progress_bar=False,
    )
    for atoms in structures:
        assert set(atoms.numbers) <= {1, 6, 8}


@pytest.mark.parametrize("corruption, loss", VARIANTS)
def test_template_with_generated_elements(corruption, loss):
    slab = fcc111("Cu", (1, 1, 2), vacuum=6.0, periodic=True)
    slab.numbers[:] = 8
    template = AtomsGraph.from_atoms(slab)
    template.mask_pos = torch.ones(2, dtype=torch.bool)
    template.mask_x = torch.tensor([True, False])
    model = _model(corruption, loss)
    model.eval()
    start = model._initialize_graph(
        6.0, template=template.clone(), n_atoms=torch.tensor([[3]]), cell=template.cell
    )
    assert start.x[0] == 3
    assert (start.x[1:] > 0).all() == (corruption != "absorbing")
    for atoms in sample(
        model, n_samples=2, n_atoms=3, template=template, steps=4, progress_bar=False
    ):
        assert atoms.numbers[0] == 8
        assert set(atoms.numbers) <= {1, 6, 8}


@pytest.mark.parametrize("corruption, loss", DISCRETE)
def test_inpainting_keeps_known_atoms(corruption, loss):
    atoms = molecule("H2O", cell=[8, 8, 8], pbc=True)
    atoms.center()
    model = _model(corruption, loss)
    model.eval()
    for t_start in (1.0, 0.5):
        for result in model.inpaint(
            AtomsGraph.from_atoms(atoms), torch.tensor([False, True, True]), N=2, steps=4, t_start=t_start,
            n_resample=2, progress_bar=False,
        ):
            numbers = result.x.tolist()
            assert numbers[0] == 8
            assert set(numbers) <= {1, 6, 8}


def test_invalid_options():
    with pytest.raises(ValueError, match="conditioning_input"):
        create_diffusion(noisers=["Types"], type_loss="one_hot", device="cpu")
    with pytest.raises(ValueError, match="does not apply"):
        _model("uniform", "one_hot")
    with pytest.raises(ValueError, match="type_loss"):
        _model(None, "mse")
    with pytest.raises(ValueError, match="corruption"):
        _model("gaussian", "d3pm")
    with pytest.raises(ValueError, match="by name"):
        create_diffusion(noisers=["CellPositions"], type_loss="d3pm", device="cpu")


@pytest.mark.parametrize("corruption, loss", VARIANTS)
def test_train_from_config_and_reload(corruption, loss, tmp_path):
    from ase.io import write

    from agedi import load_diffusion, train_from_config

    atoms = molecule("H2O", cell=[8, 8, 8], pbc=True)
    write(tmp_path / "train.traj", [atoms] * 8)
    model, _, trainer = train_from_config(
        {
            "data_path": str(tmp_path / "train.traj"),
            "noisers": ["CellPositions", "Types"],
            "type_corruption": corruption,
            "type_loss": loss,
            "conditioning_input": "backbone",
            "feature_size": 16,
            "n_blocks": 1,
            "epochs": 1,
            "log_dir": str(tmp_path),
        }
    )
    assert trainer.callback_metrics
    assert all(torch.isfinite(v) for v in trainer.callback_metrics.values())
    loaded = load_diffusion(trainer.logger.log_dir, device="cpu")
    assert loaded.get_hparams() == model.get_hparams()
