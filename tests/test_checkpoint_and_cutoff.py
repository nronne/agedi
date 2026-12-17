"""Which checkpoint is loaded, and which neighbour-list cutoff sampling uses."""

import sys

import pytest
import torch
import yaml
from ase.build import bulk
from click.testing import CliRunner

from agedi import create_diffusion, inpaint, load_diffusion, sample
from agedi.cli.main import cli
from agedi.data import AtomsGraph

CUTOFF = 4.0


def make_model(**kwargs):
    torch.manual_seed(0)
    kwargs = {"cutoff": CUTOFF, **kwargs}
    return create_diffusion(feature_size=8, n_blocks=1, device="cpu", **kwargs)


@pytest.fixture
def atoms():
    return bulk("Cu", cubic=True)


@pytest.fixture
def run(tmp_path, atoms):
    """A run directory whose checkpoints differ in all weights."""
    diffusion = make_model()
    (tmp_path / "checkpoints").mkdir()
    for name, value in (("last_model", 1.0), ("best_model", 2.0)):
        state = {
            key: torch.full_like(v, value) if key.startswith("score_model.heads") else v
            for key, v in diffusion.state_dict().items()
        }
        torch.save({"state_dict": state}, tmp_path / "checkpoints" / f"{name}.ckpt")
    hparams = {
        "diffusion": diffusion.get_hparams(),
        "cell": atoms.cell.array.flatten().tolist(),
    }
    (tmp_path / "hparams.yaml").write_text(yaml.safe_dump(hparams))
    return tmp_path


def loaded_value(diffusion):
    return next(diffusion.score_model.heads[0].parameters()).flatten()[0].item()


@pytest.fixture
def cutoffs(monkeypatch):
    """Record the cutoff of every batch whose neighbour list is updated."""
    seen = set()
    original = AtomsGraph.update_graph

    def update_graph(self, *args, **kwargs):
        seen.add(self._get_scalar_attr("cutoff"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(AtomsGraph, "update_graph", update_graph)
    return seen


@pytest.mark.parametrize(
    "path, expected",
    [
        ("", 1.0),
        ("hparams.yaml", 1.0),
        ("checkpoints/last_model.ckpt", 1.0),
        ("checkpoints/best_model.ckpt", 2.0),
    ],
)
def test_path_selects_the_checkpoint(run, path, expected):
    assert loaded_value(load_diffusion(run / path, device="cpu")) == expected


def test_checkpoint_argument_takes_precedence(run):
    checkpoints = run / "checkpoints"
    diffusion = load_diffusion(
        checkpoints / "last_model.ckpt", checkpoints / "best_model.ckpt", device="cpu"
    )
    assert loaded_value(diffusion) == 2.0


def test_checkpoint_relative_to_its_own_directory(run, monkeypatch):
    monkeypatch.chdir(run / "checkpoints")
    assert loaded_value(load_diffusion("best_model.ckpt", device="cpu")) == 2.0


def test_sample_command_loads_the_given_checkpoint(run, tmp_path, monkeypatch):
    models = []

    def fake_sample(diffusion, **kwargs):
        models.append(diffusion)
        return []

    # ``agedi.cli.sample`` as an attribute is the command, not the module.
    module = sys.modules["agedi.cli.sample"]
    monkeypatch.setattr(module, "functional_sample", fake_sample)
    path = run / "checkpoints" / "best_model.ckpt"
    CliRunner().invoke(cli, ["sample", str(path), "-f", "Cu4", "-o", str(tmp_path)])
    assert [loaded_value(m) for m in models] == [2.0]


def test_sample_uses_the_cutoff_of_the_model(atoms, cutoffs):
    sample(make_model(), n_samples=1, formula="Cu4", cell=atoms.cell.array, steps=2)
    assert cutoffs == {CUTOFF}


def test_explicit_cutoff_takes_precedence(atoms, cutoffs):
    cell = atoms.cell.array
    sample(make_model(), n_samples=1, formula="Cu4", cell=cell, steps=2, cutoff=5.0)
    assert cutoffs == {5.0}


@pytest.mark.parametrize("cutoff", [None, 5.0])
@pytest.mark.parametrize("as_graph", [True, False])
def test_template_takes_the_cutoff_of_the_sampling(atoms, cutoffs, as_graph, cutoff):
    template = AtomsGraph.from_atoms(atoms) if as_graph else atoms
    sample(
        make_model(), n_samples=1, formula="Cu", template=template, steps=2, cutoff=cutoff
    )
    assert cutoffs == {cutoff or CUTOFF}
    if as_graph:
        assert template.cutoff == 6.0


def test_diffusion_sample_uses_the_cutoff_of_the_model(atoms, cutoffs):
    diffusion = make_model()
    with torch.no_grad():
        diffusion.sample(1, formula="Cu4", cell=atoms.cell.array, steps=2)
    assert cutoffs == {CUTOFF}


def test_inpaint_uses_the_cutoff_of_the_model(atoms, cutoffs):
    inpaint(make_model(), atoms, indices=[0], n_samples=1, steps=2)
    assert cutoffs == {CUTOFF}


def test_fully_connected_models_do_not_use_their_long_cutoff(cutoffs):
    diffusion = make_model(cutoff=None, fully_connected=True, noisers=("Positions",))
    sample(diffusion, n_samples=1, formula="Cu3", pbc=[False] * 3, steps=2)
    assert cutoffs == {6.0}
