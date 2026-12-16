from agedi.api._registry import _MODEL_REGISTRY
from agedi.cli.train import train


def test_cli_offers_every_built_in_backbone():
    (option,) = [p for p in train.params if p.name == "model"]
    built_in = {
        name
        for name, f in _MODEL_REGISTRY.items()
        if getattr(f, "func", f).__module__.startswith("agedi.") and name != "tiny"
    }
    assert set(option.type.choices) == built_in
