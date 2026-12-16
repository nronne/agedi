"""Import of e3nn that works with every version the backbones depend on."""

import torch

# e3nn 0.4.4, which mace-torch requires, reads a bundled constants file with
# torch.load.  Since PyTorch 2.6 that rejects the ``slice`` objects in it.
with torch.serialization.safe_globals([slice]):
    from e3nn import o3

__all__ = ["o3"]
