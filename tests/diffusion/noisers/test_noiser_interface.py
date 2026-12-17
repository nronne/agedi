"""The core asks noisers what they do instead of recognising their keys."""

import numpy as np
import pytest
import torch
from ase import Atoms

from agedi.data import AtomsGraph
from agedi.diffusion.guidance import call_with_elements
from agedi.diffusion.noisers import Cell, CellPositions, FractionalPositions, Types
from agedi.functional import create_diffusion


def inplane():
    return Cell(dof="inplane", extent_per_atom=9.0, height=12.0)


@pytest.mark.parametrize(
    "make, modality, acts_on_cell, generates_cell, accepts_cell, requires_fixed_cell",
    [
        (CellPositions, "pos", False, False, True, True),
        (FractionalPositions, "pos", False, False, True, False),
        (Types, "x", False, False, True, False),
        (Cell, "cell", True, True, False, False),
        (inplane, "cell", True, True, True, False),
        (lambda: Cell(dof="frozen"), "cell", True, False, True, False),
    ],
)
def test_built_in_noisers(
    make, modality, acts_on_cell, generates_cell, accepts_cell, requires_fixed_cell
):
    noiser = make()
    assert noiser.modality == modality
    assert noiser.acts_on_cell == acts_on_cell
    assert noiser.generates_cell == generates_cell
    assert noiser.accepts_cell == accepts_cell
    assert noiser.requires_fixed_cell == requires_fixed_cell
    assert noiser.encodes_state == (modality == "x")


class Shifted(CellPositions):
    """Diffuses positions shifted by 1 Å, to test a custom encoding."""

    encodes_state = True

    def encode_state(self, value):
        return value + 1

    def decode_state(self, value):
        return value - 1


def graph():
    return AtomsGraph.from_atoms(
        Atoms("O2", positions=[[1, 1, 1], [3, 3, 3]], cell=6 * np.eye(3), pbc=True)
    )


def test_custom_encoding_is_recognised():
    g = graph()
    original = g.pos.clone()
    seen = call_with_elements(lambda b: b.pos.clone(), g, [Shifted()], to="indices")
    torch.testing.assert_close(seen, original + 1)
    torch.testing.assert_close(g.pos, original)
    Shifted().decode_frame(g)
    torch.testing.assert_close(g.pos, original - 1)


def test_custom_noiser_can_require_a_fixed_cell():
    class Fixed(FractionalPositions):
        @property
        def requires_fixed_cell(self):
            return True

    with pytest.raises(ValueError, match="Cell noiser cannot be combined"):
        create_diffusion(noisers=(Fixed(), Cell()), feature_size=8, n_blocks=1)
