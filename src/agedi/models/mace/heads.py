from agedi.models.equivariant_heads import (
    EquivariantCellScore,
    EquivariantFractionalPositionsScore,
    EquivariantPositionsScore,
    EquivariantTypesScore,
)


class PositionsScore(EquivariantPositionsScore):
    """Positions score from the features of every degree of all layers of MACE."""


class FractionalPositionsScore(EquivariantFractionalPositionsScore):
    """Fractional positions score from the features of every degree of all layers of MACE."""


class CellScore(EquivariantCellScore):
    """Cell score from the features of every degree of all layers of MACE."""


class TypesScore(EquivariantTypesScore):
    """Types score from the features of every degree of all layers of MACE."""
