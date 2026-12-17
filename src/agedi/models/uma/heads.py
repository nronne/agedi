from agedi.models.equivariant_heads import (
    EquivariantCellScore,
    EquivariantFractionalPositionsScore,
    EquivariantPositionsScore,
    EquivariantTypesScore,
)


class PositionsScore(EquivariantPositionsScore):
    """Positions score from the features of every degree of the UMA trunk."""


class FractionalPositionsScore(EquivariantFractionalPositionsScore):
    """Fractional positions score from the features of every degree of the UMA trunk."""


class CellScore(EquivariantCellScore):
    """Cell score from the features of every degree of the UMA trunk."""


class TypesScore(EquivariantTypesScore):
    """Types score from the features of every degree of the UMA trunk."""
