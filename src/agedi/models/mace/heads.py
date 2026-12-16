from agedi.models.equivariant_heads import (
    EquivariantPositionsScore,
    EquivariantTypesScore,
)


class PositionsScore(EquivariantPositionsScore):
    """Positions score from the features of every degree of all layers of MACE."""


class TypesScore(EquivariantTypesScore):
    """Types score from the features of every degree of all layers of MACE."""
