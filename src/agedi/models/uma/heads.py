from agedi.models.equivariant_heads import (
    EquivariantPositionsScore,
    EquivariantTypesScore,
)


class PositionsScore(EquivariantPositionsScore):
    """Positions score from the features of every degree of the UMA trunk."""


class TypesScore(EquivariantTypesScore):
    """Types score from the features of every degree of the UMA trunk."""
