from agedi.models.graph_heads import GatedVectorScore, LinearTypesScore


class PositionsScore(GatedVectorScore):
    """Positions score as a gated sum of the l=1 features of MACE."""


class TypesScore(LinearTypesScore):
    """Types score: a zero-initialised linear map of the scalar features."""
