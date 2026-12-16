from agedi.models.graph_heads import GatedVectorScore, LinearTypesScore


class PositionsScore(GatedVectorScore):
    """Positions score as a gated sum of the projected l=1 features of UMA."""


class TypesScore(LinearTypesScore):
    """Types score: a zero-initialised linear map of the scalar features."""
