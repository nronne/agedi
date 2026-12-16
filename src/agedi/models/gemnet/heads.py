from agedi.models.graph_heads import GatedVectorScore, LinearTypesScore


class PositionsScore(GatedVectorScore):
    """Positions score from the directional edge contributions of GemNet.

    The vector features of the backbone are ``v_ic = sum_j f_ijc r_ij / |r_ij|``,
    so the gated sum over channels equals GemNet's sum of directional edge
    contributions, with time-dependent edge weights ``sum_c g_c(h_i) f_ijc``.
    """


class TypesScore(LinearTypesScore):
    """Types score: a zero-initialised linear map of the scalar features."""
