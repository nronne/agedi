from agedi.models.graph_translator import GraphTranslator


class GemNetTranslator(GraphTranslator):
    """Translator for :class:`~agedi.models.gemnet.GemNet`.

    The representation holds l=0 and l=1 features.  The l=1 features are sums of
    per-edge features along the edge directions, see
    :class:`~agedi.models.gemnet.GemNet`.
    """
