from agedi.models.graph_translator import GraphTranslator


class CSPNetTranslator(GraphTranslator):
    """Translator for :class:`~agedi.models.cspnet.CSPNet`.

    CSPNet has invariant node features only, so the representation holds l=0.
    """
