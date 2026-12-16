from agedi.models.graph_translator import GraphTranslator


class MACETranslator(GraphTranslator):
    """Translator for :class:`~agedi.models.mace.MACE`.

    The representation holds the l=0 and l=1 features of the last layer; see
    :class:`~agedi.models.mace.MACE` for why higher degrees stay inside.
    """
