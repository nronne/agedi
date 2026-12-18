from .base import Noiser
from .sde import SDENoiser
from .pos import PositionsNoiser, Positions, CellPositions, ConfinedCellPositions
from .frac import FractionalPositions
from .cell import Cell
from .types import Types, TypesNoiser
from .onehot import OneHotTypes

# ---------------------------------------------------------------------------
# Built-in noiser registry entries
# ---------------------------------------------------------------------------
# Register the built-in noisers so they can be referenced by name in
# :func:`~agedi.functional.create_diffusion`.  The factory callable receives
# ``sde`` as a keyword argument; noisers that do not use an SDE (like
# :class:`Types`) can simply ignore it.

# CamelCase names (primary)
Noiser.register("Positions", lambda sde, **kw: Positions(sde=sde, **kw))
Noiser.register("CellPositions", lambda sde, **kw: CellPositions(sde=sde, **kw))
Noiser.register("ConfinedCellPositions", lambda sde, **kw: ConfinedCellPositions(sde=sde, **kw))
Noiser.register("Types", lambda sde, **kw: Types())
# These two have their own SDE defaults and parameterization, and ignore the
# settings shared by the Cartesian positions noisers.
Noiser.register("FractionalPositions", lambda sde=None, **kw: FractionalPositions(sde=sde))
Noiser.register("Cell", lambda cell_kwargs=None, **kw: Cell(**(cell_kwargs or {})))

# snake_case aliases for backwards compatibility
Noiser.register("positions", lambda sde, **kw: Positions(sde=sde, **kw))
Noiser.register("cell_positions", lambda sde, **kw: CellPositions(sde=sde, **kw))
Noiser.register("confined_cell_positions", lambda sde, **kw: ConfinedCellPositions(sde=sde, **kw))
Noiser.register("types", lambda sde, **kw: Types())
Noiser.register("fractional_positions", Noiser._registry["FractionalPositions"])
Noiser.register("cell", Noiser._registry["Cell"])

__all__ = [
    "Noiser",
    "SDENoiser",
    "PositionsNoiser",
    "Positions",
    "CellPositions",
    "ConfinedCellPositions",
    "FractionalPositions",
    "Cell",
    "Types",
    "OneHotTypes",
    "TypesNoiser",
]
