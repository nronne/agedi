"""UMA, Meta's pretrained universal model, as a representation trunk.

Wood et al., "UMA: A Family of Universal Models for Atoms", 2025
(https://arxiv.org/abs/2506.23971).

The weights are under the FAIR Chemistry License.  Among other things it asks
publications to acknowledge their use, and anything derived from the weights to
be shared under the same licence.  That includes AGeDi checkpoints of this
backbone, which contain the trunk whether or not it was fine-tuned.
"""

import copy
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch
import torch.nn as nn

from agedi.models.graph_translator import (
    CELL,
    CONDITIONING,
    IDX_I,
    IDX_J,
    IDX_M,
    N_ATOMS,
    OFFSETS,
    PBC,
    R,
    Z,
    degree_key,
)

try:
    from fairchem.core.common.registry import registry
    from fairchem.core.datasets.atomic_data import AtomicData

    # Importing these modules registers the backbones.
    from fairchem.core.models.uma import escn_md, escn_moe  # noqa: F401
except ImportError as error:
    raise ImportError(
        "The UMA backbone needs fairchem-core: pip install fairchem-core. Use a "
        "separate environment: it needs other versions of torch and e3nn than the "
        "rest of AGeDi is locked to, and conflicts with 'agedi[mace]'."
    ) from error

# Do not let the trunk prepare for computing forces and stresses itself; it would
# turn on gradients of the positions of the batch in place.
_NO_FORCES = {
    "direct_forces": True,
    "regress_forces": False,
    "direct_stress": False,
    "regress_stress": False,
    "otf_graph": False,
}


class UMA(nn.Module):
    """UMA trunk, producing its node features of all degrees unchanged.

    The size of the features is given by the checkpoint.

    Constructing this class gives random weights; use :meth:`from_checkpoint` for
    the pretrained ones.  ``backbone`` is stored in the hyperparameters, so a
    trained AGeDi model is loaded without access to the original checkpoint.

    Parameters
    ----------
    backbone : dict
        Configuration of the fairchem backbone, with its registered name under
        ``"model"``.
    task : str
        UMA task, which selects the level of theory the trunk was trained on:
        ``"omat"`` (inorganic materials), ``"oc20"`` (catalysis), ``"omol"``
        (molecules), ``"odac"`` (MOFs) or ``"omc"`` (molecular crystals).
    trainable : bool
        Whether the trunk is fine-tuned.  If ``False`` it is frozen and only the
        heads are trained.
    model_id : str, optional
        Name of the UMA release, on which fairchem bases version-specific
        behaviour.
    conditioning_dim : int
        Total size of the conditionings, such as the diffusion time, that enter the
        trunk.  A linear map of them, zero at first, is added to its atom
        embeddings, so that training starts from the pretrained trunk.  The map is
        trained also when the trunk is frozen.  With 0 there is none.
    """

    def __init__(
        self,
        backbone: Dict[str, Any],
        task: str = "omat",
        trainable: bool = True,
        model_id: Optional[str] = None,
        conditioning_dim: int = 0,
    ) -> None:
        """Initialise the backbone with random weights."""
        super().__init__()
        self.backbone_config = {**copy.deepcopy(backbone), **_NO_FORCES}
        self.task = task
        self.trainable = trainable
        self.model_id = model_id
        self.conditioning_dim = conditioning_dim

        config = copy.deepcopy(self.backbone_config)
        self.trunk = registry.get_model_class(config.pop("model"))(**config)
        self.trunk.model_id = model_id
        tasks = self.trunk.dataset_mapping
        if task not in tasks:
            raise ValueError(f"Unknown UMA task '{task}', expected one of {list(tasks)}")

        self.n_atom_basis = self.trunk.sphere_channels
        self.cutoff = float(self.trunk.cutoff)
        # resolve_cutoff() reads the neighbour-list cutoff from here.
        self.cutoff_fn = nn.Module()
        self.cutoff_fn.register_buffer("cutoff", torch.tensor([self.cutoff]))

        if conditioning_dim:
            self.conditioning = nn.Linear(conditioning_dim, self.n_atom_basis, bias=False)
            nn.init.zeros_(self.conditioning.weight)

        if not trainable:
            self.trunk.requires_grad_(False)
            self.trunk.eval()

    @classmethod
    def from_checkpoint(cls, checkpoint: str, **kwargs) -> "UMA":
        """Load a pretrained trunk.

        Parameters
        ----------
        checkpoint : str
            Path to a UMA checkpoint, or the name of a release such as
            ``"uma-s-1p2p1"``, which fairchem downloads from Hugging Face.  That
            requires being logged in and having accepted the UMA licence.
        **kwargs
            ``task``, ``trainable`` and ``conditioning_dim``.

        Returns
        -------
        UMA
            The pretrained backbone.
        """
        from fairchem.core.calculate import pretrained_mlip
        from fairchem.core.units.mlip_unit.utils import load_inference_model
        from omegaconf import OmegaConf

        if Path(checkpoint).is_file():
            path = checkpoint
        else:
            path = pretrained_mlip.pretrained_checkpoint_path_from_name(checkpoint)
        averaged, saved = load_inference_model(str(path), use_ema=True)
        config = saved.model_config
        if OmegaConf.is_config(config):
            config = OmegaConf.to_container(config, resolve=True)

        model = cls(
            backbone=dict(config["backbone"]),
            model_id=getattr(averaged.module, "model_id", None),
            **kwargs,
        )
        model.trunk.load_state_dict(averaged.module.backbone.state_dict())
        return model

    def train(self, mode: bool = True) -> "UMA":
        """Set the training mode, leaving a frozen trunk in evaluation mode."""
        super().train(mode)
        if not self.trainable:
            self.trunk.eval()
        return self

    def get_hparams(self) -> Dict:
        """Return the hyperparameters needed to reconstruct this backbone."""
        return {
            "_target_": f"{type(self).__module__}.{type(self).__qualname__}",
            "backbone": copy.deepcopy(self.backbone_config),
            "task": self.task,
            "trainable": self.trainable,
            "model_id": self.model_id,
            "conditioning_dim": self.conditioning_dim,
        }

    @property
    def feature_dims(self) -> List[int]:
        """Number of output channels of the degrees 0, 1, ..."""
        return [self.trunk.sphere_channels] * (self.trunk.lmax + 1)

    @contextmanager
    def _conditioned_embedding(self, condition: Optional[torch.Tensor]) -> Iterator[None]:
        """Add the conditioning, if any, to the atom embeddings of the trunk."""
        if not self.conditioning_dim or condition is None:
            yield
            return
        shift = self.conditioning(condition)
        handle = self.trunk.sphere_embedding.register_forward_hook(
            lambda module, args, output: output + shift
        )
        try:
            yield
        finally:
            handle.remove()

    def _to_atomic_data(self, batch: Dict[str, torch.Tensor]) -> AtomicData:
        """Convert a translated batch to the input of the trunk."""
        pos, cell = batch[R], batch[CELL]
        n_atoms = batch[N_ATOMS].long()
        n_graphs = len(n_atoms)
        edge_graph = batch[IDX_M][batch[IDX_I]]

        # fairchem uses pos[0] - pos[1] + offset for an edge, messages going from
        # edge_index[0] to edge_index[1].  It recomputes the offset from integer
        # lattice translations; pinv also covers structures without a cell.
        with torch.no_grad():
            inverse = torch.linalg.pinv(cell)[edge_graph]
            offsets = torch.einsum("ei,eij->ej", batch[OFFSETS], inverse).round()

        return AtomicData(
            pos=pos,
            atomic_numbers=batch[Z],
            cell=cell,
            pbc=batch[PBC],
            natoms=n_atoms,
            edge_index=torch.stack([batch[IDX_J], batch[IDX_I]]),
            cell_offsets=offsets,
            nedges=torch.bincount(edge_graph, minlength=n_graphs),
            charge=n_atoms.new_zeros(n_graphs),
            # UMA uses spin multiplicity for molecules, and 0 for other tasks.
            spin=n_atoms.new_full((n_graphs,), 1 if self.task == "omol" else 0),
            fixed=torch.zeros_like(batch[Z]),
            tags=torch.zeros_like(batch[Z]),
            batch=batch[IDX_M],
            sid=[""] * n_graphs,
            dataset=[self.task] * n_graphs,
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Compute the representation and add it to *batch*."""
        # (n_nodes, (lmax + 1) ** 2, n_channels)
        with self._conditioned_embedding(batch.get(CONDITIONING)):
            features = self.trunk(self._to_atomic_data(batch))["node_embedding"]
        batch[degree_key(0)] = features[:, 0]
        for degree in range(1, self.trunk.lmax + 1):
            batch[degree_key(degree)] = features[:, degree**2 : (degree + 1) ** 2]
        return batch
