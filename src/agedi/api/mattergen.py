"""Load the published weights of MatterGen."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

import torch
import yaml

if TYPE_CHECKING:
    from agedi import Agedi

#: Elements that MatterGen generates: no noble gases, Tc, Pm, or beyond Bi.
MATTERGEN_ELEMENTS = [z for z in range(1, 84) if z not in (2, 10, 18, 36, 43, 54, 61)]

#: Structures of each size per million in Alex-MP-20, MatterGen's training data.
_ALEX_MP_20_SIZES = {
    1: 230, 2: 2804, 3: 19342, 4: 163634, 5: 46681, 6: 78080, 7: 27248,
    8: 115040, 9: 48984, 10: 126205, 11: 35774, 12: 145913, 13: 6003, 14: 28628,
    15: 20228, 16: 44732, 17: 1303, 18: 38699, 19: 7014, 20: 43457,
}  # fmt: skip

_PREFIX = "diffusion_module.model."

#: Parts of the checkpoint without influence on the outputs: constants that AGeDi
#: computes itself, and the energy branch, which MatterGen does not use.
_UNUSED = (
    "noise_level_encoding.div_term",
    "gemnet.radial_basis.",
    "gemnet.cbf_basis3.",
)
_UNUSED_IN_OUT_BLOCKS = ("dense_rbf", "scale_sum", "layers", "seq_energy", "out_energy")


def _is_unused(name: str) -> bool:
    if name.startswith(_UNUSED):
        return True
    parts = name.split(".")
    return parts[:2] == ["gemnet", "out_blocks"] and parts[3] in _UNUSED_IN_OUT_BLOCKS


def _convert_state_dict(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Rename MatterGen's weights to the parameters of the AGeDi score model."""
    converted = {}
    for key, value in state.items():
        name = key.removeprefix(_PREFIX)
        if name == key or "property_embeddings" in name or "adapt" in name:
            raise ValueError(
                f"Unexpected weight '{key}'. Only the unconditional MatterGen models "
                "(mattergen_base, mp_20_base) can be loaded."
            )
        if _is_unused(name):
            continue
        if name.startswith("fc_atom."):
            # The heads are in the order frac, cell, types.
            converted["heads.2.net." + name.removeprefix("fc_atom.")] = value.roll(1, 0)
            continue
        name = name.replace("atom_emb.embeddings.", "atom_emb.")
        # MatterGen numbers H as 0 and the mask last; in AGeDi the mask is 0.
        if name == "gemnet.atom_emb.weight":
            value = value.roll(1, 0)
        converted["representation." + name.removeprefix("gemnet.")] = value
    return converted


def _build(config: Dict[str, Any]) -> "Agedi":
    """Build the AGeDi model that corresponds to a MatterGen configuration."""
    from agedi import Agedi
    from agedi.diffusion.noisers import Cell, FractionalPositions, Types
    from agedi.diffusion.noisers.types import LogLinearNoiseSchedule
    from agedi.diffusion.sdes import VE, VP
    from agedi.diffusion.sdes.noise_schedules import Exponential, Linear
    from agedi.models import ScoreModel
    from agedi.models.mattergen import (
        CellScore,
        FractionalPositionsScore,
        MatterGenGemNet,
        MatterGenTimeConditioning,
        MatterGenTranslator,
        TypesScore,
    )

    module = config["lightning_module"]["diffusion_module"]
    gemnet = module["model"]["gemnet"]
    corruption = module["corruption"]
    if "atomic_numbers" not in (corruption.get("discrete_corruptions") or {}):
        raise ValueError(
            "MatterGen models that do not generate elements are not supported."
        )
    lattice = corruption["sdes"]["cell"]["vpsde_config"]
    positions = corruption["sdes"]["pos"]

    width = gemnet["emb_size_atom"]
    if gemnet["emb_size_edge"] != width:
        raise ValueError("Atom and edge embeddings must have the same size.")
    time_dim = module["model"]["hidden_dim"]
    network = MatterGenGemNet(
        n_atom_basis=width,
        n_interactions=gemnet["num_blocks"],
        cutoff=gemnet["cutoff"],
        max_neighbors=gemnet["max_neighbors"],
        max_images=gemnet["max_cell_images_per_dim"],
        conditioning_dim=time_dim,
    )
    types_head = TypesScore(width, allowed_elements=MATTERGEN_ELEMENTS)
    score_model = ScoreModel(
        translator=MatterGenTranslator(),
        representation=network,
        conditionings=[MatterGenTimeConditioning(time_dim)],
        heads=[FractionalPositionsScore(), CellScore(), types_head],
    )

    density = lattice["limit_density"]
    noisers = [
        FractionalPositions(
            sde=VE(
                sigma_min=positions.get("sigma_min", 0.01),
                sigma_max=positions["sigma_max"],
                noise_schedule=Exponential,
            ),
            loss_scaling=0.3,
        ),
        Cell(
            extent_per_atom=1 / density,
            # MatterGen's standard deviation is sqrt(constant) * n^(1/3).
            relative_std=(lattice["limit_var_scaling_constant"] ** 0.5)
            * density ** (1 / 3),
            sde=VP(
                beta_min=lattice["beta_min"],
                beta_max=lattice["beta_max"],
                noise_schedule=Linear,
            ),
            loss_scaling=1.0,
        ),
        Types(
            noise_schedule=LogLinearNoiseSchedule(types_head.schedule.eps),
            n_classes=types_head.n_classes,
            loss_scaling=0.05,
        ),
    ]
    return Agedi(
        score_model=score_model,
        noisers=noisers,
        # MatterGen's learning rate for fine-tuning.
        optim_config={"lr": 5e-6, "weight_decay": 0.0},
    )


def load_mattergen(
    checkpoint: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> "Agedi":
    """Load the published weights of an unconditional MatterGen model.

    The network computes the same outputs as MatterGen.  Sampling differs: MatterGen
    adds a Langevin corrector to every step, which AGeDi's default sampler does not.

    Parameters
    ----------
    checkpoint : str or Path
        MatterGen's ``last.ckpt`` of ``mattergen_base`` or ``mp_20_base``, from
        https://huggingface.co/microsoft/mattergen.
    device : str or torch.device, optional
        Defaults to CUDA if available, otherwise the CPU.

    Returns
    -------
    Agedi
        A model in evaluation mode for bulk crystals, for use with
        :func:`~agedi.functional.sample` with ``pbc=[True, True, True]`` or as the
        starting point of training.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "config" not in data or "state_dict" not in data:
        raise ValueError(f"'{checkpoint}' is not a MatterGen checkpoint.")

    state = _convert_state_dict(data["state_dict"])
    diffusion = _build(data["config"])
    result = diffusion.score_model.load_state_dict(state, strict=False)
    # AGeDi's own constants are the only thing a MatterGen checkpoint may lack.
    missing = [k for k in result.missing_keys if ".radial_basis." not in k]
    if missing or result.unexpected_keys:
        raise ValueError(
            f"The checkpoint does not fit: missing {missing}, "
            f"unexpected {result.unexpected_keys}."
        )
    diffusion.n_atoms_distribution = dict(_ALEX_MP_20_SIZES)
    return diffusion.to(device).eval()


def convert_mattergen(checkpoint: Union[str, Path], output: Union[str, Path]) -> Path:
    """Convert a MatterGen checkpoint to an AGeDi model directory.

    The directory can be used like that of a trained model, with
    :func:`~agedi.functional.load_diffusion` and the command line.

    Parameters
    ----------
    checkpoint : str or Path
        See :func:`load_mattergen`.
    output : str or Path
        Directory to create.  Must not contain a model yet.

    Returns
    -------
    Path
        The directory.
    """
    output = Path(output)
    if (output / "hparams.yaml").exists():
        raise FileExistsError(f"'{output}' already contains a model.")
    diffusion = load_mattergen(checkpoint, device="cpu")
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": diffusion.state_dict()},
        output / "checkpoints" / "last_model.ckpt",
    )
    hparams = {
        "diffusion": diffusion.get_hparams(),
        "noisers": ["FractionalPositions", "Cell", "Types"],
        "n_atoms_distribution": diffusion.n_atoms_distribution,
    }
    with open(output / "hparams.yaml", "w") as file:
        yaml.safe_dump(hparams, file)
    return output
