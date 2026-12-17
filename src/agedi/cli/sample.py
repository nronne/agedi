import yaml
from rich.console import Console
import rich_click as click
from pathlib import Path

import numpy as np
import torch
from ase.io import read, write

from agedi.functional import load_diffusion, sample as functional_sample
from agedi.data import AtomsGraph


click.rich_click.OPTION_GROUPS.update(
    {
        "agedi sample": [
            {"name": "Model Options", "options": ["path"]},
            {
                "name": "Structure Options",
                "options": [
                    "--n_samples",
                    "--n_atoms",
                    "--formula",
                    "--cell",
                    "--non_periodic",
                    "--template_path",
                    "--confinement",
                ],
            },
            {
                "name": "Sampling Hyperparameters",
                "options": [
                    "--output",
                    "--name",
                    "--steps",
                    "--seed",
                    "--eps",
                    "--compile",
                    "--batch_size",
                    "--sampler",
                    "--progress_bar",
                    "--print_timings",
                ],
            },
            {
                "name": "Ancestral Sampler Options",
                "options": [
                    "--ancestral_corrector_steps",
                    "--ancestral_snr_positions",
                    "--ancestral_snr_cell",
                ],
            },
            {
                "name": "FFPC Sampler Options",
                "options": [
                    "--ffpc_corrector_steps",
                    "--ffpc_corrector_step_size",
                    "--ffpc_zeta",
                    "--ffpc_temperature",
                    "--ffpc_terminal_steps",
                    "--ffpc_terminal_step_size",
                    "--ffpc_terminal_dynamics",
                    "--ffpc_terminal_friction",
                ],
            },
            {
                "name": "Force-field Guidance",
                "options": [
                    "--ff_guidance",
                    "--ff_zeta",
                ],
            },
        ]
    }
)


def _parse_n_atoms(ctx, param, value):
    """Parse ``--n_atoms``: a positive integer or ``train``."""
    if value is None or value == "train":
        return value
    try:
        return int(value)
    except ValueError:
        raise click.BadParameter(f"'{value}' is not an integer or 'train'.") from None


@click.command()
@click.argument("path", type=click.Path(exists=True))
@click.option("--n_samples", "-n", type=int, show_default=True, default=12)
@click.option("--seed", "-s", type=int, show_default=True, default=42)
@click.option("--steps", type=int, show_default=True, default=500)
@click.option("--eps", type=float, show_default=True, default=0.005)
@click.option("--compile", "compile_model", is_flag=True, help="Compile reverse step with torch.compile (requires NVIDIA nvalchemiops; max_neighbors and cell-list sizes are estimated automatically)")
@click.option("--batch_size", "-b", show_default=True, type=int, default=64)
@click.option("--output", "-o", type=click.Path(), show_default=True, default=".")
@click.option("--name", type=str, show_default=True, default="sampled")
@click.option(
    "--n_atoms",
    "-a",
    type=str,
    callback=_parse_n_atoms,
    help="Number of atoms per structure, or 'train' to draw it for each "
         "structure from the sizes in the training data",
)
@click.option("--formula", "-f", type=str)
@click.option("--cell", "-c", nargs=9, type=float)
@click.option("--template_path", "-t", type=click.Path(exists=True))
@click.option(
    "--non_periodic",
    is_flag=True,
    help="Sample without periodic boundary conditions (pbc=False). "
         "Use for gas-phase molecules and clusters trained with the Positions noiser. "
         "Skips the cell lookup from hparams; --cell is still accepted if you want an explicit box.",
)
@click.option(
    "--confinement",
    nargs=2,
    type=float,
    default=None,
    help="Z-confinement to use for the data. Give min and max value",
)
@click.option(
    "--sampler",
    type=click.Choice(["em", "ancestral", "pc", "heun", "ddim", "heun_ode", "ffpc"]),
    default=None,
    show_default=True,
    help=(
        "Reverse-diffusion sampler. "
        "'em': Euler-Maruyama (default); "
        "'ancestral': ancestral sampling, as in DDPM and MatterGen; "
        "'pc': predictor-corrector (EM + Langevin corrector); "
        "'heun': 2nd-order stochastic (2 score calls/step); "
        "'ddim': deterministic probability-flow ODE; "
        "'heun_ode': 2nd-order deterministic ODE; "
        "'ffpc': force-field augmented score + optional terminal Langevin (requires a forces head)."
    ),
)
@click.option(
    "--ancestral_corrector_steps",
    type=int,
    default=0,
    show_default=True,
    help="Langevin steps before each step of the ancestral sampler; MatterGen uses 1 (ancestral only).",
)
@click.option(
    "--ancestral_snr_positions",
    type=float,
    default=0.4,
    show_default=True,
    help="Signal-to-noise ratio of these Langevin steps for the positions (ancestral only).",
)
@click.option(
    "--ancestral_snr_cell",
    type=float,
    default=0.2,
    show_default=True,
    help="Signal-to-noise ratio of these Langevin steps for the cell (ancestral only).",
)
@click.option(
    "--ffpc_corrector_steps",
    type=int,
    default=1,
    show_default=True,
    help="Number of augmented Langevin corrector steps per diffusion step (ffpc only).",
)
@click.option(
    "--ffpc_corrector_step_size",
    type=float,
    default=1e-3,
    show_default=True,
    help="Step size for the augmented Langevin corrector (ffpc only).",
)
@click.option(
    "--ffpc_zeta",
    type=float,
    default=1.0,
    show_default=True,
    help="Mixing exponent for ffpc: f(t)=(1-t)**zeta weights the force field vs neural score.",
)
@click.option(
    "--ffpc_temperature",
    type=float,
    default=1.0,
    show_default=True,
    help="Temperature T for the ffpc terminal phase (not applied in the corrector). For overdamped: sets noise amplitude sqrt(2εT) while step size ε stays T-independent. For langevin_md: kBT in the same units as model forces.",
)
@click.option(
    "--ffpc_terminal_steps",
    type=int,
    default=0,
    show_default=True,
    help="Number of overdamped Langevin steps applied after the last diffusion step (ffpc only).",
)
@click.option(
    "--ffpc_terminal_step_size",
    type=float,
    default=None,
    show_default=False,
    help=(
        "Step size for the ffpc terminal phase. "
        "For overdamped: dimensionless reduced step ε (T-independent); auto-default 1e-3. "
        "For langevin_md: physical time step (e.g. 1.0 fs for eV/Å forces); auto-default 1.0."
    ),
)
@click.option(
    "--ffpc_terminal_dynamics",
    type=click.Choice(["overdamped", "langevin_md"]),
    default="overdamped",
    show_default=True,
    help=(
        "Terminal corrector dynamics (ffpc only). "
        "'overdamped': overdamped Langevin (no momenta); "
        "'langevin_md': Langevin MD (BAOAB) with real ASE atomic masses and "
        "Maxwell-Boltzmann momentum initialisation."
    ),
)
@click.option(
    "--ffpc_terminal_friction",
    type=float,
    default=None,
    show_default=False,
    help=(
        "Friction coefficient γ for the ffpc langevin_md terminal thermostat (ignored for overdamped). "
        "Units: 1/terminal_step_size. When terminal_step_size is in fs, typical range is "
        "0.001–0.1 fs⁻¹ (1–100 ps⁻¹). Auto-default: γ·dt = 0.1 (moderately damped)."
    ),
)
@click.option("--progress_bar", is_flag=True, help="Show progress bar")
@click.option("--print_timings", is_flag=True, help="Print per-stage timing breakdown after sampling")
@click.option(
    "--save_trajectory", is_flag=True, help="Save entire diffusion trajectory"
)
@click.option(
    "--save_corrector_frames",
    is_flag=True,
    help=(
        "Also save every Langevin corrector sub-step in the trajectory, giving a "
        "complete frame-by-frame record. Requires --save_trajectory and a sampler "
        "with correctors (--sampler pc, ffpc or ancestral). Multiplies trajectory length by "
        "roughly the corrector count."
    ),
)
@click.option(
    "--ff_guidance",
    type=float,
    default=0.0,
    show_default=True,
    help=(
        "Force-field guidance scale. Set > 0 to enable guidance using the trained "
        "Forces head (requires the model was trained with --forces). "
        "Larger values increase the influence of the force-field on sampling."
    ),
)
@click.option(
    "--ff_zeta",
    type=float,
    default=3.0,
    show_default=True,
    help=(
        "Exponent for the time-dependent weight in force-field guidance: "
        "(1-t)**zeta. Higher values concentrate guidance near the end of the trajectory."
    ),
)
def sample(path: str, **kwargs) -> None:
    """Sample structures from a trained AGeDi diffusion model.

    Loads the model from PATH, generates structures according to the provided
    options, and writes the output to the specified directory.  The model
    architecture and prior are fully reconstructed from the ``hparams.yaml``
    stored during training.
    """
    from agedi.diffusion import ForcefieldGuidanceConfig

    console = Console()
    console.print(f"Loading model from: [cyan]{path}[/cyan]")

    diffusion = load_diffusion(path)

    ff_guidance = None
    if kwargs["ff_guidance"] > 0.0:
        ff_guidance = ForcefieldGuidanceConfig(
            guidance=kwargs["ff_guidance"],
            zeta=kwargs["ff_zeta"],
        )

    _sampler = kwargs["sampler"]
    _sampler_kwargs = None
    if _sampler == "ancestral":
        _sampler_kwargs = dict(
            corrector_steps=kwargs["ancestral_corrector_steps"],
            snr_positions=kwargs["ancestral_snr_positions"],
            snr_cell=kwargs["ancestral_snr_cell"],
        )
    elif _sampler == "ffpc":
        _sampler_kwargs = dict(
            corrector_steps=kwargs["ffpc_corrector_steps"],
            corrector_step_size=kwargs["ffpc_corrector_step_size"],
            mixing_zeta=kwargs["ffpc_zeta"],
            temperature=kwargs["ffpc_temperature"],
            terminal_steps=kwargs["ffpc_terminal_steps"],
            terminal_step_size=kwargs["ffpc_terminal_step_size"],
            terminal_dynamics=kwargs["ffpc_terminal_dynamics"],
            terminal_friction=kwargs["ffpc_terminal_friction"],
        )

    sample_kwargs = dict(
        n_samples=kwargs["n_samples"],
        n_atoms=kwargs["n_atoms"],
        steps=kwargs["steps"],
        eps=kwargs["eps"],
        compile=kwargs["compile_model"],
        batch_size=kwargs["batch_size"],
        sampler=_sampler,
        sampler_kwargs=_sampler_kwargs,
        progress_bar=kwargs["progress_bar"],
        print_timings=kwargs["print_timings"],
        save_trajectory=kwargs["save_trajectory"],
        save_corrector_frames=kwargs["save_corrector_frames"],
        confinement=kwargs["confinement"],
        ff_guidance=ff_guidance,
        as_atoms=True,
    )

    if kwargs["non_periodic"]:
        sample_kwargs["pbc"] = np.array([False, False, False])

    cell = np.array(kwargs["cell"]).reshape(3, 3) if kwargs["cell"] else None
    if kwargs["template_path"]:
        t = read(kwargs["template_path"])
        template = AtomsGraph.from_atoms(t, initialize_mask=False)
        if kwargs["confinement"]:
            template.confinement = torch.tensor(kwargs["confinement"]).reshape(1, 2)
        sample_kwargs["template"] = template

    if kwargs["formula"]:
        sample_kwargs["formula"] = kwargs["formula"]

    generates_cell = any(
        noiser.key == "cell" and not noiser.is_frozen for noiser in diffusion.noisers
    )
    if (
        cell is None
        and not generates_cell
        and "template" not in sample_kwargs
        and not kwargs["non_periodic"]
    ):
        # Fall back to cell stored in hparams (periodic models only)
        root_path = Path(path)
        if root_path.is_file():
            root_path = root_path.parent.parent
        with open(root_path / "hparams.yaml", "r") as f:
            params = yaml.safe_load(f)
        cell = np.array(params["cell"]).reshape(3, 3)

    if cell is not None:
        sample_kwargs["cell"] = cell

    structures = functional_sample(diffusion, **sample_kwargs)

    output_dir = Path(kwargs["output"])
    output_dir.mkdir(parents=True, exist_ok=True)
    name = kwargs["name"]

    if kwargs["save_trajectory"]:
        for i, trajectory in enumerate(structures):
            write(output_dir / f"{name}_{i}.traj", trajectory)
        out_desc = f"{len(structures)} trajectory file(s) in {output_dir}/"
    else:
        out_path = output_dir / f"{name}.traj"
        write(out_path, structures)
        out_desc = str(out_path)

    console.print(f"Saved to: [cyan]{out_desc}[/cyan]")
