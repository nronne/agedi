"""Generate structures for the MP-20 benchmark and record the cost."""

import argparse
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import torch
from ase.io import write

import agedi
from agedi import load_diffusion, sample


def is_usable(atoms) -> bool:
    """Whether the structure can be written and read at all."""
    cell = np.asarray(atoms.cell)
    return bool(
        np.isfinite(cell).all()
        and np.isfinite(atoms.positions).all()
        and abs(np.linalg.det(cell)) > 1e-3
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n_samples", type=int, default=10_000)
    parser.add_argument("--subsets", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    diffusion = load_diffusion(args.model)
    cuda = diffusion.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    structures = sample(
        diffusion,
        n_samples=args.n_samples,
        n_atoms="train",
        steps=args.steps,
        batch_size=args.batch_size,
    )
    elapsed = time.perf_counter() - start

    if cuda:
        peak = torch.cuda.max_memory_allocated()
    else:
        # ru_maxrss is in bytes on macOS and in KiB on Linux.
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak *= 1 if platform.system() == "Darwin" else 1024

    # Unusable structures are counted, not hidden: they are failures.
    failed = 0
    for i, atoms in enumerate(structures):
        folder = args.out / f"subset_{i % args.subsets}"
        folder.mkdir(parents=True, exist_ok=True)
        if is_usable(atoms):
            write(folder / f"{i:06d}.cif", atoms)
        else:
            failed += 1

    run = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "wall_clock_s": elapsed,
        "s_per_structure": elapsed / args.n_samples,
        "peak_memory_bytes": peak,
        "device": torch.cuda.get_device_name() if cuda else platform.processor(),
        "failed_structures": failed,
        "torch": torch.__version__,
        "agedi_path": str(Path(agedi.__file__).parent),
    }
    (args.out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
