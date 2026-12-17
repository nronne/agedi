"""Convert an MP-20 CSV file (CDVAE format) to a training file for AGeDi."""

import argparse
import csv
import sys
from pathlib import Path

from ase.io import write
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    csv.field_size_limit(sys.maxsize)
    structures = []
    with open(args.csv, newline="") as file:
        for row in csv.DictReader(file):
            structure = Structure.from_str(row["cif"], fmt="cif")
            # MatterGen trains on Niggli-reduced cells.
            atoms = AseAtomsAdaptor.get_atoms(
                structure.get_primitive_structure().get_reduced_structure(), msonable=False
            )
            atoms.info = {"material_id": row["material_id"]}
            atoms.pbc = True
            structures.append(atoms)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, structures)
    sizes = [len(atoms) for atoms in structures]
    print(f"{len(structures)} structures with {min(sizes)} to {max(sizes)} atoms")


if __name__ == "__main__":
    main()
