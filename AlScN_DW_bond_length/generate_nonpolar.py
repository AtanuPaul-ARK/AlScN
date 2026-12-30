from pymatgen.core import Structure
from pathlib import Path
import numpy as np


def generate_nonpolar(path, reference_file="10_4_3_H5.cube.vasp"):

    path = Path(path)

    # Read the actual MD structure
    poscar_noncentro = Structure.from_file(path / "CONTCAR")
    poscar_noncentro_frac = poscar_noncentro.frac_coords

    total_atoms = len(poscar_noncentro_frac)

    # Read the reference nonpolar structure
    poscar_centro = Structure.from_file(reference_file)
    poscar_centro_frac = poscar_centro.frac_coords

    if len(poscar_noncentro_frac) != len(poscar_centro_frac):
        raise ValueError(
            "Number of atoms are different between "
            "the MD structure and reference structure. "
            "They should be the same!"
        )

    # Original supercell dimensions
    n_a, n_b, n_c = 10, 4, 3

    half_atoms = (n_a * n_b * n_c * 4) // 2

    a_bin_size = 1 / (n_a * 2)
    b_bin_size = 1 / (n_b * 2)
    c_bin_size = 1 / (n_c * 2)

    poscar_centro_frac_new = poscar_centro_frac.copy()

    # First half
    for i in range(half_atoms):
        for j in range(half_atoms):
            dx = abs(poscar_noncentro_frac[i, 0] - poscar_centro_frac[j, 0])
            dy = abs(poscar_noncentro_frac[i, 1] - poscar_centro_frac[j, 1])
            dz = abs(poscar_noncentro_frac[i, 2] - poscar_centro_frac[j, 2])

            if dx > 1 / 2:
                dx = 1 - dx
            if dy > 1 / 2:
                dy = 1 - dy
            if dz > 1 / 2:
                dz = 1 - dz

            if (dx <= a_bin_size / 1.5 and dy <= b_bin_size / 1.5 and dz <= c_bin_size / 1.5):
                poscar_centro_frac_new[i] = poscar_centro_frac[j]

    # Second half
    for i in range(half_atoms, total_atoms):
        for j in range(half_atoms, total_atoms):
            dx = abs(poscar_noncentro_frac[i, 0] - poscar_centro_frac[j, 0])
            dy = abs(poscar_noncentro_frac[i, 1] - poscar_centro_frac[j, 1])
            dz = abs(poscar_noncentro_frac[i, 2] - poscar_centro_frac[j, 2])

            if dx > 1 / 2:
                dx = 1 - dx
            if dy > 1 / 2:
                dy = 1 - dy
            if dz > 1 / 2:
                dz = 1 - dz

            if (dx <= a_bin_size / 1.5 and dy <= b_bin_size / 1.5 and dz <= c_bin_size / 1.5):
                poscar_centro_frac_new[i] = poscar_centro_frac[j]

    # Convert fractional coordinates to Cartesian coordinates
    poscar_centro_cart = poscar_noncentro.lattice.get_cartesian_coords(poscar_centro_frac_new)

    # Read the first 8 lines of the original CONTCAR
    with open(path / "CONTCAR", "r") as f:
        header = f.readlines()[:8]

    # Write the generated structure
    output_file = path / "centro_generated.vasp"

    with open(output_file, "w") as f:
        f.writelines(header)

        for x, y, z in poscar_centro_frac_new:
            f.write(f"{x:16.10f} {y:16.10f} {z:16.10f}\n")

    print(f"Generated structure: {output_file}")

    return poscar_centro_frac_new
