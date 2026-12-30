from pymatgen.core import Structure
from pathlib import Path
import numpy as np


# ============================================================
# USER SETTINGS
# ============================================================

base = Path( "/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/"
             "PBE/after_vol_rlx/002_transition_path/"
             "0.00/002_neb/kpt_111/combined_path")

# Initial structure
initial_file = base / "00" / "CONTCAR"

# VTST reaction-coordinate file
neb_file = base / "neb.dat"


# ============================================================
# READ INITIAL STRUCTURE
# ============================================================

initial = Structure.from_file(initial_file)

print("Number of atoms:", len(initial))

# Atom indices
Al_indices = [ i for i, site in enumerate(initial) if site.specie.symbol == "Al" ]
Sc_indices = [ i for i, site in enumerate(initial) if site.specie.symbol == "Sc" ]
N_indices =  [ i for i, site in enumerate(initial) if site.specie.symbol == "N" ]

print("Al atoms:", len(Al_indices))
print("Sc atoms:", len(Sc_indices))
print("N atoms :", len(N_indices))

# ============================================================
# READ VTST REACTION COORDINATE
# ============================================================

data = np.loadtxt(neb_file)

image_number = data[:, 0].astype(int)
reaction_coordinate = data[:, 1]
energy = data[:, 2]

s_final = reaction_coordinate[-1]

# Normalize reaction coordinate
s_normalized = reaction_coordinate / s_final

# ============================================================
# LOAD ALL NEB STRUCTURES
# ============================================================

structures = []

for i in image_number:

    image_dir = base / f"{i:02d}"
    contcar = image_dir / "CONTCAR"

    if not contcar.exists():
        raise FileNotFoundError(f"CONTCAR not found: {contcar}")

    structure = Structure.from_file(contcar)
    structures.append(structure)

# ============================================================
# CALCULATE PBC-AWARE ATOMIC DISPLACEMENT
# ============================================================

def get_displacement(structure, initial, index):

    # Fractional-coordinate difference
    df = structure.frac_coords[index] - initial.frac_coords[index]

    # Minimum-image convention
    df -= np.round(df)

    # Convert fractional displacement to Cartesian
    dr = np.dot(df, initial.lattice.matrix)

    return dr

# ============================================================
# RMS DISPLACEMENT
# ============================================================

def calculate_rms_displacement(structure, indices):

    if len(indices) == 0:
        return 0.0

    displacements = []

    for i in indices:

        dr = get_displacement(structure, initial, i)

        displacements.append(np.linalg.norm(dr))

    displacements = np.array(displacements)

    return np.sqrt(np.mean(displacements**2))

# ============================================================
# DISPLACEMENT ALONG a, b, c AXES
# ============================================================

a_vector = initial.lattice.matrix[0]
b_vector = initial.lattice.matrix[1]
c_vector = initial.lattice.matrix[2]

a_hat = a_vector / np.linalg.norm(a_vector)
b_hat = b_vector / np.linalg.norm(b_vector)
c_hat = c_vector / np.linalg.norm(c_vector)


def calculate_rms_directional_displacement(structure, indices, direction):

    if len(indices) == 0:
        return 0.0

    values = []

    for i in indices:

        dr = get_displacement(structure, initial, i)

        d = np.dot(dr, direction)

        values.append(d)

    values = np.array(values)

    return np.sqrt(np.mean(values**2))


# ============================================================
# OUTPUT: ATOMIC DISPLACEMENT
# ============================================================

output = open(base / "atomic_displacement_vs_reaction_coordinate.dat", "w")

output.write(
    "# image  s  s_norm  energy   "
    "RMSD_Al  RMSD_Sc  RMSD_N  "
    "RMSD_Al_a  RMSD_Al_b  RMSD_Al_c  "
    "RMSD_Sc_a  RMSD_Sc_b  RMSD_Sc_c  "
    "RMSD_N_a  RMSD_N_b  RMSD_N_c\n"
)


for k, structure in enumerate(structures):

    rms_Al = calculate_rms_displacement(structure, Al_indices)
    rms_Sc = calculate_rms_displacement(structure, Sc_indices)
    rms_N = calculate_rms_displacement(structure, N_indices)

    rms_Al_a = calculate_rms_directional_displacement(structure, Al_indices, a_hat)
    rms_Al_b = calculate_rms_directional_displacement(structure, Al_indices, b_hat)
    rms_Al_c = calculate_rms_directional_displacement(structure, Al_indices, c_hat)

    rms_Sc_a = calculate_rms_directional_displacement(structure, Sc_indices, a_hat)
    rms_Sc_b = calculate_rms_directional_displacement(structure, Sc_indices, b_hat)
    rms_Sc_c = calculate_rms_directional_displacement(structure, Sc_indices, c_hat)

    rms_N_a = calculate_rms_directional_displacement(structure, N_indices, a_hat)
    rms_N_b = calculate_rms_directional_displacement(structure, N_indices, b_hat)
    rms_N_c = calculate_rms_directional_displacement(structure, N_indices, c_hat)

    output.write(
        f"{image_number[k]:4d} "
        f"{reaction_coordinate[k]:12.4f} "
        f"{s_normalized[k]:12.4f} "
        f"{energy[k]:12.6f} "
        f"{rms_Al:12.4f} "
        f"{rms_Sc:12.4f} "
        f"{rms_N:12.4f} "
        f"{rms_Al_a:12.4f} "
        f"{rms_Al_b:12.4f} "
        f"{rms_Al_c:12.4f} "
        f"{rms_Sc_a:12.4f} "
        f"{rms_Sc_b:12.4f} "
        f"{rms_Sc_c:12.4f} "
        f"{rms_N_a:12.4f} "
        f"{rms_N_b:12.4f} "
        f"{rms_N_c:12.4f}\n"
    )

output.close()


# ============================================================
# PRINT INFORMATION
# ============================================================

print()
print("==============================================")
print("NEB analysis completed")
print("==============================================")
print(f"Final reaction coordinate = {s_final:.6f}")
print()
print("Output file: atomic_displacement_vs_reaction_coordinate.dat")
print()
print("Output file: Normalized reaction coordinate:")
print("  s_norm = s / s_final")
print("  Initial = 0")
print("  Final   = 1")
print("==============================================")
