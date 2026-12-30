from pymatgen.core import Structure
from pathlib import Path
import numpy as np


# ============================================================
# USER SETTINGS
# ============================================================

base = Path( "/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/"
             "PBE/after_vol_rlx/002_transition_path/"
             "0.35/002_neb/kpt_111/combined_path")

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
Al_indices = [i for i, site in enumerate(initial) if site.specie.symbol == "Al"]
Sc_indices = [i for i, site in enumerate(initial) if site.specie.symbol == "Sc"]
N_indices  = [i for i, site in enumerate(initial) if site.specie.symbol == "N"]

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

total_output = open(base / 'Normalized_reaction_coordinate.dat', "w")
total_output.write("# image     reation coordinate(s)         s_norm\n")

for i in image_number:
    total_output.write(f"{image_number[i]}   {reaction_coordinate[i]:12.4f}    {s_normalized[i]:12.4f}\n")

