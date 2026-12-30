import numpy as np
from pymatgen.core import Structure

x = "0.333"

# Read POSCAR
poscar_noncentro = Structure.from_file(f"POSCAR.vasp_{x}")

# Read species order from POSCAR
species = [str(s.specie) for s in poscar_noncentro]

# Read BORN_VASP
born = []

with open(f"BORN_VASP_{x}", "r") as f:
    lines = f.readlines()

i = 0
while i < len(lines):

    if lines[i].startswith(" ion"):
        ion = []
        i += 1

        for _ in range(3):
            data = lines[i].split()
            ion.append([
                float(data[1]),
                float(data[2]),
                float(data[3])
            ])
            i += 1

        born.append(np.array(ion))

    else:
        i += 1

born = np.array(born)

# Collect Born charges by species
Al_Z = []
Sc_Z = []
N_Z  = []

for i, Z in enumerate(born):

    if species[i] == "Al":
        Al_Z.append(Z)

    elif species[i] == "Sc":
        Sc_Z.append(Z)

    elif species[i] == "N":
        N_Z.append(Z)

# Convert to numpy arrays
Al_Z = np.array(Al_Z)
Sc_Z = np.array(Sc_Z)
N_Z  = np.array(N_Z)

# Calculate averages
Al_avg = np.mean(Al_Z, axis=0)
N_avg  = np.mean(N_Z, axis=0)

if len(Sc_Z) > 0:
    Sc_avg = np.mean(Sc_Z, axis=0)
else:
    Sc_avg = None

# Calculate total Born charge
total_chg = len(Al_Z) * Al_avg + len(N_Z) * N_avg

if Sc_avg is not None:
    total_chg += len(Sc_Z) * Sc_avg

# Print results
np.set_printoptions(precision=7, suppress=True)

print("\nAverage Al Born charge:")
print(Al_avg)

if Sc_avg is not None:
    print("\nAverage Sc Born charge:")
    print(Sc_avg)
else:
    print("\nNo Sc atoms for this concentration.")

print("\nAverage N Born charge:")
print(N_avg)

print("\nTotal Born charge:")
print(total_chg)

# Write output
with open(f"Avg_born_charges_{x}.dat", "w") as f:

    f.write("Average Al Born charge:\n")
    for row in Al_avg:
        f.write(
            f"{row[0]:13.7f} "
            f"{row[1]:13.7f} "
            f"{row[2]:13.7f}\n"
        )

    if Sc_avg is not None:
        f.write("\nAverage Sc Born charge:\n")
        for row in Sc_avg:
            f.write(
                f"{row[0]:13.7f} "
                f"{row[1]:13.7f} "
                f"{row[2]:13.7f}\n"
            )
    else:
        f.write("\nNo Sc atoms for this concentration.\n")

    f.write("\nAverage N Born charge:\n")
    for row in N_avg:
        f.write(
            f"{row[0]:13.7f} "
            f"{row[1]:13.7f} "
            f"{row[2]:13.7f}\n"
        )

    f.write("\nTotal Born charge:\n")
    for row in total_chg:
        f.write(
            f"{row[0]:13.7f} "
            f"{row[1]:13.7f} "
            f"{row[2]:13.7f}\n"
        )
