from pathlib import Path
import numpy as np
import pandas as pd
from pymatgen.core import Structure
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable


base = Path("/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/PBE/after_vol_rlx/001_equilibrium_positions/")
path = base / "0.30" / "009"


# Read structure
structure = Structure.from_file(path / "CONTCAR")
lattice = structure.lattice.matrix

a = lattice[0]
b = lattice[1]
c = lattice[2]

# Unit vector along crystallographic c-axis
c_hat = c / np.linalg.norm(c)

# Read site dipoles
df = pd.read_csv(
    path / "position_dipole_moment.dat",
    sep=r"\s+",
    comment="#",
    names=["x", "y", "z", "species", "Px", "Py", "Pz"]
)


# ------------------------------------------------------------
# Calculate angle between each dipole and crystallographic c-axis
# ------------------------------------------------------------

P = df[["Px", "Py", "Pz"]].values

P_magnitude = np.linalg.norm(P, axis=1)

P_dot_c = np.dot(P, c_hat)

cos_theta = P_dot_c / P_magnitude
cos_theta = np.clip(cos_theta, -1.0, 1.0)

theta = np.degrees(np.arccos(cos_theta))


# ------------------------------------------------------------
# Continuous color gradient
# ------------------------------------------------------------

norm = plt.Normalize(vmin=0, vmax=180)
cmap = plt.cm.RdBu_r

arrow_colors = cmap(norm(theta))


# ------------------------------------------------------------
# Create 3D figure
# ------------------------------------------------------------

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")


# ------------------------------------------------------------
# Plot dipole vectors
# ------------------------------------------------------------

ax.quiver( df["x"], df["y"], df["z"], df["Px"], df["Py"], df["Pz"], length=0.5, normalize=False, pivot="middle", colors=arrow_colors)

# ------------------------------------------------------------
# Draw actual VASP lattice box
# ------------------------------------------------------------

O = np.array([0, 0, 0])
A = a
B = b
C = c

AB = a + b
AC = a + c
BC = b + c
ABC = a + b + c


edges = [
    (O, A),
    (O, B),
    (O, C),
    (A, AB),
    (A, AC),
    (B, AB),
    (B, BC),
    (C, AC),
    (C, BC),
    (AB, ABC),
    (AC, ABC),
    (BC, ABC)
]

for start, end in edges:
    ax.plot( [start[0], end[0]],  [start[1], end[1]], [start[2], end[2]], color="black", linewidth=1.2    )

# ------------------------------------------------------------
# Remove default Matplotlib 3D box/grid
# ------------------------------------------------------------

ax.grid(False)

ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False

ax.xaxis.pane.set_edgecolor("none")
ax.yaxis.pane.set_edgecolor("none")
ax.zaxis.pane.set_edgecolor("none")

ax.xaxis.line.set_color((0, 0, 0, 0))
ax.yaxis.line.set_color((0, 0, 0, 0))
ax.zaxis.line.set_color((0, 0, 0, 0))

ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])


# ------------------------------------------------------------
# Keep the actual lattice-vector aspect ratio
# ------------------------------------------------------------

ax.set_box_aspect([np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)])

# ------------------------------------------------------------
# Colorbar
# ------------------------------------------------------------

sm = ScalarMappable(norm=norm, cmap=cmap)
sm.set_array(theta)

cbar = fig.colorbar( sm, ax=ax, pad=0.1, shrink=0.7)

cbar.set_label( r"Angle $\theta$ with respect to $c$-axis (degrees)")


# ------------------------------------------------------------
# Labels
# ------------------------------------------------------------

ax.set_xlabel("x (Å)")
ax.set_ylabel("y (Å)")
ax.set_zlabel("z (Å)")


plt.tight_layout()
plt.show()

#* **0°** → dipole parallel to \(+c\)
#* **90°** → dipole perpendicular to \(c\)
#* **180°** → dipole parallel to \(-c\)
