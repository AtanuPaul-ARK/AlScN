#from ase.io import read
###  This program will read monodomain structure and DW structures of AlScN (480 atoms cell)
###  Consider the cartesian-coordinate POSCAR. Direct-coordinate POSCAR was giving small error in volume.
###  Calculate the Wigner–Seitz volume centered on each Al/Sc. 
###  Get the layer wise strain in terms of layer-wise Wigner–Seitz volume. 
###  Remember that this code will work for 480 atoms cell of wurtzite-AlScN. 
###  For any type of cell, you have to modify the code.

#%%
from pymatgen.core import Structure
from pymatgen.io.vasp import Outcar
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pathlib import Path
import freud
import numpy as np

DW = Path("/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/"
          "PBEsol/001_equilibrium_positions/0.10/010/strain_profile")

#DW = Path("/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/PBEsol/001_equilibrium_positions/0.05/monodomain/")
path_DW = DW #/ "0.15" /  "001_intermediate_states" / "01" / "kpt_121"

MD = Path("/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/" 
          "PBEsol/001_equilibrium_positions/0.10/monodomain")
path_MD = MD #/ "0.15" /  "001_intermediate_states" / "01" / "kpt_121"


### Read layer wise atom index for MD and DW

layers_DW = []

with open(path_DW/"atoms_layer_bin_along_x", "r") as f:
    for line in f:
        numbers = line.split(",")
        layers_DW.append([int(x) for x in numbers[:12]])

layers_MD = []

with open(path_MD/"atoms_layer_bin_along_x", "r") as f:
    for line in f:
        numbers = line.split(",")
        layers_MD.append([int(x) for x in numbers[:12]])

# ============================================================
# READ DW LAYER NUMBERS
# ============================================================

dw_layer_file = DW / "domain_wall_position_from_strain_profile"

folder_number = DW.parent.name

dw_layers = None

with open(dw_layer_file, "r") as f:

    for line in f:
        line = line.strip()

        if not line:
            continue

        parts = line.split()

        # First item = folder number
        folder = parts[0]

        if folder == folder_number:

            # Remaining items = DW layer numbers
            dw_layers = [ int(x.strip(",")) for x in parts[1:] ]

            break

if dw_layers is None:

    raise ValueError(
        f"Could not find DW layer information for folder {folder_number}"
    )

print()
print("============================================================")
print("Folder number =", folder_number)
print("DW layers     =", dw_layers)
print("Number of DW layers =", len(dw_layers))
print("============================================================")
print()


### Read the DW structre in cartesian coordinate  ##################
poscar_DW = Structure.from_file(path_DW/"POSCAR_cart")
poscar_DW_cart = poscar_DW.cart_coords
a_DW = poscar_DW.lattice.a; b_DW = poscar_DW.lattice.b; c_DW = poscar_DW.lattice.c
volume_DW = poscar_DW.volume

### Read the monodomain structre in cartesian coordinate  ##################
poscar_MD = Structure.from_file(path_MD/"POSCAR_cart")
poscar_MD_cart = poscar_MD.cart_coords
a_MD = poscar_MD.lattice.a; b_MD = poscar_MD.lattice.b; c_MD = poscar_MD.lattice.c
volume_MD = poscar_MD.volume

### take only the Al/Sc atoms to get Wigner-Seitz volume centered on Al/Sc. As there are 240 Al/Sc out of 480. 
coords_DW = poscar_DW_cart[:240]
coords_MD = poscar_MD_cart[:240]

### take the lattice vector 
box_DW = freud.box.Box.from_matrix(poscar_DW.lattice.matrix.T)
box_MD = freud.box.Box.from_matrix(poscar_MD.lattice.matrix.T)

#print(poscar_DW.lattice.matrix)
#print(box_DW)

#print("VASP volume =", volume_DW, volume_MD)
#print("Freud volume =", box_DW.volume, box_MD.volume)

#print("VASP a =", np.linalg.norm(poscar_DW.lattice.matrix[0]))
#print("VASP b =", np.linalg.norm(poscar_DW.lattice.matrix[1]))
#print("VASP c =", np.linalg.norm(poscar_DW.lattice.matrix[2]))

## Calculate the Wigner-Seitz cell volume centered on Al/Sc for both monodomain and DW structure
voro_DW = freud.locality.Voronoi()
voro_DW.compute((box_DW, coords_DW))

WS_DW = voro_DW.volumes

voro_MD = freud.locality.Voronoi()
voro_MD.compute((box_MD, coords_MD))

WS_MD = voro_MD.volumes

#### ==========================================================
#### This portion is for checking the code #############

Al_dw_atom_check = [1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12]
Sc_dw_atom_check = []

Al_md_atom_check = [1,   3,   7,   9,  13,  15,  19,  27,  31,  39,  43,  51]
Sc_md_atom_check = []

Al_dV = 0
Sc_dV = 0
vol_Al_MD = 0
vol_Sc_MD = 0

for i,j in zip(Al_dw_atom_check,Al_md_atom_check): 
    Al_dV += abs(WS_DW[i-1] - WS_MD[j-1])
    vol_Al_MD += WS_MD[j-1]

for i,j in zip(Sc_dw_atom_check,Sc_md_atom_check):
    Sc_dV += abs(WS_DW[i-1] - WS_MD[j-1])
    vol_Sc_MD += WS_MD[j-1]

print(Al_dV, vol_Al_MD, "++++", Sc_dV, vol_Sc_MD)

################################################################

# ============================================================
# LAYER-WISE WS VOLUME STRAIN
#
# First calculate the volume change at each site:
#
# dV_i = V_DW_i - V_MD_i
#
# Take the absolute value at each site:
#
# |dV_i| = |V_DW_i - V_MD_i|
#
# Then sum the absolute volume changes in the layer:
#
# dV_layer = sum_i |V_DW_i - V_MD_i|
#
# Finally:
#
# strain = dV_layer / sum_i(V_MD_i)
# ============================================================

layer_volume_DW = []
layer_volume_MD = []
layer_volume_difference = []

Total_dV = 0
Total_V_MD = 0

for layer_DW, layer_MD in zip(layers_DW, layers_MD):

    V_DW = 0.0
    V_MD = 0.0
    dV = 0.0

    for atom_DW, atom_MD in zip(layer_DW, layer_MD):

        j_DW = atom_DW - 1
        j_MD = atom_MD - 1

        dV_site = abs(WS_DW[j_DW] - WS_MD[j_MD])

        V_DW += WS_DW[j_DW]
        V_MD += WS_MD[j_MD]
        dV += dV_site

        Total_dV += dV_site
        Total_V_MD += WS_MD[j_MD]

    layer_volume_DW.append(V_DW)
    layer_volume_MD.append(V_MD)
    layer_volume_difference.append(dV)

# ============================================================
# WRITE LAYER-WISE STRAIN
# ============================================================

with open(path_DW/"strain_profile.dat", "w") as f:

    f.write("# Layer     Layer_Strain          DW_WS_volume       MD_WS_volume       dV_layer\n")

    for i in range(len(layers_DW)):

        strain = layer_volume_difference[i] / layer_volume_MD[i]

#        print(i+1, strain)

        f.write(f"{i+1} {strain:15.8f}    "
                f"{layer_volume_DW[i]:15.8f}      "
                f"{layer_volume_MD[i]:15.8f}       "
                f"{layer_volume_difference[i]:15.8f}\n")

# ============================================================
# TOTAL STRAIN OF THE ENTIRE CELL
#
# dV_total = sum_i |V_DW_i - V_MD_i|
#
# strain_total = dV_total / sum_i(V_MD_i)
# ============================================================

print(Total_dV,Total_V_MD)

total_strain = Total_dV/Total_V_MD

with open(path_DW/"Total_strain_in_cell.dat", "w") as f:

    f.write(f"Total absolute strain :     {total_strain:15.8f}\n")

print()
print("Total absolute strain =", total_strain)

# ============================================================
# CALCULATE Al AND Sc STRAIN ONLY AT DW LAYERS
#
# For each Al/Sc site:
#
# dV_i = |V_DW_i - V_MD_i|
#
# Then sum all |dV_i| for Al or Sc in the DW layer.
#
# Finally:
#
# Al strain = sum(|dV_Al|) / sum(V_MD_Al)
#
# Sc strain = sum(|dV_Sc|) / sum(V_MD_Sc)
# ============================================================

Al_dV_tot=0.0
Sc_dV_tot=0.0
Al_MD_tot=0.0
Sc_MD_tot=0.0

with open(path_DW / "DW_Al_Sc_strain.dat", "w") as f:

    f.write("# Layer    Al_strain      Sc_strain        Al_DW          Al_MD          Sc_DW          Sc_MD\n")

    for layer_number in dw_layers:

        i = layer_number - 1

        Al_DW = 0.0
        Sc_DW = 0.0
        Al_MD = 0.0
        Sc_MD = 0.0

        Al_dV = 0.0
        Sc_dV = 0.0

        # DW and MD atoms belonging to this DW layer
        for atom_DW, atom_MD in zip(layers_DW[i], layers_MD[i]):

            j_DW = atom_DW - 1
            j_MD = atom_MD - 1

            species_DW = str(poscar_DW[j_DW].specie)

            if species_DW == "Al":

                Al_DW += WS_DW[j_DW]
                Al_MD += WS_MD[j_MD]

                # Site-wise Al WS-volume change
                Al_dV += abs(WS_DW[j_DW] - WS_MD[j_MD])

            elif species_DW == "Sc":

                Sc_DW += WS_DW[j_DW]
                Sc_MD += WS_MD[j_MD]

                # Site-wise Sc WS-volume change
                Sc_dV += abs(WS_DW[j_DW] - WS_MD[j_MD])


        # Al strain
        if Al_MD != 0:

            strain_Al = Al_dV / Al_MD

        else:

            strain_Al = 0.0

        # Sc strain
        if Sc_MD != 0:

            strain_Sc = Sc_dV / Sc_MD

        else:

            strain_Sc = 0.0

        Al_dV_tot+=Al_dV
        Al_MD_tot+=Al_MD
        Sc_dV_tot+=Sc_dV
        Sc_MD_tot+=Sc_MD

        f.write(f"{layer_number:3d}{strain_Al:15.6f}       {strain_Sc:15.6f}        {Al_DW:15.6f}       {Al_MD:15.6f}       {Sc_DW:15.6f}         {Sc_MD:15.6f}\n")

# ============================================================
# TOTAL Al AND Sc STRAIN AT ALL DW LAYERS
# ============================================================

if Al_MD_tot!=0:
    strain_Al_tot=Al_dV_tot/Al_MD_tot
else:
    strain_Al_tot=0.0

if Sc_MD_tot!=0:
    strain_Sc_tot=Sc_dV_tot/Sc_MD_tot
else:
    strain_Sc_tot=0.0


with open(path_DW / "Total_Al_Sc_strain_at_DW.dat", "w") as f:

    f.write(f"Folder : {folder_number}\n")
    f.write(f"DW layers : {dw_layers}\n")
    f.write(f"Total Al strain : {strain_Al_tot:15.8f}\n")
    f.write(f"Total Sc strain : {strain_Sc_tot:15.8f}\n")

print("Total Al strain =", strain_Al_tot)
print("Total Sc strain =", strain_Sc_tot)

#        print(i+1, ((layer_volume_DW[i] - layer_volume_MD[i])/layer_volume_MD[i]), layer_volume_DW[i], layer_volume_MD[i])
#print("DW number of cells =", len(WS_DW))
#print("DW total volume    =", np.sum(WS_DW))
#print("DW cell volume     =", volume_DW)

#print()

#print("MD number of cells =", len(WS_MD))
#print("MD total volume    =", np.sum(WS_MD))
#print("MD cell volume     =", volume_MD)
