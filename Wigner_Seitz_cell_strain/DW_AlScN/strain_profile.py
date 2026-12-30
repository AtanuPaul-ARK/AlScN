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
import math

DW = Path("/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/"
          "PBE/after_vol_rlx/001_equilibrium_positions/" 
          "0.35/010/strain_profile/")

#DW = Path("/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/PBEsol/001_equilibrium_positions/0.05/monodomain/")
path_DW = DW #/ "0.15" /  "001_intermediate_states" / "01" / "kpt_121"

MD = Path("/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/" 
          "PBE/after_vol_rlx/001_equilibrium_positions/" 
          "0.35/monodomain/")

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
#folder_number = DW.parent.parent.name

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

############### 3D strain data without summing ###############
with open(path_DW/"3D_strain_with_position.dat", "w") as f:
    for i in range(len(coords_DW)):
        f.write(f"{coords_DW[i]}" f"{WS_DW[i]}\n")

#### This portion is for checking the code #############
########################################################
with open(path_DW/"WS_volumes_with_layer_DW.dat", "w") as f:
    for n, layer in enumerate(layers_DW, 1):
        f.write(f"{n}  ")
        for i in layer:
            f.write(f"{WS_DW[i-1]:12.6f}")
        f.write("\n")

with open(path_MD/"WS_volumes_with_layer_MD.dat", "w") as f:
    for n, layer in enumerate(layers_MD, 1):
        f.write(f"{n}  ")
        for i in layer:
            f.write(f"{WS_MD[i-1]:12.6f}")
        f.write("\n")

#print(WS_DW[230-1])
##########################################
Al_dw_atom_check = [206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216]
Sc_dw_atom_check = [240]

Al_md_atom_check = [122, 132, 142, 148, 158, 168, 178, 188, 198, 206, 216]
Sc_md_atom_check = [234]

Al_dw_vol = 0
Sc_dw_vol = 0
Al_md_vol = 0
Sc_md_vol = 0
for i in Al_dw_atom_check: 
    Al_dw_vol += WS_DW[i-1]
for i in Sc_dw_atom_check:
    Sc_dw_vol += WS_DW[i-1]
for i in Al_md_atom_check:
    Al_md_vol += WS_MD[i-1]
for i in Sc_md_atom_check:
    Sc_md_vol += WS_MD[i-1]

print(Al_dw_vol, Al_md_vol, "++++", Sc_dw_vol, Sc_md_vol)

################################################################


#==================
# TOTAL Al/Sc WS VOLUME FOR EACH OF 20 LAYERS
#==================

layer_volume_DW = []

for layer in layers_DW:
    V = 0
    for i in layer:
        V = V + WS_DW[i-1]
    layer_volume_DW.append(V)

layer_volume_MD = []

for layer in layers_MD:
    V = 0
    for i in layer:
        V = V + WS_MD[i-1]
    layer_volume_MD.append(V)

squared_strain_sum = 0

with open(path_DW/"strain_profile.dat", "w") as f:
    for i in range(len(layers_DW)):
        strain = (layer_volume_DW[i] - layer_volume_MD[i]) / layer_volume_MD[i]
        squared_strain_sum +=  strain**2

#        print(strain_tot, abs(strain))

        f.write(f"{i+1} {strain:15.8f} "
                f"{layer_volume_DW[i]:15.8f} "
                f"{layer_volume_MD[i]:15.8f}\n")

rms_total_strain = math.sqrt(squared_strain_sum / len(layers_DW))

with open(path_DW/"Total_strain_in_cell.dat", "w") as f:
    f.write(f"Total Strain : {rms_total_strain:15.8f} \n")

#print(rms_total_strain)

############# Calculate Al and Sc strain contribution in the unit cell

strain_sqr_Al_cell = 0.0
strain_sqr_Sc_cell = 0.0

N_Al = 0
N_Sc = 0

with open(path_DW / "Al_Sc_strain_in_cell.dat", "w") as f:

    f.write("# Layer    Al_strain      Sc_strain       Al_DW_WS       Al_MD_WS        Sc_DW_WS       Sc_MD_WS\n")

    for i in range(len(layers_DW)):

        Al_DW = 0.0
        Sc_DW = 0.0
        Al_MD = 0.0
        Sc_MD = 0.0

        # =========================
        # DW structure
        # =========================
        for atom in layers_DW[i]:

            j = atom - 1

            if str(poscar_DW[j].specie) == "Al":
                Al_DW += WS_DW[j]

            elif str(poscar_DW[j].specie) == "Sc":
                Sc_DW += WS_DW[j]

        # =========================
        # MD structure
        # =========================
        for atom in layers_MD[i]:

            j = atom - 1

            if str(poscar_MD[j].specie) == "Al":
                Al_MD += WS_MD[j]

            elif str(poscar_MD[j].specie) == "Sc":
                Sc_MD += WS_MD[j]

        # =========================
        # Al strain
        # =========================
        if Al_MD != 0:
            strain_Al = (Al_DW - Al_MD) / Al_MD
            strain_sqr_Al_cell += strain_Al**2
            N_Al += 1
        else:
            strain_Al = 0.0

        # =========================
        # Sc strain
        # =========================
        if Sc_MD != 0:
            strain_Sc = (Sc_DW - Sc_MD) / Sc_MD
            strain_sqr_Sc_cell += strain_Sc**2
            N_Sc += 1
        else:
            strain_Sc = 0.0

        f.write(f"{i+1:3d}    {strain_Al:15.8f}    {strain_Sc:15.8f}    {Al_DW:15.8f}      {Al_MD:15.8f}       {Sc_DW:15.8f}       {Sc_MD:15.8f}\n" )


# ============================================================
# RMS Al and Sc strain over the entire unit cell.  We are not dividing using number of layers. As few layers are not having Sc. 
# ============================================================

rms_Al_strain_cell = math.sqrt(strain_sqr_Al_cell/N_Al) if N_Al > 0 else 0.0

rms_Sc_strain_cell = math.sqrt(strain_sqr_Sc_cell/N_Sc) if N_Sc > 0 else 0.0


# ============================================================
# Write total Al and Sc strain contribution
# ============================================================

with open(path_DW / "Total_Al_Sc_strain_in_cell.dat", "w") as f:

    f.write(f"Folder : {folder_number}\n")
    f.write(f"Number of layers : {len(layers_DW)}\n")
    f.write(f"Total Al strain in cell : {rms_Al_strain_cell:15.8f}\n")
    f.write(f"Total Sc strain in cell : {rms_Sc_strain_cell:15.8f}\n")


print()
print("============================================================")
print("Al/Sc strain contribution in entire unit cell")
print("============================================================")
print("Total Al strain in cell =", rms_Al_strain_cell)
print("Total Sc strain in cell =", rms_Sc_strain_cell)
print("============================================================")

print("")
print("+++++++++++++++############+++++++++++++++++++++")
print("No of layers (in the unit cell) containing Al and Sc, ",N_Al, N_Sc)
print("+++++++++++++++############+++++++++++++++++++++")
print("")

############## Calculate Al and Sc strain only at DW layers  

strain_sqr_Al_tot = 0.0
strain_sqr_Sc_tot = 0.0

N_Al = 0
N_Sc = 0

with open(path_DW / "DW_Al_Sc_strain.dat", "w") as f:
    f.write( "# Layer    Al_strain      Sc_strain        Total_WS_volume_from_Al          Total_WS_volume_from_Sc\n" )  
    f.write( "#                                          Al_at_DW       Al_at_MD          Sc_at_DW       Sc_at_MD\n" )

    for layer_number in dw_layers:

        i = layer_number - 1

        Al_DW = 0.0; Sc_DW = 0.0; Al_MD = 0.0; Sc_MD = 0.0

        # Atom indices belonging to this DW layer
        for atom in layers_DW[i]:

            j = atom - 1

#            if i == 0:
#                print("yyyyy",atom)

            # DW structure
            if str(poscar_DW[j].specie) == "Al":
                Al_DW += WS_DW[j]

            elif str(poscar_DW[j].specie) == "Sc":
                Sc_DW += WS_DW[j]

        for atom in layers_MD[i]:

            j = atom - 1

            # MD structure
            if str(poscar_MD[j].specie) == "Al":
                Al_MD += WS_MD[j]

            elif str(poscar_MD[j].specie) == "Sc":
                Sc_MD += WS_MD[j]


        # Al strain
        if Al_MD != 0:
            strain_Al = (Al_DW - Al_MD) / Al_MD
            strain_sqr_Al_tot += strain_Al**2
            N_Al += 1
        else:
            strain_Al = 0.0


        # Sc strain
        if Sc_MD != 0:
            strain_Sc = (Sc_DW - Sc_MD) / Sc_MD
            strain_sqr_Sc_tot += strain_Sc**2
            N_Sc += 1
        else:
            strain_Sc = 0.0


        f.write( f"{layer_number:3d} " f"{strain_Al:15.6f} " f"{strain_Sc:15.6f} " f"{Al_DW:15.6f} " f"{Al_MD:15.6f} " f"{Sc_DW:15.6f} "   f"{Sc_MD:15.6f}\n" )

# ============================================================
# Write total Al and Sc strain
# ============================================================

rms_total_strain_Al = math.sqrt(strain_sqr_Al_tot/N_Al) if N_Al > 0 else 0.0
rms_total_strain_Sc = math.sqrt(strain_sqr_Sc_tot/N_Sc) if N_Sc > 0 else 0.0

with open(path_DW / "Total_Al_Sc_strain_at_DW.dat", "w") as f:

    f.write(f"Folder : {folder_number}\n")
    f.write(f"DW layers : {dw_layers}\n")
    f.write(f"Total Al strain : {rms_total_strain_Al:15.8f}\n")
    f.write(f"Total Sc strain : {rms_total_strain_Sc:15.8f}\n")

print("Total Al strain =", rms_total_strain_Al)
print("Total Sc strain =", rms_total_strain_Sc)

print("")
print("+++++++++++++++############+++++++++++++++++++++")
print("No of layers (in the DWs) containing Al and Sc, ",N_Al, N_Sc)
print("+++++++++++++++############+++++++++++++++++++++")

#        print(i+1, ((layer_volume_DW[i] - layer_volume_MD[i])/layer_volume_MD[i]), layer_volume_DW[i], layer_volume_MD[i])


#print("DW number of cells =", len(WS_DW))
#print("DW total volume    =", np.sum(WS_DW))
#print("DW cell volume     =", volume_DW)

#print()

#print("MD number of cells =", len(WS_MD))
#print("MD total volume    =", np.sum(WS_MD))
#print("MD cell volume     =", volume_MD)
