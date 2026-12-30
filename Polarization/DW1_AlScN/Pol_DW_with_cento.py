#from ase.io import read

#%%
from pymatgen.core import Structure
from pymatgen.io.vasp import Outcar
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pathlib import Path
import numpy as np

base = Path("/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/PBE/checking_different_DW/working_with_SQS/001_equilibrium_positions/")
path = base / "0.30" /  "008"

born_file = "Avg_born_charges_0.292.dat"


polarization_factor = 1602.176634  # Convesion factor from electron charge/Ang^2 to micro-C/cm^2
dipole_factor = 1.602176634        #   micro-C . cm  x  e^(-21)

#%%
### Read the noncentro structre and convert then in cart and direct coordinate  ##################
poscar_noncentro = Structure.from_file(path/"CONTCAR")
poscar_noncentro_cart = poscar_noncentro.cart_coords
poscar_noncentro_frac = poscar_noncentro.frac_coords
species = [str(site.specie) for site in poscar_noncentro]

total_atoms = len(poscar_noncentro_frac)
a = poscar_noncentro.lattice.a; b = poscar_noncentro.lattice.b; c = poscar_noncentro.lattice.c
volume = poscar_noncentro.volume

print(volume)
#%%
### Read the centro structre and convert then in cart and direct coordinate
poscar_centro    = Structure.from_file("10_2_2_H5.vasp")
poscar_centro_cart    = poscar_centro.cart_coords
poscar_centro_frac    = poscar_centro.frac_coords

#%%
if len(poscar_noncentro_frac) != len(poscar_centro_frac):
    print("Number of atoms are different between noncentro.vasp and 10_2_2_H5.vasp. They should be same! ")

#n_a, n_b, n_c = map(int,input("Enter the supercell size, ordering should be a, b, c: ").split())
n_a, n_b, n_c =  10, 2, 2

half_atoms = (n_a * n_b * n_c * 8) // 2
a_bin_size = 1/(n_a*2) ;  b_bin_size = 1/(n_b*4);  c_bin_size = 1/(n_c*4)    # the factor 2 comes due to 2 layers in primitive cell in each direction

poscar_centro_frac_new = poscar_centro_frac.copy()

#%%
for i in range(half_atoms):
 
    for j in range(half_atoms):

        dx = abs(poscar_noncentro_frac[i,0] - poscar_centro_frac[j,0])
        dy = abs(poscar_noncentro_frac[i,1] - poscar_centro_frac[j,1])
        dz = abs(poscar_noncentro_frac[i,2] - poscar_centro_frac[j,2])

        if dx > 1/2:
            dx = 1 - dx
        
        if dy > 1/2:
            dy = 1 - dy
        
        if dz > 1/2:
            dz = 1 - dz
        
        
        if dx <= a_bin_size/1.5 and dy <= b_bin_size/1.5 and dz <= c_bin_size/1.5:

            poscar_centro_frac_new[i] = poscar_centro_frac[j] + 0.005

#%%            

for i in range(half_atoms,total_atoms):

    for j in range(half_atoms,total_atoms):

        dx = abs(poscar_noncentro_frac[i,0] - poscar_centro_frac[j,0])
        dy = abs(poscar_noncentro_frac[i,1] - poscar_centro_frac[j,1])
        dz = abs(poscar_noncentro_frac[i,2] - poscar_centro_frac[j,2])

        if dx > 1/2:
            dx = 1 - dx
        
        if dy > 1/2:
            dy = 1 - dy
        
        if dz > 1/2:
            dz = 1 - dz
        
        
        if dx <= a_bin_size/1.5 and dy <= b_bin_size/1.5 and dz <= c_bin_size/1.5:

            poscar_centro_frac_new[i] = poscar_centro_frac[j] + 0.005
            
#%%
# Read first 9 lines of original POSCAR
with open(path/"CONTCAR", "r") as f:
    header = f.readlines()[:8]

# Write new file
with open(path/"centro_generated.vasp", "w") as f:

    # write POSCAR header
    f.writelines(header)

    # write new fractional coordinates
    for x, y, z in poscar_centro_frac_new:
        f.write(f"{x:16.10f} {y:16.10f} {z:16.10f}\n")


poscar_centro_cart = poscar_noncentro.lattice.get_cartesian_coords(poscar_centro_frac_new)

#%%
#print(poscar_centro_cart[:])
### Read "born_charge_noncentro" containing the born charge of different species of the noncentro #####
### the born charge is written in matrix format #####

Al_Z = []
Sc_Z = []
N_Z = []
total_Z = []

data = []

with open(born_file) as f:
    for line in f:
        parts = line.split()

        if len(parts) == 3:
            try:
                row = [float(x) for x in parts]
                data.append(row)
            except ValueError:
                pass

data = np.array(data)

Al_Z = data[0:3]
Sc_Z = data[3:6]
N_Z  = data[6:9]
total_Z = data[9:12]

#%%
Pola_tot = np.zeros(3)

with open(path/"layer_Polarization.dat", "w") as f, open(path/"layer_Polarization_per_species.dat", "w") as fi:

    for i in range(1,n_a*2 + 1):
        a_bin = i * a_bin_size ; a_bin1 = (i - 1) * a_bin_size           
        Pola_Al = np.zeros(3)
        Pola_Sc = np.zeros(3)
        Pola_N  = np.zeros(3)
        n_Al = 0 ; n_Sc = 0; n_N = 0

        layer_pos_tot = np.zeros(3)

        print("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")

        for j in range(total_atoms):
         
            if poscar_centro_frac_new[j,0] >= a_bin1 and poscar_centro_frac_new[j,0] < a_bin:
         
                d_frac = poscar_noncentro_frac[j] - poscar_centro_frac_new[j]
                d_frac -= np.round(d_frac)
                d_cart = poscar_noncentro.lattice.get_cartesian_coords(d_frac)

                layer_pos_tot = layer_pos_tot + poscar_noncentro_frac[j]

                print(i,"+++++++++++",j+1,"+++++++",poscar_noncentro_cart[j])

                if species[j] == "Al": 
                    z = Al_Z
                    Pola_Al = Pola_Al +  np.dot(z, d_cart)
                    n_Al = n_Al + 1
                if species[j] == "Sc":
                    z = Sc_Z
                    Pola_Sc = Pola_Sc +  np.dot(z, d_cart)
                    n_Sc = n_Sc + 1
                if species[j] == "N":
                    z = N_Z
                    Pola_N = Pola_N +  np.dot(z, d_cart)
                    n_N = n_N + 1

        dipole_Al = dipole_factor * Pola_Al    
        dipole_Sc = dipole_factor * Pola_Sc
        dipole_N  = dipole_factor * Pola_N
        dipole_layer = dipole_factor * (Pola_Al + Pola_Sc + Pola_N)
       
        print("Total atoms ",i,"+++",n_Al + n_Sc + n_N)

        layer_pos_avg_frac = layer_pos_tot / (n_Al + n_Sc + n_N)
        layer_pos_avg = poscar_noncentro.lattice.get_cartesian_coords(layer_pos_avg_frac)
#        print(d_cart_layer_avg, n_Al , n_Sc , n_N)

        Pola_tot   = Pola_tot + (polarization_factor/volume) * (Pola_Al + Pola_Sc + Pola_N)

        f.write(
                f"{i:4d} "
                f"{layer_pos_avg[0]:12.4f} {layer_pos_avg[1]:9.4f} {layer_pos_avg[2]:9.4f} "
                f"{dipole_Al[0]:12.4f} {dipole_Al[1]:9.4f} {dipole_Al[2]:9.4f} "
                f"{dipole_Sc[0]:14.4f} {dipole_Sc[1]:9.4f} {dipole_Sc[2]:9.4f} "
                f"{dipole_N[0]:14.4f}  {dipole_N[1]:9.4f}  {dipole_N[2]:9.4f} "
                f"{dipole_layer[0]:14.4f} {dipole_layer[1]:9.4f} {dipole_layer[2]:9.4f}\n"
                )

#        print(i,"++++",n_Al,n_Sc,n_N)

        fi.write(f"{i:4d} "
                 f"{layer_pos_avg[0]:12.4f} {layer_pos_avg[1]:9.4f} {layer_pos_avg[2]:9.4f} "
                 f"{dipole_Al[0]/n_Al:12.4f} {dipole_Al[1]/n_Al:9.4f} {dipole_Al[2]/n_Al:9.4f} "
                 f"{dipole_Sc[0]/n_Sc:14.4f} {dipole_Sc[1]/n_Sc:9.4f} {dipole_Sc[2]/n_Sc:9.4f} "
                 f"{dipole_N[0]/n_N:14.4f}   {dipole_N[1]/n_N:9.4f}   {dipole_N[2]/n_N:9.4f}"
                 f"{dipole_layer[0]/(n_Al + n_Sc):14.4f} {dipole_layer[1]/(n_Al + n_Sc):9.4f} {dipole_layer[2]/(n_Al + n_Sc):9.4f}\n"
                 )

    print(f"Total Polarization (micro-C/cm^2) is : "
      f"{Pola_tot[0]:10.4f} {Pola_tot[1]:10.4f} {Pola_tot[2]:10.4f}")
# %%
