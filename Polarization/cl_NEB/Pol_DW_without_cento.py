#from ase.io import read

#%%
from pymatgen.core import Structure
from pymatgen.io.vasp import Outcar
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pathlib import Path
import numpy as np

base = Path("/home/atanu/Calculation/VASP/Nitride_ferro/AlScN_DW_Paillard/Calculation/cleaned_data_and_input/My_cal/new_with_ecut_520/PBE/"
            "after_vol_rlx/002_transition_path/0.35/002_neb/kpt_111/combined_path/")

polarization_factor = 1602.176634  # Convesion factor from electron charge/Ang^2 to micro-C/cm^2
dipole_factor = 1.602176634        # multiplied by e^(-21)  micro-C . cm
Born_charge_file = "Avg_born_charges_0.333.dat"
max_image_folder = 48

Al_N_bond_distance_max = 3

for i_folder in range(max_image_folder + 1):
    path = base / f"{i_folder:02d}"
#    print(path)

#%%
### Read the noncentro structre and convert then in cart and direct coordinate  ##################
    poscar_noncentro = Structure.from_file(path/"CONTCAR")
    poscar_noncentro_cart = poscar_noncentro.cart_coords
    poscar_noncentro_frac = poscar_noncentro.frac_coords
    species = [str(site.specie) for site in poscar_noncentro]

    total_atoms = len(poscar_noncentro_frac)
    a = poscar_noncentro.lattice.a; b = poscar_noncentro.lattice.b; c = poscar_noncentro.lattice.c
    volume = poscar_noncentro.volume

    #%%
    ### Read the centro structre and convert then in cart and direct coordinate
    poscar_centro    = Structure.from_file("10_4_3_H5.cube.vasp")
    poscar_centro_cart    = poscar_centro.cart_coords
    poscar_centro_frac    = poscar_centro.frac_coords

    #%%
    if len(poscar_noncentro_frac) != len(poscar_centro_frac):
        print("Number of atoms are different between noncentro.vasp and 10_4_3_H5.cube.vasp. They should be same! ")

    #%%
    #n_a, n_b, n_c = map(int,input("Enter the supercell size, ordering should be a, b, c: ").split())

    n_a, n_b, n_c = 10, 4, 3

    half_atoms = (n_a * n_b * n_c * 4) // 2
    a_bin_size = 1/(n_a*2);  b_bin_size = 1/(n_b*2);  c_bin_size = 1/(n_c*2)    # the factor 2 comes due to 2 layers in primitive cell in each direction

    poscar_centro_frac_new = poscar_centro_frac.copy()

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

                poscar_centro_frac_new[i] = poscar_centro_frac[j]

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

                poscar_centro_frac_new[i] = poscar_centro_frac[j]

    #%%
    # Read first 9 lines of original POSCAR
    with open(path/"CONTCAR", "r") as f:
        header = f.readlines()[:8]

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

    with open(Born_charge_file) as f:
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
    c_hat = poscar_noncentro.lattice.matrix[2]
    c_hat = c_hat / np.linalg.norm(c_hat)

    with open(path/"layer_Polarization_other.dat", "w") as f, open(path/"layer_Polarization_per_species_other.dat", "w") as fi:
        f.write("# layer      Dipole moment from Al           Dipole moment from Sc               Total Dipole moment      Unit in  (e^(-21)  micro-C . cm)\n")
        fi.write("# layer      Dipole moment per Al           Dipole moment per Sc                 Unit in  (e^(-21)  micro-C . cm)\n")
        for i in range(1,n_a*2 + 1):
            a_bin = i * a_bin_size ; a_bin1 = (i - 1) * a_bin_size           
            Pola_Al = np.zeros(3)
            Pola_Sc = np.zeros(3)
            
            n_Al = 0 ; n_Sc = 0

            for i1 in range(half_atoms):
                
                if poscar_centro_frac_new[i1,0] >= a_bin1 and poscar_centro_frac_new[i1,0] < a_bin:
                    
                    basal_N = []
                    A_cart = poscar_noncentro_cart[i1]
                    neighbor = 0

                    for j1 in range(half_atoms,total_atoms):

                        d_frac = poscar_noncentro_frac[j1] - poscar_noncentro_frac[i1]    
                        d_frac -= np.round(d_frac)
                        d_cart = poscar_noncentro.lattice.get_cartesian_coords(d_frac)
                        dist = np.linalg.norm(d_cart)

                        if dist < Al_N_bond_distance_max:
                            dc = abs(np.dot(d_cart,c_hat))
                            neighbor = neighbor + 1
    #                        print("neighbor of Al or Sc: ",i1,"is",j1," for layer ",i)

                            if dc <= 0.8 :
                                N_position = A_cart + d_cart

                                basal_N.append(N_position)

                    if len(basal_N) != 3:
    #                    print("Warning: A-site",i1," has",len(basal_N)," basal N atoms")           
                        continue

                    basal_center = np.mean(basal_N, axis=0)
                    Al_N_dist_cart = A_cart - basal_center

                    if species[i1] == "Al": 
                        z = Al_Z
                        Pola_Al = Pola_Al +  np.dot(z, Al_N_dist_cart)
                        n_Al = n_Al + 1
                    if species[i1] == "Sc":
                        z = Sc_Z
                        Pola_Sc = Pola_Sc +  np.dot(z, Al_N_dist_cart)
                        n_Sc = n_Sc + 1
                
            dipole_Al = dipole_factor * Pola_Al
            dipole_Sc = dipole_factor * Pola_Sc
            dipole_layer = dipole_factor * (Pola_Al + Pola_Sc)

            Pola_tot   = Pola_tot + (polarization_factor/volume) * (Pola_Al + Pola_Sc)

            f.write(
                    f"{i:4d} "
                    f"{dipole_Al[0]:12.4f} {dipole_Al[1]:9.4f} {dipole_Al[2]:9.4f} "
                    f"{dipole_Sc[0]:14.4f} {dipole_Sc[1]:9.4f} {dipole_Sc[2]:9.4f} "  
                    f"{dipole_layer[0]:14.4f} {dipole_layer[1]:9.4f} {dipole_layer[2]:9.4f}\n"
                    )

    #        print(i,"++++",n_Al,n_Sc,n_N)

            fi.write(f"{i:4d} "
                    f"{dipole_Al[0]/n_Al:12.4f} {dipole_Al[1]/n_Al:9.4f} {dipole_Al[2]/n_Al:9.4f} "
                    f"{dipole_Sc[0]/n_Sc:14.4f} {dipole_Sc[1]/n_Sc:9.4f} {dipole_Sc[2]/n_Sc:9.4f}\n"
                    )

        print(f"Total Polarization (micro-C/cm^2) is : "
        f"{i_folder}   {Pola_tot[0]:10.4f} {Pola_tot[1]:10.4f} {Pola_tot[2]:10.4f}")
    # %%
