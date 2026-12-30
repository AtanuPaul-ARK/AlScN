from pathlib import Path
from src.cowley import calculate_cowley_parameter
from src.ordering import optimize_cowley_parameter
from src.structure import (load_structure, generate_supercell, substitute_species, get_anion_indices, save_structure, get_cation_neighbors)

print("Place the unit cell structure (POSCAR_AlN_WZ) of AlN in the folder named 'input'")

#################### parameters to control ###########################
nx, ny, nz = 4, 4, 2       # supercell size
sc_percentage = 25.0       # out of 100 
target_alpha = 0.00       # Target Cowley parameter

n_steps=5000               #
initial_temperature=0.01    #  Monte Carlo
final_temperature=0.0001    #  

min_distance = 2.5
max_distance = 5.2
x_sc = sc_percentage/100
random_seed = 42

####################################################

def main():
    project_dir = Path(__file__).resolve().parent
    poscar_path = project_dir / "input" / "POSCAR_AlN_WZ"
    structure = load_structure(poscar_path)
    supercell = generate_supercell(structure, (nx, ny, nz))

    neighbor_indices, number_of_neighbors = get_cation_neighbors(supercell, 1, min_distance, max_distance)    ### 1 is the atom index

    print("Neighbor information:",
    [(index, f"{distance:.3f}") for index, distance in neighbor_indices], number_of_neighbors,
    )

    sc_structure = substitute_species(supercell, original_species="Al", new_species="Sc", substitution_percentage=sc_percentage, random_seed=random_seed)

    # Optimize the atomic arrangement
    ordered_structure, best_objective = optimize_cowley_parameter(sc_structure, target_alpha=target_alpha, n_steps=n_steps, initial_temperature=initial_temperature,
        final_temperature=final_temperature,
        min_distance=min_distance,
        max_distance=max_distance,
        x_sc=x_sc,
        random_seed=random_seed,
    )

    # Calculate initial and final Cowley parameters
    initial_alpha = calculate_cowley_parameter(sc_structure, min_distance=min_distance, max_distance=max_distance, x_sc=x_sc)

    final_alpha = calculate_cowley_parameter(ordered_structure, min_distance=min_distance, max_distance=max_distance, x_sc=x_sc)

    # Print results
    print(f"Composition: {sc_structure.composition}")
    print(f"Number of sites: {len(sc_structure)}")
    print(f"Target Cowley parameter: {target_alpha}")
    print(f"Initial Cowley parameter: {initial_alpha}")
    print(f"Final Cowley parameter: {final_alpha}")
    print(f"Best objective value: {best_objective:.8f}")

    # Number of anion sites
    anion_indices = get_anion_indices(ordered_structure)
    print(f"Number of anion sites: {len(anion_indices)}")

    # Save random structure
    random_output = project_dir / "output" / "AlScN_WZ_random"
    save_structure(sc_structure, random_output)

    # Save optimized structure
    optimized_output = project_dir / "output" / "AlScN_WZ_alpha_-0.25"
    save_structure(ordered_structure, optimized_output)

if __name__ == "__main__":
    main()
