from pathlib import Path
from src.cowley import calculate_cowley_parameters
from src.ordering import optimize_cowley_parameters
from src.structure import (load_structure, generate_supercell, substitute_species, get_anion_indices, save_structure,get_cation_neighbors)

print("Place the unit cell structure (POSCAR_AlN_WZ) of AlN in the folder named 'input'")

#################### Parameters to control ###########################

nx, ny, nz = 4, 4, 3
sc_percentage = 25.0

# Target Cowley parameters
target_alpha_1, target_alpha_2, target_alpha_3 = 1, 0, 0

# Simulated annealing parameters
n_steps = 30000
initial_temperature, final_temperature = 0.01, 0.0001

# Neighbor distance windows
min_distance_1, max_distance_1 = 3.10, 3.15
min_distance_2, max_distance_2 = 3.06, 3.10
min_distance_3, max_distance_3 = 4.99, 5.03

x_sc = sc_percentage / 100
random_seed = 42

####################################################

def main():

    project_dir = Path(__file__).resolve().parent
    poscar_path = project_dir / "input" / "POSCAR_AlN_WZ"

    structure = load_structure(poscar_path)
    supercell = generate_supercell(structure, (nx, ny, nz))

    # Inspect neighbors around one cation site
    for shell, minimum, maximum in [
        (1, min_distance_1, max_distance_1),
        (2, min_distance_2, max_distance_2),
        (3, min_distance_3, max_distance_3),
    ]:

        neighbor_indices, number_of_neighbors = get_cation_neighbors(supercell, 1, minimum, maximum)

        print(f"Shell {shell} neighbors:",
              [(index, f"{distance:.3f}") for index, distance in neighbor_indices],
              number_of_neighbors)

    # Substitute Al with Sc
    sc_structure = substitute_species(supercell, original_species="Al", new_species="Sc",
        substitution_percentage=sc_percentage, random_seed=random_seed,
    )

    # Calculate initial Cowley parameters
    initial_alphas = calculate_cowley_parameters(sc_structure,
        min_distance_1, max_distance_1,
        min_distance_2, max_distance_2,
        min_distance_3, max_distance_3,
        x_sc,
    )

    # Optimize the atomic arrangement
    ordered_structure, best_objective = optimize_cowley_parameters(sc_structure,
        target_alpha_1=target_alpha_1, target_alpha_2=target_alpha_2, target_alpha_3=target_alpha_3,
        n_steps=n_steps, initial_temperature=initial_temperature, final_temperature=final_temperature,
        min_distance_1=min_distance_1, max_distance_1=max_distance_1,
        min_distance_2=min_distance_2, max_distance_2=max_distance_2,
        min_distance_3=min_distance_3, max_distance_3=max_distance_3,
        x_sc=x_sc, random_seed=random_seed,
    )

    # Calculate final Cowley parameters
    final_alphas = calculate_cowley_parameters(ordered_structure,
        min_distance_1, max_distance_1,
        min_distance_2, max_distance_2,
        min_distance_3, max_distance_3,
        x_sc,
    )

    # Print results
    print(f"\nComposition: {sc_structure.composition}")
    print(f"Number of sites: {len(sc_structure)}")

    print("\nTarget Cowley parameters:")
    print(f"Alpha 1: {target_alpha_1}")
    print(f"Alpha 2: {target_alpha_2}")
    print(f"Alpha 3: {target_alpha_3}")

    print("\nInitial Cowley parameters:")
    for i, alpha in enumerate(initial_alphas, start=1):
        print(f"Alpha {i}: {alpha:.6f}")

    print("\nFinal Cowley parameters:")
    for i, alpha in enumerate(final_alphas, start=1):
        print(f"Alpha {i}: {alpha:.6f}")

    print(f"\nBest objective value: {best_objective:.8f}")

    # Number of anion sites
    anion_indices = get_anion_indices(ordered_structure)
    print(f"Number of anion sites: {len(anion_indices)}")

    # Save structures
    random_output = project_dir / "output" / "AlScN_WZ_random.vasp"
    save_structure(sc_structure, random_output)

    optimized_output = project_dir / "output" / "AlScN_WZ_aniso.vasp"
    save_structure(ordered_structure, optimized_output)


if __name__ == "__main__":
    main()
