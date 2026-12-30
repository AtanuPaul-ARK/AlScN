import random
from pathlib import Path
from pymatgen.core import Structure

##########  Load the unit cell ################################

#poscar_path = Path(__file__).resolve().parent.parent / "input" / "POSCAR_AlN_WZ"

def load_structure(poscar_path: str | Path) -> Structure:

    poscar_path = Path(poscar_path)

    if not poscar_path.is_file():
        raise FileNotFoundError(f"Structure file not found: {poscar_path}")

    structure = Structure.from_file(poscar_path)

    if not structure.is_ordered:
        raise ValueError("Input structure must be fully ordered.")

#    print("Structure loaded successfully.")
#    print(f"Number of atoms: {len(structure)}")
#    print(f"Composition: {structure.composition}")
#    print(f"Lattice parameters: {structure.lattice.parameters}")
    
#    print("Atomic positions (fractional coordinates):")
#    for i, site in enumerate(structure):
#        x, y, z = site.frac_coords
#        print(f"Atom {i}: {site.specie}  {x:.6f}  {y:.6f}  {z:.6f}")

    return structure

#structure = load_structure(poscar_path)

#################### Make a super cell of size (nx x ny x nz) using supercell_matrix ##########################

def generate_supercell(structure: Structure, supercell_matrix: tuple[int, int, int]) -> Structure:

    if len(supercell_matrix) != 3 or any(not isinstance(n, int) or n <= 0 for n in supercell_matrix):
        raise ValueError("Supercell dimensions must be three positive integers.")

    supercell = structure.copy()
    supercell.make_supercell(supercell_matrix)

#    print(supercell)

#    print("\nSupercell generated successfully.")
#    print(f"Supercell matrix: {supercell_matrix}")
#    print(f"Number of atoms: {len(supercell)}")
#    print(f"Composition: {supercell.composition}")
#    print(f"Lattice parameters: {supercell.lattice.parameters}")

    return supercell

#structure = load_structure(poscar_path)
#supercell = generate_supercell(structure,(4, 4, 2))

def substitute_species(structure: Structure, original_species: str, new_species: str, substitution_percentage: float, random_seed: int = 42) -> Structure:

    if not 0 < substitution_percentage <= 100:
        raise ValueError("Substitution percentage must be between 0 and 100.")

    substituted_structure = structure.copy()
    candidate_indices = []
    for i, site in enumerate(substituted_structure):
        if site.specie.symbol == original_species:
            candidate_indices.append(i)
    
    total_candidates = len(candidate_indices)
    substitution_fraction = substitution_percentage / 100
    calculated_substitutions = total_candidates * substitution_fraction
    num_substitutions = round(calculated_substitutions)

#    print("Total Al atoms:", total_candidates)
#    print("Substitution fraction:", substitution_fraction)
#    print("Calculated substitutions:", calculated_substitutions)
#    print("Rounded substitutions:", num_substitutions)

    if not 0 < num_substitutions <= len(candidate_indices):
        raise ValueError("Invalid number of substitutions.")

    rng = random.Random(random_seed)
    selected_indices = rng.sample(candidate_indices, num_substitutions)
    
    for index in selected_indices:
        substituted_structure[index] = new_species

    substituted_structure = substituted_structure.get_sorted_structure()

#    print(selected_indices)
#    print(substituted_structure)

    return substituted_structure

#structure = load_structure(poscar_path)
#supercell = generate_supercell(structure,(4, 4, 2))
#substituted_structure = substitute_species(supercell, "Al", "Sc", 25, random_seed = 42)

def get_cation_indices(structure: Structure):
    cation_indices = []

    for i, site in enumerate(structure):
        if site.specie.symbol == "Al" or site.specie.symbol == "Sc":
            cation_indices.append(i)

    return cation_indices

def get_anion_indices(structure: Structure):
    anion_indices = []

    for i, site in enumerate(structure):
        if site.specie.symbol == "N":
            anion_indices.append(i)

    return anion_indices

def get_cation_neighbors(structure: Structure, site_index: int, min_distance: float, max_distance: float):

    if min_distance < 0 or min_distance >= max_distance:
        raise ValueError("Invalid minimum and maximum distances.")

    neighbors = structure.get_neighbors(structure[site_index], max_distance)

    neighbor_indices = []

    for neighbor in neighbors:
        if (neighbor.specie.symbol in ("Al", "Sc") and min_distance <= neighbor.nn_distance <= max_distance):
            neighbor_indices.append((int(neighbor.index), float(neighbor.nn_distance)))

    neighbor_indices.sort(key=lambda x: x[1])
    number_of_neighbors = len(neighbor_indices)
#    print(neighbor_indices)

    return neighbor_indices, number_of_neighbors

#neighbor_indices = get_cation_neighbors(substituted_structure, 2, 3.2)

def save_structure(structure: Structure, output_path: str | Path) -> None:

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_structure = structure.get_sorted_structure(
        key=lambda site: {"Al": 0, "Sc": 1, "N": 2}[site.specie.symbol]
    )

    sorted_structure.to(filename=output_path, fmt="poscar")

#if __name__ == "__main__":
#    structure = load_structure(poscar_path)

#if __name__ == "__main__":

#    structure = load_structure(poscar_path)

#    supercell = generate_supercell(
#        structure,
#        (4, 4, 2),
#    )