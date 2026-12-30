from src.structure import get_cation_neighbors

def calculate_cowley_parameter(
    structure,
    min_distance: float = 2.5,
    max_distance: float = 5.2,
    x_sc: float = 0.25,
) -> float:

    if not 0 < x_sc <= 1:
        raise ValueError("Sc concentration must be between 0 and 1.")

    al_indices = []

    # Find all Al atoms
    for i, site in enumerate(structure):
        if site.specie.symbol == "Al":
            al_indices.append(i)

    total_neighbors = 0
    total_sc_neighbors = 0

    # Examine neighbors around every Al atom
    for site_index in al_indices:

        neighbors, number_of_neighbors = get_cation_neighbors(
            structure,
            site_index,
            min_distance,
            max_distance,
        )

        for index, distance in neighbors:

            total_neighbors += 1

            if structure[index].specie.symbol == "Sc":
                total_sc_neighbors += 1

    if total_neighbors == 0:
        raise ValueError("No cation neighbors found.")

    # Calculate probability of finding Sc around Al
    p_sc_al = total_sc_neighbors / total_neighbors

    # Calculate Warren-Cowley parameter
    alpha_1 = 1 - (p_sc_al / x_sc)

    return alpha_1