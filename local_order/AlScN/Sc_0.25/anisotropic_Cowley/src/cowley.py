from src.structure import get_cation_neighbors

def calculate_cowley_parameters(structure,
    min_distance_1: float = 3.10, max_distance_1: float = 3.15,
    min_distance_2: float = 3.06, max_distance_2: float = 3.10,
    min_distance_3: float = 4.99, max_distance_3: float = 5.03,
    x_sc: float = 0.25,
):

    if not 0 < x_sc <= 1:
        raise ValueError("Sc concentration must be between 0 and 1.")

    al_indices = []

    # Find all Al atoms
    for i, site in enumerate(structure):
        if site.specie.symbol == "Al":
            al_indices.append(i)

    def calculate_alpha(min_distance, max_distance):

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
            raise ValueError("No cation neighbors found in this shell.")

        # Calculate probability of finding Sc around Al
        p_sc_al = total_sc_neighbors / total_neighbors

        # Calculate Warren-Cowley parameter
        alpha = 1 - (p_sc_al / x_sc)

        return alpha

    alpha_1 = calculate_alpha(min_distance_1, max_distance_1)
    alpha_2 = calculate_alpha(min_distance_2, max_distance_2)
    alpha_3 = calculate_alpha(min_distance_3, max_distance_3)

    return alpha_1, alpha_2, alpha_3
