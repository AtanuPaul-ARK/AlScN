import random
import math
from src.cowley import calculate_cowley_parameters

def swap_al_sc(structure, random_seed=None):

    swapped_structure = structure.copy()

    al_indices = []
    sc_indices = []

    for i, site in enumerate(swapped_structure):
        if site.specie.symbol == "Al":
            al_indices.append(i)

        elif site.specie.symbol == "Sc":
            sc_indices.append(i)

    if not al_indices or not sc_indices:
        raise ValueError("Both Al and Sc atoms must be present.")

    rng = random.Random(random_seed)

    al_index = rng.choice(al_indices)
    sc_index = rng.choice(sc_indices)

    swapped_structure[al_index] = "Sc"
    swapped_structure[sc_index] = "Al"

    return swapped_structure


def calculate_objective(structure, target_alpha_1: float, target_alpha_2: float, target_alpha_3: float,
    min_distance_1: float = 3.10, max_distance_1: float = 3.15,
    min_distance_2: float = 3.06, max_distance_2: float = 3.10,
    min_distance_3: float = 4.99, max_distance_3: float = 5.03,
    x_sc: float = 0.25,
) -> float:

    alpha_1, alpha_2, alpha_3 = calculate_cowley_parameters(structure,
        min_distance_1=min_distance_1, max_distance_1=max_distance_1,
        min_distance_2=min_distance_2, max_distance_2=max_distance_2,
        min_distance_3=min_distance_3, max_distance_3=max_distance_3,
        x_sc=x_sc,
    )

    objective = ((alpha_1 - target_alpha_1)**2 + (alpha_2 - target_alpha_2)**2 + (alpha_3 - target_alpha_3)**2)

    return objective


def accept_move(old_objective: float, new_objective: float, temperature: float, rng) -> bool:

    delta = new_objective - old_objective

    if delta <= 0:
        return True

    probability = math.exp(-delta / temperature)

    return rng.random() < probability


def optimize_cowley_parameters(structure, target_alpha_1: float, target_alpha_2: float, target_alpha_3: float,
    n_steps: int = 50000, initial_temperature: float = 0.01, final_temperature: float = 0.0001,
    min_distance_1: float = 3.10, max_distance_1: float = 3.15,
    min_distance_2: float = 3.06, max_distance_2: float = 3.10,
    min_distance_3: float = 4.99, max_distance_3: float = 5.03,
    x_sc: float = 0.25, random_seed: int = 42,
):

    if n_steps < 2:
        raise ValueError("n_steps must be at least 2.")

    if initial_temperature <= 0 or final_temperature <= 0:
        raise ValueError("Temperatures must be positive.")

    if final_temperature > initial_temperature:
        raise ValueError("Final temperature must not exceed initial temperature.")

    distance_windows = [
        (min_distance_1, max_distance_1),
        (min_distance_2, max_distance_2),
        (min_distance_3, max_distance_3),
    ]

    for minimum, maximum in distance_windows:
        if minimum < 0 or minimum >= maximum:
            raise ValueError("Invalid minimum and maximum distances.")

    rng = random.Random(random_seed)

    current_structure = structure.copy()

    current_objective = calculate_objective(current_structure, target_alpha_1, target_alpha_2, target_alpha_3,
        min_distance_1, max_distance_1,
        min_distance_2, max_distance_2,
        min_distance_3, max_distance_3,
        x_sc,
    )

    best_structure = current_structure.copy()
    best_objective = current_objective

    for step in range(n_steps):

        fraction = step / (n_steps - 1)

        temperature = (initial_temperature * (final_temperature / initial_temperature) ** fraction)

        trial_structure = swap_al_sc(current_structure, random_seed=rng.randint(0, 1000000))

        trial_objective = calculate_objective(trial_structure, target_alpha_1, target_alpha_2, target_alpha_3,
            min_distance_1, max_distance_1,
            min_distance_2, max_distance_2,
            min_distance_3, max_distance_3,
            x_sc,
        )

        if accept_move(current_objective, trial_objective, temperature, rng):

            current_structure = trial_structure
            current_objective = trial_objective

        if current_objective < best_objective:

            best_structure = current_structure.copy()
            best_objective = current_objective

    return best_structure, best_objective
