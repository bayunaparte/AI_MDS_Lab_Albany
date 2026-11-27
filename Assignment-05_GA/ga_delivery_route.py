"""TFB2073 - Genetic Algorithm for Delivery Route Optimisation.

Fictional seven-location distance matrix supplied with the assignment.
Run: python ga_delivery_route.py
Only Python's standard library is needed.
"""

import random
from itertools import permutations
from pathlib import Path

# Depot A is fixed; chromosomes contain each delivery stop B-G exactly once.
DEPOT = 'A'
DELIVERY_STOPS = ('B', 'C', 'D', 'E', 'F', 'G')
LOCATIONS = ('A', 'B', 'C', 'D', 'E', 'F', 'G')
DISTANCES_KM = (
    (0, 4, 8, 6, 7, 9, 5),
    (4, 0, 5, 7, 3, 8, 6),
    (8, 5, 0, 4, 6, 3, 7),
    (6, 7, 4, 0, 5, 6, 8),
    (7, 3, 6, 5, 0, 4, 6),
    (9, 8, 3, 6, 4, 0, 5),
    (5, 6, 7, 8, 6, 5, 0),
)
LOCATION_INDEX = {stop: i for i, stop in enumerate(LOCATIONS)}

# Fixed seed makes the GA's stochastic results reproducible.
RANDOM_SEED = 42
POPULATION_SIZE = 100
GENERATIONS = 150  # At least 50 are required by the assignment.
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.90
MUTATION_RATE = 0.20
ELITE_COUNT = 2


def validate_route(chromosome):
    """Ensure the chromosome is one permutation of B-G, no duplicates."""
    if len(chromosome) != len(DELIVERY_STOPS) or set(chromosome) != set(DELIVERY_STOPS):
        raise ValueError(f'Invalid delivery route: {chromosome}')


def route_distance_km(chromosome):
    """Sum A -> six stops -> A, including the return to depot."""
    validate_route(chromosome)
    full_route = (DEPOT,) + tuple(chromosome) + (DEPOT,)
    return sum(
        DISTANCES_KM[LOCATION_INDEX[start]][LOCATION_INDEX[end]]
        for start, end in zip(full_route, full_route[1:])
    )


def initialise_population(rng):
    """Generate valid chromosome permutations of B-G."""
    return [tuple(rng.sample(DELIVERY_STOPS, len(DELIVERY_STOPS)))
            for _ in range(POPULATION_SIZE)]


def tournament_selection(population, rng):
    """Pick the shortest of three randomly chosen candidate parent routes."""
    candidates = rng.sample(population, TOURNAMENT_SIZE)
    return min(candidates, key=route_distance_km)


def order_crossover(parent_one, parent_two, rng):
    """Order crossover (OX): copy one parent segment; fill remaining in order.

    This preserves every delivery stop exactly once without duplicating genes.
    """
    length = len(parent_one)
    left, right = sorted(rng.sample(range(length), 2))
    offspring = [None] * length
    offspring[left:right + 1] = parent_one[left:right + 1]

    # Read the second parent cyclically, beginning after the copied segment.
    insertion_positions = list(range(right + 1, length)) + list(range(right + 1))
    candidate_order = list(parent_two[right + 1:]) + list(parent_two[:right + 1])
    unused_stops = (stop for stop in candidate_order if stop not in offspring)
    for position in insertion_positions:
        if offspring[position] is None:
            offspring[position] = next(unused_stops)
    child = tuple(offspring)
    validate_route(child)
    return child


def swap_mutation(chromosome, rng):
    """Swap two delivery stops; still leaves a valid permutation."""
    mutated = list(chromosome)
    first, second = rng.sample(range(len(mutated)), 2)
    mutated[first], mutated[second] = mutated[second], mutated[first]
    return tuple(mutated)


def run_genetic_algorithm():
    """Minimise route distance using selection, OX, mutation and elitism."""
    rng = random.Random(RANDOM_SEED)
    population = initialise_population(rng)
    history = []

    for _ in range(GENERATIONS):
        ranked = sorted(population, key=route_distance_km)
        history.append(route_distance_km(ranked[0]))
        next_generation = ranked[:ELITE_COUNT]  # Preserve the best two unchanged.

        while len(next_generation) < POPULATION_SIZE:
            parent_one = tournament_selection(population, rng)
            parent_two = tournament_selection(population, rng)
            child = (order_crossover(parent_one, parent_two, rng)
                     if rng.random() < CROSSOVER_RATE else parent_one)
            if rng.random() < MUTATION_RATE:
                child = swap_mutation(child, rng)
            next_generation.append(child)
        population = next_generation

    champion = min(population, key=route_distance_km)
    return champion, route_distance_km(champion), history


def exact_check():
    """Optional audit: for six stops, all 6! = 720 routes can be enumerated."""
    optimal = min(permutations(DELIVERY_STOPS), key=route_distance_km)
    return optimal, route_distance_km(optimal)


def main():
    best_route, best_distance, convergence = run_genetic_algorithm()
    full_route = (DEPOT,) + best_route + (DEPOT,)
    print('TFB2073 - GA DELIVERY ROUTE OPTIMISATION')
    print(f'Fixed random seed: {RANDOM_SEED}')
    print(f'Population: {POPULATION_SIZE} | Generations: {GENERATIONS}')
    print('Best route: ' + ' -> '.join(full_route))
    print(f'Total distance: {best_distance} km')
    print(f'Initial best distance: {convergence[0]} km')
    print(f'Final best distance: {convergence[-1]} km')

    # Independent exhaustive verification is possible on this small problem.
    audit_route, audit_distance = exact_check()
    print(f'Exact exhaustive-check minimum: {audit_distance} km (720 permutations)')
    print('GA attained global minimum: ' + str(best_distance == audit_distance))

    # Save copied-console evidence for inclusion in the assignment folder.
    output_path = Path(__file__).resolve().parent / 'console_output.txt'
    lines = [
        'TFB2073 - GA DELIVERY ROUTE OPTIMISATION',
        f'Fixed random seed: {RANDOM_SEED}',
        f'Population: {POPULATION_SIZE} | Generations: {GENERATIONS}',
        'Best route: ' + ' -> '.join(full_route),
        f'Total distance: {best_distance} km',
        f'Initial best distance: {convergence[0]} km',
        f'Final best distance: {convergence[-1]} km',
        f'Exact exhaustive-check minimum: {audit_distance} km (720 permutations)',
        'GA attained global minimum: ' + str(best_distance == audit_distance),
    ]
    output_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
