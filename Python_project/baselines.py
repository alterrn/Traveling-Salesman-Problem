#Task B: Baselines

import numpy as np
from data_utils import rotate_to_city_1

# Baseline 1: Seed-Controlled Random Valid Tour
def generate_random_tour(seed=42, num_cities=50):
    rng = np.random.default_rng(seed)
    return rotate_to_city_1(rng.permutation(np.arange(1, num_cities + 1)))

# Baseline 2: Nearest-Neighbor Tour starting from City 1 (ties broken by smaller city ID)
def generate_nearest_neighbor_tour(dist_matrix, start_city=1):
    
    unvisited = set(range(1, len(dist_matrix) +1)) - {start_city}
    tour = [start_city]

    while unvisited:
        # Sort candidate IDs ascending so ties automatically pick the smaller city_id
        current = tour[-1]
        next_city = min(
            sorted(unvisited),
            key=lambda cid: dist_matrix[current - 1, cid - 1]
        )
        tour.append(next_city)
        unvisited.remove(next_city)
    return tour