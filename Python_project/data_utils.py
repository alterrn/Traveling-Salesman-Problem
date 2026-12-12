#Task B: Data Processing Utilities

import os
import numpy as np
import pandas as pd

csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tsp50_cities.csv")
cities_df = pd.read_csv(csv_path)

# Distance Matrix Construction (50x50, full float precision)
def build_distance_matrix(df):
    coords = df[["x_km", "y_km"]].to_numpy(dtype=np.float64)
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))

DIST_MATRIX = build_distance_matrix(cities_df)

# Route Validation (checks 1-indexed city IDs 1..50)
def validate_tour(tour, num_cities=50):
    return len(tour) == num_cities and set(tour) == set(range(1, num_cities + 1))

# Rotate Tour to Start at City 1
def rotate_to_city_1(tour):
    tour = list(tour)
    idx = tour.index(1)
    return tour[idx:] + tour[:idx]

# Tour-Distance Calculation (includes closing edge back to start)
def calculate_tour_distance(tour, dist_matrix):
    if not validate_tour(tour, len(dist_matrix)):
        raise ValueError("Invalid tour: must contain each city 1..50 exactly once.")
    idx = np.array(tour) - 1
    return float(np.sum(dist_matrix[idx, np.roll(idx, -1)]))