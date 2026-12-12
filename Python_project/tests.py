#Algorithms tests

import random
import numpy as np
from data_utils import cities_df, DIST_MATRIX, validate_tour, calculate_tour_distance
import simulated_annealing as sa_module      # the module whose distance calls are counted in test_sa
import genetic_algorithm as ga_module        # the module whose distance calls are counted in test_ga
from simulated_annealing import simulated_annealing
from genetic_algorithm import run_ga, order_crossover, swap_mutation, inversion_mutation

def run_automated_tests(df, dist_matrix):
    # Test 1: 50 Distinct Cities
    assert len(df) == 50, "Dataset must have 50 rows."
    assert df["city_id"].nunique() == 50, "Dataset must contain 50 distinct city IDs."
    assert set(df["city_id"]) == set(range(1, 51)), "City IDs must be 1 through 50."

    # Test 2: Valid tours Check
    valid_sample = list(range(1, 51))
    assert validate_tour(valid_sample) is True, "Valid tour failed validation."

    # Test 3: Missing and duplicate Detection
    missing_city_tour = list(range(1, 50))  # Only 49 cities
    duplicate_city_tour = list(range(1, 50)) + [1]  # City 1 duplicated
    assert validate_tour(missing_city_tour) is False, "Failed to detect missing city."
    assert validate_tour(duplicate_city_tour) is False, "Failed to detect duplicate city."

    # Test 4: Closing Edge Check
    # Path distance without return edge vs full tour distance
    path_only = sum(dist_matrix[i, i + 1] for i in range(49))
    closing_edge = dist_matrix[49, 0]
    full_dist = calculate_tour_distance(valid_sample, dist_matrix)
    assert np.isclose(full_dist, path_only + closing_edge), "Closing return edge not included properly."

    # Test 5: Distances are symmetric
    assert np.allclose(dist_matrix, dist_matrix.T), "Distance matrix is not symmetric."

    # Test 6: Matrix diagonal entries are zero
    assert np.allclose(np.diag(dist_matrix), 0.0), "Diagonal entries are not zero."

    print("ALL 6 AUTOMATED TESTS PASSED SUCCESSFULLY!")


def test_sa():

    # Test result validty and distance
    best_tour, best_dist, history, worsening_moves, evaluation_count, runtime = simulated_annealing(DIST_MATRIX, 50, 0.999, 3000, seed=1)
    assert validate_tour(best_tour)
    assert abs(calculate_tour_distance(best_tour,DIST_MATRIX)- best_dist) < 1e-9

    # Test evaluation counter equals real distance calculations
    original, calls = sa_module.calculate_tour_distance, {"n": 0}
    def counting(t, d):
        calls["n"] += 1
        return original(t, d)
    sa_module.calculate_tour_distance = counting
    try:
        r = simulated_annealing(DIST_MATRIX, 50, 0.999, 3000, seed=2)
    finally:
        sa_module.calculate_tour_distance = original
    assert calls["n"] == r[4] == 3000, (calls["n"], r[4])

    # Test budget usage and limit compliance
    for i in (1,2,7,50,1234,5000):
        assert simulated_annealing(DIST_MATRIX, 50, 0.999, i, seed=1)[4] == i

    # Test for reproducibility

    a = simulated_annealing(DIST_MATRIX,100,0.999,3000,seed=7)
    b = simulated_annealing(DIST_MATRIX,100,0.999,3000,seed=7)
    assert a[0] == b[0] and a[1] == b[1]

    # Check best-so-far value and Temperature cooling rule
    best_hist = [x["Best Distance"] for x in a[2]]
    temps = [x["Temperature"] for x in a[2]]
    assert all(x >= y for x, y in zip(best_hist, best_hist[1:]))
    assert all(t > 0 for t in temps) and all(x >= y for x, y in zip(temps, temps[1:]))

    # Test worsening move acceptance rule

    assert len(a[3]) > 0
    for m in a[3]:
        assert m["Distance Change"] > 0 and m["Random Choice"] < m["Acceptance Probability"]
        assert abs(m["Acceptance Probability"] - np.exp(-m["Distance Change"] / m["Temperature"])) < 1e-12
        assert abs(m["New Distance"] - m["Previous Distance"] - m["Distance Change"]) < 1e-9
        assert validate_tour(m["Tour Before"]) and validate_tour(m["Tour After"])

    #Test invalid parameter input
    for args in ((0, 0.9), (-5, 0.9), (50, 0), (50, 1.5)):
        try:
            simulated_annealing(DIST_MATRIX, args[0], args[1], 100, seed=1)
            raise AssertionError("bad parameters accepted")
        except ValueError:
            pass
    print("ALL SIMULATED ANNEALING TEST PASSED!")


def test_ga():
    rng = random.Random(123)
    # 1. Operators always give valid permutations of 1..50
    for _ in range(2000):
        p1 = list(range(1, 51)); rng.shuffle(p1)
        p2 = list(range(1, 51)); rng.shuffle(p2)
        c = order_crossover(p1, p2, rng)
        assert validate_tour(c)
        assert validate_tour(swap_mutation(c, rng)[0])
        assert validate_tour(inversion_mutation(c, rng)[0])
    # 2. Budget is never exceeded and is fully used (incl. budgets that are not a multiple of a generation)
    for me in (5000, 20000, 1234, 50, 7):
        res = run_ga(DIST_MATRIX, seed=1, max_evals=me)
        assert res["evals_used"] == me, (me, res["evals_used"])
        assert validate_tour(res["best_tour"])
        assert abs(calculate_tour_distance(res["best_tour"], DIST_MATRIX) - res["best_distance"]) < 1e-9
    # 3. Evaluation counter == number of real distance calculations (counting rule in the brief)
    original, calls = ga_module.calculate_tour_distance, {"n": 0}
    def counting(t, d):
        calls["n"] += 1
        return original(t, d)
    ga_module.calculate_tour_distance = counting
    try:
        res = run_ga(DIST_MATRIX, seed=2, max_evals=3000)
    finally:
        ga_module.calculate_tour_distance = original
    assert calls["n"] == res["evals_used"] == 3000, (calls["n"], res["evals_used"])
    # 4. Same seed -> identical result; best-so-far never gets worse
    a, b = run_ga(DIST_MATRIX, 7, 3000), run_ga(DIST_MATRIX, 7, 3000)
    assert a["best_tour"] == b["best_tour"] and a["best_distance"] == b["best_distance"]
    bests = [h[1] for h in a["history"]]
    assert all(x >= y for x, y in zip(bests, bests[1:]))
    # 5. Different seeds -> different runs
    assert run_ga(DIST_MATRIX, 8, 3000)["best_tour"] != a["best_tour"]
    print("All GENETIC ALGORITHM TEST PASSED!")


if __name__ == "__main__":
    run_automated_tests(cities_df, DIST_MATRIX)
    test_sa()
    test_ga()
