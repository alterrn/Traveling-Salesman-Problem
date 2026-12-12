#Task D: Genetic Algorithm Implementation

import random
import time
from data_utils import calculate_tour_distance, validate_tour

def tournament_select(pop, fit, k, rng):
    contenders = rng.sample(range(len(pop)), k)
    winner = min(contenders, key=lambda i: fit[i])
    return pop[winner][:]

def order_crossover(p1, p2, rng, return_cuts=False):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    kept = set(child[a:b + 1])
    fill = [c for c in (p2[b + 1:] + p2[:b + 1]) if c not in kept]
    slots = list(range(b + 1, n)) + list(range(0, a))
    for pos, city in zip(slots, fill):
        child[pos] = city
    return (child, a, b) if return_cuts else child

def swap_mutation(tour, rng):
    t = tour[:]
    i, j = sorted(rng.sample(range(len(t)), 2))
    t[i], t[j] = t[j], t[i]
    return t, (i, j)

def inversion_mutation(tour, rng):
    t = tour[:]
    i, j = sorted(rng.sample(range(len(t)), 2))
    t[i:j + 1] = reversed(t[i:j + 1])
    return t, (i, j)

MUTATIONS = {"swap": swap_mutation, "inversion": inversion_mutation}

def run_ga(dist_matrix, seed, max_evals=20000, pop_size=100, mutation_rate=0.2,
           crossover_rate=0.9, tournament_k=3, elite_size=2,
           mutation_type="inversion", capture_example=False):
    if not (0 <= elite_size < pop_size):
        raise ValueError("elite_size must be >= 0 and < pop_size")
    rng = random.Random(seed)            # own seeded RNG per run -> reproducible results
    mutate = MUTATIONS[mutation_type]
    n = len(dist_matrix)
    t_start = time.perf_counter()
    # --- Step 1: random initial population; every tour evaluated once = counts toward the budget
    pop, fit, evals = [], [], 0
    for _ in range(min(pop_size, max_evals)):
        t = list(range(1, n + 1)); rng.shuffle(t)
        pop.append(t); fit.append(calculate_tour_distance(t, dist_matrix)); evals += 1
    bi = min(range(len(pop)), key=fit.__getitem__)
    best_tour, best_d = pop[bi][:], fit[bi]
    history = [(evals, best_d, sum(fit) / len(fit))]
    example, gen = None, 0
    while evals < max_evals:
        gen += 1
        # --- Step 2: elitism - the best tours are copied unchanged (stored fitness reused, no new evaluation)
        order = sorted(range(len(pop)), key=fit.__getitem__)
        new_pop = [pop[i][:] for i in order[:elite_size]]
        new_fit = [fit[i] for i in order[:elite_size]]
        # last generation is shortened so we never exceed the evaluation budget
        n_offspring = min(pop_size - elite_size, max_evals - evals)
        for _ in range(n_offspring):
            # --- Step 3: parent selection (tournament), Step 4: crossover (OX), Step 5: mutation (inversion/swap)
            p1 = tournament_select(pop, fit, tournament_k, rng)
            p2 = tournament_select(pop, fit, tournament_k, rng)
            crossed = rng.random() < crossover_rate
            if crossed:
                child, a, b = order_crossover(p1, p2, rng, return_cuts=True)
            else:
                child, a, b = p1, None, None
            before_mut, mutated, idx = child, False, None
            if rng.random() < mutation_rate:
                child, idx = mutate(child, rng); mutated = True
            d = calculate_tour_distance(child, dist_matrix); evals += 1   # every new offspring = 1 evaluation
            if capture_example and example is None and crossed and mutated:
                # display-only extra distance calls (example run only, not part of any experiment)
                example = dict(generation=gen, parent1=p1[:], parent2=p2[:], cut=(a, b),
                               child=before_mut[:], mutated=child[:], mutation_type=mutation_type,
                               mutation_positions=idx,
                               d_parent1=calculate_tour_distance(p1, dist_matrix),
                               d_parent2=calculate_tour_distance(p2, dist_matrix),
                               d_child=calculate_tour_distance(before_mut, dist_matrix), d_mutated=d)
            new_pop.append(child); new_fit.append(d)
            if d < best_d:
                best_d, best_tour = d, child[:]
        # --- Step 6: if the last generation was shortened, top up with the best remaining old tours
        for i in order[elite_size:]:
            if len(new_pop) >= pop_size: break
            new_pop.append(pop[i]); new_fit.append(fit[i])
        pop, fit = new_pop, new_fit
        history.append((evals, best_d, sum(fit) / len(fit)))
    return {"best_tour": best_tour, "best_distance": best_d, "evals_used": evals,
            "runtime": time.perf_counter() - t_start, "history": history, "example": example,
            "params": dict(seed=seed, max_evals=max_evals, pop_size=pop_size, mutation_rate=mutation_rate,
                           crossover_rate=crossover_rate, tournament_k=tournament_k,
                           elite_size=elite_size, mutation_type=mutation_type)}

def describe_example(ex):
    a, b = ex["cut"]; i, j = ex["mutation_positions"]
    lines = [
        f"Example from seed 0, generation {ex['generation']}",
        f"Parent 1 ({ex['d_parent1']:.2f} km): {ex['parent1']}",
        f"Parent 2 ({ex['d_parent2']:.2f} km): {ex['parent2']}",
        f"Order crossover: copy positions {a+1}-{b+1} from Parent 1: {ex['parent1'][a:b+1]}",
        f"  then fill the remaining slots with the other cities in Parent 2's order (starting after the cut, wrapping around)",
        f"Child ({ex['d_child']:.2f} km): {ex['child']}",
        f"Mutation ({ex['mutation_type']}) on positions {i+1} and {j+1}",
        f"Mutated child ({ex['d_mutated']:.2f} km): {ex['mutated']}",
        f"Valid tour? {validate_tour(ex['mutated'])}",
    ]
    return "\n".join(lines)

