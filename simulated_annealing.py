#Task C: Simulated Annealing 

import random
import time
import numpy as np
from data_utils import calculate_tour_distance
from baselines import generate_random_tour

#Constant
MIN_TEMPERATURE = 1e-12 #Min temperature to prevent temperature from reaching zero

# Generate Neighbour: Segment Reversal
def generate_neighbour(tour, rng):
    new_tour = tour.copy()
    while True:
        i, j  = sorted(rng.sample(range(1,len(tour)), 2)) #Two cities is reversed
        if not (i == 1 and j == len(tour)-1):
            break
    new_tour[i:j+1] = reversed(new_tour[i:j+1]) #Reverse selected segment
    return new_tour

# Acceptence Probability
def acceptance_probability(delta, temperature):
    if temperature <= 0:
        raise ValueError("Temperature must be more than 0.")
    if delta <= 0: #Minimization
        return 1.0 #Always accept a better or equal solution
    return float(np.exp(-delta / temperature))

# Cooling Schedule
def cooling_temperature(temperature, cooling_rate):
    if temperature <= 0:
        raise ValueError("Temperature must be more than 0.")
    return max(temperature * cooling_rate, MIN_TEMPERATURE)

# Stopping Condition
def stopping_condition(evaluation_count, max_evaluation): #Check if max_evaluation is reached
    return evaluation_count >= max_evaluation

#Eastimate initial temperatue(T0)
def estimate_T0(dist_matrix, seed=0, p0=0.8, samples=20000):
    rng = random.Random(seed)
    tour = generate_random_tour(seed=seed, num_cities=len(dist_matrix))
    base = calculate_tour_distance(tour, dist_matrix)
    ups = [calculate_tour_distance(generate_neighbour(tour, rng), dist_matrix) - base for _ in range(samples)] #
    ups = [d for d in ups if d > 0] #Filter worsening moves
    return -float(np.mean(ups))/ np.log(p0), float(np.mean(ups))

def simulated_annealing(
        dist_matrix,
        temperature,
        cooling_rate,
        max_evaluation,
        seed,
        record_every = 1,
        worsening_tour=True #Store tour before/after each accepted worsening move
):

    #Check parameters input

    if temperature <= 0:
        raise ValueError("Initial temperature must be more than 0.")
    if not 0 < cooling_rate <= 1:
        raise ValueError("Cooling rate must be more than 0 and at most 1.")
    if max_evaluation < 1:
        raise ValueError("Maximum evaluation must be at least 1.")

    start_time = time.perf_counter()

    # Create random number generator
    rng = random.Random(seed)

    #Genrate random initial tour
    current_tour = generate_random_tour(
        seed=seed,
        num_cities=len(dist_matrix)
    )

    #Initial tour evaluation (Iteration 1)
    current_dist = calculate_tour_distance(
        current_tour,
        dist_matrix
    )

    #Information Storage and Initialization
    history = []
    worsening_moves = []
    evaluation_count = 1
    best_tour = current_tour.copy()
    best_dist = current_dist

    #Record initial solution
    history.append({
        "Evaluation": evaluation_count,
        "Current Distance": current_dist,
        "Best Distance": best_dist,
        "Temperature": temperature,
        "Delta": 0.0,
        "Accepted": True,
        "Accepted Worsening": False,
        "Acceptance Probability": 1.0,
        "Random Choice": None
    })

    #Main Simulated Annealing Loop
    while not stopping_condition(evaluation_count, max_evaluation):

        new_tour = generate_neighbour(current_tour, rng) #Generate neighbour route
        new_dist = calculate_tour_distance(new_tour, dist_matrix) #Evaluate new route
        evaluation_count += 1

        #Calculate distance change
        delta = new_dist - current_dist

        #Calculate acceptence probability
        probability = acceptance_probability(delta, temperature)

        #Check if new route is better
        random_choice = None
        if delta <= 0:
            accepted = True
        else:
            random_choice = rng.random()
            accepted = random_choice < probability

        previous_dist = current_dist
        previous_tour = current_tour

        if accepted: #Update current route
            current_tour = new_tour.copy()
            current_dist = new_dist

            if current_dist < best_dist: #Update best found moves
                best_tour = current_tour.copy()
                best_dist = current_dist

        # Worsening Acceptance Record
        accepted_worsening = (accepted and delta > 0)
        if accepted_worsening:
            record = {
                "Evaluation": evaluation_count,
                "Previous Distance": previous_dist,
                "New Distance": current_dist,
                "Distance Change": delta,
                "Temperature": temperature,
                "Acceptance Probability": probability,
                "Random Choice": random_choice
            }
            if worsening_tour:
                record ["Tour Before"] = previous_tour.copy()
                record["Tour After"] = new_tour.copy()
            worsening_moves.append(record)


        #Record iteration history
        if evaluation_count % record_every == 0 or stopping_condition(evaluation_count, max_evaluation):
            history.append({
                "Evaluation": evaluation_count,
                "Current Distance": current_dist,
                "Best Distance": best_dist,
                "Temperature": temperature,
                "Delta": delta,
                "Accepted": accepted,
                "Accepted Worsening": accepted_worsening,
                "Acceptance Probability": probability,
                "Random Choice": random_choice
        })

        #Cooling Schedule
        temperature = cooling_temperature(temperature, cooling_rate)

    runtime = time.perf_counter() - start_time

    return best_tour, best_dist, history, worsening_moves, evaluation_count, runtime

def explain_worsening_move(worse_list, min_p=0.1, max_p=0.9):
    if len(worse_list) == 0:
        raise ValueError("No accepted worsening move in this run. Try another seed or a slower cooling rate.")

    # Latest accepted worsening move whose probability is clearly between 0 and 1
    cands = [m for m in worse_list if min_p <= m["Acceptance Probability"] <= max_p] #Find worsening move 
    m = cands[-1] if cands else worse_list[-1]

    # Recover reversed positions from the two tours
    before, after = m["Tour Before"], m["Tour After"]
    diff = [k for k in range(len(before)) if before[k] != after[k]] #Find before and after
    i, j = diff[0], diff[-1]

    print("\n===== ACCEPTED WORSENING MOVE =====")
    print(f"Evaluation              : {m['Evaluation']}")
    print(f"Current Distance        : {m['Previous Distance']:.2f} km")
    print(f"Candidate Distance      : {m['New Distance']:.2f} km")
    print(f"Distance Increase       : +{m['Distance Change']:.2f} km")
    print(f"Temperature             : {m['Temperature']:.4f}")
    print(f"Acceptance Probability  : {m['Acceptance Probability']:.4f}   (P = exp(-{m['Distance Change']:.2f} / {m['Temperature']:.4f}))")
    print(f"Random Draw             : {m['Random Choice']:.4f}")
    print(f"Decision                : {'ACCEPTED (random draw < probability)' if m['Random Choice'] < m['Acceptance Probability'] else 'CHECK'}")
    print(f"\nReversed Positions      : {i+1}-{j+1}")
    print(f"Cities Before           : {[int(c) for c in before[i:j+1]]}")
    print(f"Cities After            : {[int(c) for c in after[i:j+1]]}")
    return m

