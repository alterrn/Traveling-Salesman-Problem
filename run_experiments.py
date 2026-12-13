#Experiment runner
#Run with:  py run_experiments.py in terminal

import os
import ast
import io
import contextlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from data_utils import cities_df, DIST_MATRIX, validate_tour, rotate_to_city_1, calculate_tour_distance
from baselines import generate_random_tour, generate_nearest_neighbor_tour
from simulated_annealing import (simulated_annealing, estimate_T0, explain_worsening_move)
from genetic_algorithm import run_ga, describe_example
from visualization import plot_city_map, plot_route, sa_results, plot_ga_behaviour
from tests import run_automated_tests, test_sa, test_ga

# Save file to 'results' folder
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), exist_ok=True)
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))

os.makedirs("figures", exist_ok=True)

#SA parameter configuration and setups
T0, mean_increase = estimate_T0(
    dist_matrix = DIST_MATRIX,
    seed=42,
    p0=0.8,
    samples=20000
)
TUNING_T0 = round(T0)
TUNING_MEVAL = 5000
TUNING_SEED = [42,80,100,120,121]
cooling_rates = [0.99,0.998]
param_config = [{"SEED":s, "INITIAL_TEMPERATURE": TUNING_T0} for s in TUNING_SEED]

all_tuning_results = {}
all_tuning_histories = {}

#GA settings (option 2 overwrites FINAL_GA after tuning; option 4 uses the saved tuned value if it exists)
FIXED_GA = dict(pop_size=50, crossover_rate=0.9, tournament_k=3, elite_size=2, mutation_type="inversion")
if os.path.exists("ga_parameters.csv"):
    FINAL_GA = dict(FIXED_GA, mutation_rate=float(pd.read_csv("ga_parameters.csv")["mutation_rate"].iloc[0]))
else:
    FINAL_GA = dict(FIXED_GA, mutation_rate=0.05)

#Baseline Tour 
random_tour = generate_random_tour(seed=42)
random_dist = calculate_tour_distance(random_tour, DIST_MATRIX)
nn_tour = generate_nearest_neighbor_tour(DIST_MATRIX, start_city=1)
nn_dist = calculate_tour_distance(nn_tour, DIST_MATRIX)


while True:
    print("\n======EXPERIMENTS MENU=====")
    print("0. Exit")
    print("1. Data Validation and Baselines")
    print("2. Run All Experiments")
    print("3. SA Example runs")
    print("4. GA Example runs")
    print("5. Show Visualization")

    try:
        choice = int(input("Select choice: "))
        print("\n")
    except ValueError:
        choice = None

    match choice:
        case 0: 
            print("Exit experiments")
            break
            
        case 1:
            #Task B: Data Handling, Validation and Baseline ==================================================
            print(f"\nLoaded {len(cities_df)} cities successfully.")
            print(cities_df.head())

            print(f"\nMatrix shape: {DIST_MATRIX.shape}")
            print(f"\nCheck d(1, 50): {DIST_MATRIX[0, 49]:.6f} km (Expected: {np.sqrt(205):.6f} km)")

            print(f"\nRandom Baseline (seed=42): {random_dist:.2f} km")
            print(f"Nearest-Neighbor Baseline (L_NN): {nn_dist:.2f} km\n")

            pd.DataFrame([
                {"Baseline": "Random (seed 42)", "Distance (km)": random_dist, "Tour": str([int(c) for c in random_tour])},
                {"Baseline": "Nearest-Neighbor (start City 1)", "Distance (km)": nn_dist, "Tour": str([int(c) for c in nn_tour])}
            ]).to_csv("baselines.csv", index=False)

            # Automated Unit Tests 
            run_automated_tests(cities_df, DIST_MATRIX)

            # City Map & Route Visualizations
            plot_city_map(cities_df)
            plot_route(cities_df, random_tour, DIST_MATRIX, "Random Baseline (Seed 42)")
            plot_route(cities_df, nn_tour, DIST_MATRIX, "Nearest-Neighbor Baseline")

        case 2: 
            #Task E: Controlled Experiment and Comparison ====================================================
            
            #--------------------------------------------
            # 1. RUN ALL TEST
            #--------------------------------------------
            print("Running test.....")
            run_automated_tests(cities_df, DIST_MATRIX)
            test_sa()
            test_ga()

            #--------------------------------------------
            # 2. SA ALGORITHM TUNING
            #--------------------------------------------
            

            # E1a. SA cooling-rate settings 
            for cooling_rate in cooling_rates:

                tuning_results = []
                tuning_histories = []

                #Loop through the parameter
                for i, params in enumerate(param_config, start=1):

                    best_tour, best_dist, history, worsening_moves,evaluation_count,runtime = simulated_annealing(
                        dist_matrix=DIST_MATRIX,
                        temperature=params["INITIAL_TEMPERATURE"],
                        cooling_rate=cooling_rate,
                        max_evaluation=TUNING_MEVAL,
                        seed=params["SEED"],
                        record_every=50,
                        worsening_tour = False
                    )

                    #Add SA tuning history
                    tuning_histories.append({
                        "Run": i,
                        "Seed": params["SEED"],
                        "Initial Temperature": params["INITIAL_TEMPERATURE"],
                        "History": history,
                        "Best Tour": rotate_to_city_1(best_tour),
                        "Best Distance": best_dist
                    })

                    #Add SA tuning result 
                    tuning_results.append({
                        "Run": i,
                        "Seed": params["SEED"],
                        "Initial Temperature": params["INITIAL_TEMPERATURE"],
                        "Cooling Rate": cooling_rate,
                        "Best Distance": best_dist,
                        "Evaluations": evaluation_count,
                        "Runtime (s)": runtime,
                        "Accepted Worsening Moves": len(worsening_moves)
                    })

                all_tuning_results[cooling_rate] = pd.DataFrame(tuning_results)
                all_tuning_histories[cooling_rate] = tuning_histories

            for cr, df_cr in all_tuning_results.items():
                print(f"\nCooling Rate {cr:.4f}:")
                print(df_cr)
            
            #Create tuning summary
            sa_tuning_summary = pd.concat(all_tuning_results.values()).groupby("Cooling Rate")["Best Distance"].agg(
                mean="mean", median="median", std="std", min="min", max="max").round(3)

            # Temperature plot
            plt.figure(figsize=(8, 5))
            for cooling_rate, runs in all_tuning_histories.items():
                history_df = pd.DataFrame(runs[0]["History"])   
                plt.plot(history_df["Evaluation"], history_df["Temperature"],
                         linewidth=2, label=f"Cooling rate {cooling_rate}")

            plt.axhline(1, color="gray", linestyle="--", alpha=0.6)
            plt.yscale("log")
            plt.title("SA Cooling Schedule: Temperature vs Evaluations")
            plt.xlabel("Objective Evaluations")
            plt.ylabel("Temperature (log scale)")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("figures/sa_tuning_temperature.png", dpi=200, bbox_inches="tight")
            plt.close()

            #Tuning Convergence Plot of best-performing seed for each cooling rate
            fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
            for ax, (cooling_rate, runs) in zip(axes, all_tuning_histories.items()):
                best_run = min(runs, key=lambda r: r["Best Distance"])   # seed with the lowest final distance
                history_df = pd.DataFrame(best_run["History"])

                ax.plot(history_df["Evaluation"], history_df["Current Distance"],alpha=0.5, label="Current distance")
                ax.plot(history_df["Evaluation"], history_df["Best Distance"], linewidth=2, label="Best-so-far distance")
                ax.set_title(f"Cooling rate {cooling_rate} (seed {best_run['Seed']}, {best_run['Best Distance']:.2f} km)")
                ax.set_xlabel("Objective Evaluations")
                ax.grid(True, alpha=0.3)
                ax.legend()
            axes[0].set_ylabel("Route Distance (km)")
            plt.tight_layout()
            plt.savefig("figures/sa_tuning_best_seed_convergence.png", dpi=200, bbox_inches="tight")
            plt.close()

            pd.concat(all_tuning_results.values()).to_csv("sa_tuning_results.csv", index=False)

            # Select the cooling rate with the lowest mean best distance
            best_rate = sa_tuning_summary["mean"].idxmin()
            other_rate = [r for r in sa_tuning_summary.index if r != best_rate][0]

            print("\nTuning Result:")
            print(sa_tuning_summary)
            print(f"\nBest cooling rate (lowest mean): {best_rate:.4f}")
            print(f"Mean: {sa_tuning_summary.loc[best_rate, 'mean']:.3f} km vs {sa_tuning_summary.loc[other_rate, 'mean']:.4f} km for rate {other_rate}")
            print(f"Std : {sa_tuning_summary.loc[best_rate, 'std']:.3f} km vs {sa_tuning_summary.loc[other_rate, 'std']:.4f} km for rate {other_rate}")

            # Final SA configuration
            FINAL_SA_T0 = TUNING_T0
            FINAL_SA_COOLING_RATE = best_rate
            FINAL_SA_EVALS = 20000

            #Record the best configuration
            BEST_CONFIG = {
                "Initial_Temperature": FINAL_SA_T0,
                "Cooling": FINAL_SA_COOLING_RATE,
                "MAX_EVALUATION": FINAL_SA_EVALS
            }

            print("\nSelected configuration (for Final Test):\n")
            for key, value in BEST_CONFIG.items():
                print(f"{key}: {value}")

            pd.DataFrame([BEST_CONFIG]).to_csv("sa_final_configuration.csv", index=False) #Save best configuration 

            #----------------------------------------------------------------------------
            #3. SA EXAMPLE
            #----------------------------------------------------------------------------

            # SA Example Run ============================================================
            ex_tour, ex_dist, ex_hist, ex_worse, ex_evals, ex_rt = simulated_annealing(
                dist_matrix=DIST_MATRIX,
                temperature=FINAL_SA_T0,
                cooling_rate=FINAL_SA_COOLING_RATE,
                max_evaluation=FINAL_SA_EVALS,
                seed=0,
                record_every=100,
                worsening_tour=True
            )

            sa_results(ex_tour, ex_dist, ex_hist, ex_worse, ex_evals, ex_rt, 0)
            pd.DataFrame(ex_hist).to_csv("sa_example_history.csv", index=False)

            # Accepted worsening-move example =============================================
            print("\n===== EXAMPLE WORSENING MOVE (SEED 0) =====")
            print(f"Best Distance: {ex_dist:.2f} km")
            print(f"Evaluations: {ex_evals}")
            print(f"Runtime: {ex_rt:.3f} seconds")
            print(f"Accepted Worsening Moves: {len(ex_worse)}")
            if ex_worse:
                print(f"Last accepted worsening move at evaluation: {ex_worse[-1]['Evaluation']} (temperature {ex_worse[-1]['Temperature']:.3f})\n")

                example_move = explain_worsening_move(ex_worse)

                # Save worsening move example
                pd.DataFrame([{k: v for k, v in example_move.items() if k not in ("Tour Before", "Tour After")}]).to_csv("sa_worsening_example.csv", index=False)
            else:
                print("No accepted worsening move in this run.")

            #--------------------------------------------
            # 4. GA ALGORITHM TUNING
            #--------------------------------------------
           
            # E1b. GA mutation-rate tuning

            MUTATION_RATES = [0.05, 0.30]          # low vs high mutation
            TUNING_SEEDS = [100, 101, 102, 103, 104]

            rows = []
            for mr in MUTATION_RATES:
                for s in TUNING_SEEDS:
                    r = run_ga(DIST_MATRIX, seed=s, max_evals=5000, mutation_rate=mr, **FIXED_GA)
                    rows.append({"mutation_rate": mr, "seed": s, "best_distance": r["best_distance"],
                                "runtime_s": r["runtime"], "evals_used": r["evals_used"]})
            tuning = pd.DataFrame(rows)
            tuning.to_csv("ga_tuning_results.csv", index=False)
            tuning_summary = tuning.groupby("mutation_rate")["best_distance"].agg(["mean", "median", "std", "min", "max"]).round(2)
            print("\n")
            print(tuning_summary)

            # Final GA configuration -----
            FINAL_MUTATION_RATE = float(tuning_summary["mean"].idxmin())
            FINAL_GA = dict(FIXED_GA, mutation_rate=FINAL_MUTATION_RATE)
            print("\nFinal GA configuration:", FINAL_GA)
            pd.DataFrame([dict(FINAL_GA, final_runs=30, final_seeds="0-29", max_evals=20000)]).to_csv("ga_parameters.csv", index=False)

            #--------------------------------------------
            # 5. GA EXAMPLE
            #--------------------------------------------

            # GA example run (seed 0, 20,000 evals) -----
            example_res = run_ga(DIST_MATRIX, seed=0, max_evals=20000, capture_example=True, **FINAL_GA)
            print(f"\nExample run seed 0: best-found {example_res['best_distance']:.2f} km | evals used {example_res['evals_used']} | runtime {example_res['runtime']:.2f}s")

            plot_ga_behaviour(example_res, save="figures/ga_example_behaviour.png")
            pd.DataFrame(example_res["history"], columns=["evals", "best_so_far", "mean_population"]).to_csv("ga_example_history.csv", index=False)
            plot_route(cities_df, example_res["best_tour"], DIST_MATRIX, "GA example route (seed 0)")

            #Worked crossover + mutation example 
            text = describe_example(example_res["example"])
            print("\n")
            print(text)
            with open("ga_operator_example.txt", "w", encoding="utf-8") as f:
                f.write(text)

            #--------------------------------------------
            # 6. FINAL EXPERIMENTS
            #-------------------------------------------- 
            
            #Task E2: Final Experiments (30 runs, seeds 0-29, 20,000 evaluations)
            # SA final experiment ================================================
            sa_final_results = []
            sa_all_histories = []

            print("\n")
            for seed in range(30):

                print(f"Running SA experiment {seed + 1}/30 (Seed {seed})...")

                best_tour, best_dist, history, worsening_moves, eval_count, runtime = simulated_annealing(
                    dist_matrix=DIST_MATRIX,
                    temperature=FINAL_SA_T0,
                    cooling_rate=FINAL_SA_COOLING_RATE,
                    max_evaluation=20000,
                    seed=seed,
                    record_every=100,
                    worsening_tour=False
                )

                # Check that the returned result is valid
                assert validate_tour(best_tour), f"Invalid SA tour at seed {seed}"
                assert eval_count == 20000, f"Incorrect evaluation count at seed {seed}"

                # Store results for this run
                sa_final_results.append({
                    "Seed": seed,
                    "Best Distance": best_dist,
                    "Runtime (seconds)": runtime,
                    "Evaluations": eval_count,
                    "Improvement (%)": ((nn_dist - best_dist) / nn_dist) * 100,
                    "Best Tour": str([int(c) for c in rotate_to_city_1(best_tour)])
                })

                # Store convergence history
                for record in history:
                    sa_all_histories.append({
                        "Seed": seed,
                        "Evaluation": record["Evaluation"],
                        "Current Distance": record["Current Distance"],
                        "Best Distance": record["Best Distance"],
                        "Temperature": record["Temperature"]
                    })

            # Convert results into DataFrames
            sa_results_df = pd.DataFrame(sa_final_results)
            sa_history_df = pd.DataFrame(sa_all_histories)

            # Save experiment evidence
            sa_results_df.to_csv("sa_final_30_runs.csv", index=False)
            sa_history_df.to_csv("sa_final_convergence_history.csv", index=False)

            # Best-found SA route out of the 30 runs
            sa_best = sa_results_df.loc[sa_results_df["Best Distance"].idxmin()]
            plot_route(cities_df, ast.literal_eval(sa_best["Best Tour"]), DIST_MATRIX,
                       f"SA best-found route (seed {int(sa_best['Seed'])})")

            print("\n========== SA FINAL EXPERIMENTS COMPLETED ==========")
            print(f"Total runs: {len(sa_results_df)}")
            print(f"Total evaluations: {sa_results_df['Evaluations'].sum():,}")
            print(f"All tours valid: {all(sa_results_df['Best Tour'].notna())}")

            print(sa_results_df.head())

            # SA summary statistics ------------------------
            sa_summary = pd.DataFrame({
                "Metric": [
                    "Best-found distance",
                    "Mean final distance",
                    "Median final distance",
                    "Standard deviation",
                    "Mean runtime (seconds)",
                    "Evaluations per run",
                    "Total evaluations",
                    "Mean improvement (%)"
                ],
                "Value": [
                    sa_results_df["Best Distance"].min(),
                    sa_results_df["Best Distance"].mean(),
                    sa_results_df["Best Distance"].median(),
                    sa_results_df["Best Distance"].std(),
                    sa_results_df["Runtime (seconds)"].mean(),
                    sa_results_df["Evaluations"].mean(),
                    sa_results_df["Evaluations"].sum(),
                    sa_results_df["Improvement (%)"].mean()
                ]
            })

            print("\nSA SUMMARY STATISTICS")
            print(sa_summary.round(4))

            # Save summary
            sa_summary.to_csv("sa_summary_statistics.csv", index=False)

            print("SA summary saved successfully!")

            # GA final experiment ================================================
            ga_final_results = []
            ga_all_histories = []

            print("\n")
            for seed in range(30):

                print(f"Running GA experiment {seed + 1}/30 (Seed {seed})...")

                result = run_ga(
                    dist_matrix=DIST_MATRIX,
                    seed=seed,
                    max_evals=20000,
                    **FINAL_GA
                )

                # To validate the best route
                assert validate_tour(result["best_tour"]), f"Invalid GA tour at seed {seed}"
                assert result["evals_used"] <= 20000, f"Incorrect evaluation count at seed {seed}"

                # Store the final result for this run
                ga_final_results.append({
                    "Seed": seed,
                    "Best Distance": result["best_distance"],
                    "Runtime (seconds)": result["runtime"],
                    "Evaluations": result["evals_used"],
                    "Improvement (%)": (
                        (nn_dist - result["best_distance"]) / nn_dist
                    ) * 100,
                    "Best Tour": str([
                        int(c) for c in rotate_to_city_1(result["best_tour"])
                    ])
                })

                # Store convergence history
                for evaluation, best_distance, mean_distance in result["history"]:
                    ga_all_histories.append({
                        "Seed": seed,
                        "Evaluation": evaluation,
                        "Best Distance": best_distance,
                        "Mean Population Distance": mean_distance
                    })

            # Convert results into DataFrames
            ga_results_df = pd.DataFrame(ga_final_results)
            ga_history_df = pd.DataFrame(ga_all_histories)

            # Save experiment evidence
            ga_results_df.to_csv("ga_final_30_runs.csv", index=False)
            ga_history_df.to_csv("ga_final_convergence_history.csv", index=False)

            # Best-found GA route out of the 30 runs
            ga_best = ga_results_df.loc[ga_results_df["Best Distance"].idxmin()]
            plot_route(cities_df, ast.literal_eval(ga_best["Best Tour"]), DIST_MATRIX,
                       f"GA best-found route (seed {int(ga_best['Seed'])})")

            # Best tour of every run (both algorithms) in one file
            pd.concat([
                sa_results_df.assign(Algorithm="SA")[["Algorithm", "Seed", "Best Distance", "Best Tour"]],
                ga_results_df.assign(Algorithm="GA")[["Algorithm", "Seed", "Best Distance", "Best Tour"]]
            ]).to_csv("best_tours.csv", index=False)

            print("\n========== GA FINAL EXPERIMENTS COMPLETED ==========")
            print(f"Total runs: {len(ga_results_df)}")
            print(f"Total evaluations: {ga_results_df['Evaluations'].sum():,}")
            print(f"All tours valid: {all(ga_results_df['Best Tour'].notna())}")

            print(ga_results_df.head())

            # ----- GA summary statistics -----
            ga_summary = pd.DataFrame({
                "Metric": [
                    "Best-found distance",
                    "Mean final distance",
                    "Median final distance",
                    "Standard deviation",
                    "Mean runtime (seconds)",
                    "Evaluations per run",
                    "Total evaluations",
                    "Mean improvement (%)"
                ],
                "Value": [
                    ga_results_df["Best Distance"].min(),
                    ga_results_df["Best Distance"].mean(),
                    ga_results_df["Best Distance"].median(),
                    ga_results_df["Best Distance"].std(),
                    ga_results_df["Runtime (seconds)"].mean(),
                    ga_results_df["Evaluations"].mean(),
                    ga_results_df["Evaluations"].sum(),
                    ga_results_df["Improvement (%)"].mean()
                ]
            })

            print("\nGA SUMMARY STATISTICS")
            print(ga_summary.round(4))

            # Save summary
            ga_summary.to_csv("ga_summary_statistics.csv", index=False)

            print("GA summary saved successfully!")

            #----------------------------------------------
            # 7. ALGORITHM COMPARISON
            #----------------------------------------------

            
            # SA vs GA summary comparison 
            comparison_df = pd.DataFrame({
                "Metric": sa_summary["Metric"],
                "SA": sa_summary["Value"],
                "GA": ga_summary["Value"]
            })

            print("\n ======== SA vs GA SUMMARY COMPARISON ========")
            print(comparison_df.round(4))

            comparison_df.to_csv(
                "sa_vs_ga_summary_comparison.csv",
                index=False
            )

            # ----- Convergence plot -----
            # Common evaluation checkpoints
            checkpoints = np.arange(100, 20001, 100)

            def calculate_average_convergence(history_df):
                run_curves = []

                for seed, run_data in history_df.groupby("Seed"):

                    run_data = run_data.sort_values("Evaluation")
                    run_data = run_data.drop_duplicates(
                        subset="Evaluation",
                        keep="last"
                    )

                    evaluations = run_data["Evaluation"].to_numpy()
                    best_distances = run_data["Best Distance"].to_numpy()

                    # Best-so-far is a step curve: at each checkpoint use the last value recorded at or before it
                    idx = np.searchsorted(evaluations, checkpoints, side="right") - 1
                    idx = np.clip(idx, 0, len(evaluations) - 1)
                    run_curves.append(best_distances[idx])

                return np.mean(run_curves, axis=0)


            # Calculate average convergence for both algorithms
            sa_average = calculate_average_convergence(sa_history_df)
            ga_average = calculate_average_convergence(ga_history_df)

            # Plot comparison
            plt.figure(figsize=(10, 6))

            plt.plot(
                checkpoints,
                sa_average,
                label="Simulated Annealing (SA)"
            )

            plt.plot(
                checkpoints,
                ga_average,
                label="Genetic Algorithm (GA)"
            )

            plt.xlabel("Objective Evaluations")
            plt.ylabel("Average Best-Found Distance")
            plt.title("SA vs GA: Comparative Convergence")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()

            plt.savefig("figures/sa_vs_ga_convergence.png", dpi=300)
            plt.close()

            # ----- Box plot -----
            plt.figure(figsize=(8, 6))

            plt.boxplot(
                [
                    sa_results_df["Best Distance"],
                    ga_results_df["Best Distance"]
                ],
                tick_labels=["SA", "GA"]
            )

            plt.ylabel("Final Best-Found Distance")
            plt.title("SA vs GA: Distribution of Final Best-Found Distances")
            plt.grid(axis="y")
            plt.tight_layout()

            plt.savefig("figures/sa_vs_ga_boxplot.png", dpi=300)
            plt.close()

        case 3:
            # Task C: Simulated Annealing ==============================================
            # Estimate initial temperature for demo run
            T0_DEMO, mean_increase = estimate_T0(
                dist_matrix = DIST_MATRIX,
                seed=42,
                p0=0.8,
                samples=1000
            )

            print(f"Estimated Initial Temperature: {T0_DEMO:.2f}")
            print(f"Average Distance Increase: {mean_increase:.2f}")

            #Test SA validity
            test_sa()

            # SA demo (reduced budget)
            SEED = 0
            best_tour, best_dist, history, worsening_moves, evaluation_count, runtime = simulated_annealing(
                dist_matrix=DIST_MATRIX,
                temperature=T0_DEMO,
                cooling_rate=0.95,
                max_evaluation = 2000, #Objective Evalualtion
                seed=SEED
            ) 

            sa_results(best_tour, best_dist, history, worsening_moves, evaluation_count, runtime, SEED,
                    route_title="SA demo route (reduced budget 2000 evals)",
                    save="figures/sa_demo_behaviour.png",
                    show=True)

            # Demo: explain one accepted worsening move
            if worsening_moves:
                explain_worsening_move(worsening_moves)
            else:
                print("No accepted worsening move in this demo run. Try another seed.")

           


        case 4:

            # Task D: Genetic Algorithm =================
            # Live-demo cell (reduced budget) -----
            DEMO_EVALS = 2000     # REDUCED budget for live demo only (the saved experiments use 20,000)

            #Test GA validity
            test_ga()

            demo = run_ga(DIST_MATRIX, seed=0, max_evals=DEMO_EVALS, capture_example=True, **FINAL_GA)
            print("========= GA REDUCED DEMO ============")
            print(f"[DEMO, reduced budget = {DEMO_EVALS} evals] best-found {demo['best_distance']:.2f} km | valid: {validate_tour(demo['best_tour'])} | evals used {demo['evals_used']}")
            plot_ga_behaviour(demo, save="figures/ga_demo_behaviour.png", show=True)
            plot_route(cities_df, demo["best_tour"], DIST_MATRIX, f"GA demo route (reduced budget {DEMO_EVALS} evals)", show=True)

            # Demo: Worked crossover + mutation example with real city IDs
            if demo["example"] is not None:
                print(describe_example(demo["example"]))

        case 5:
            #Show the saved 30-run comparison
            if not os.path.exists("sa_vs_ga_summary_comparison.csv"):
                print("No saved results yet. Run option 2 first.")
            else:
                print(pd.read_csv("sa_vs_ga_summary_comparison.csv").round(4))
                for name in ["SA_best_found_route_seed_7_.png","GA_best_found_route_seed_16_.png","sa_vs_ga_convergence.png", "sa_vs_ga_boxplot.png"]:
                    plt.figure(figsize=(9, 6))
                    plt.imshow(mpimg.imread("figures/" + name))
                    plt.axis("off")
                    plt.tight_layout()
                    plt.show()
        case _:
            print("Invalid choice.")