#Visualization 

import re
import matplotlib.pyplot as plt
import pandas as pd
from data_utils import cities_df, DIST_MATRIX, rotate_to_city_1, calculate_tour_distance, validate_tour

def plot_city_map(df):
    plt.figure(figsize=(7, 5))
    others, depot = df[df["city_id"] != 1], df[df["city_id"] == 1]
    plt.scatter(others["x_km"], others["y_km"], c="steelblue", s=45, label="Cities (2–50)")
    plt.scatter(depot["x_km"], depot["y_km"], c="crimson", s=140, marker="*", label="City 1 (Depot)")
    for _, r in df.iterrows():
        plt.annotate(str(int(r["city_id"])), (r["x_km"] + 0.8, r["y_km"] + 0.8), fontsize=7.5)
    plt.title("50-City Symmetric TSP Map")
    plt.xlabel("X (km)"); plt.ylabel("Y (km)"); plt.grid(True, linestyle="--", alpha=0.5); plt.legend()
    plt.tight_layout(); 
    plt.savefig("figures/city_map.png", dpi=200, bbox_inches="tight")
    plt.close()

def plot_route(df, tour, dist_matrix, title="TSP Route", show = False):
    tour = rotate_to_city_1(tour)
    coords = df.set_index("city_id")[["x_km", "y_km"]].loc[tour].to_numpy()
    plt.figure(figsize=(7, 5))
    plt.plot(coords[:, 0], coords[:, 1], "-o", color="royalblue", markersize=4.5, linewidth=1.2, label="Tour Path")
    plt.plot([coords[-1, 0], coords[0, 0]], [coords[-1, 1], coords[0, 1]], "--", color="darkorange", linewidth=1.6, label="Closing Edge")
    plt.scatter(coords[0, 0], coords[0, 1], c="crimson", s=140, marker="*", zorder=4, label="City 1")
    for cid, (x, y) in zip(tour, coords):
        plt.annotate(str(cid), (x + 0.7, y + 0.7), fontsize=7.5)
    plt.title(f"{title} (Distance: {calculate_tour_distance(tour, dist_matrix):.2f} km)")
    plt.xlabel("X (km)"); plt.ylabel("Y (km)"); plt.grid(True, linestyle="--", alpha=0.5); plt.legend()
    plt.tight_layout(); 
    plt.savefig("figures/" + re.sub(r"[^A-Za-z0-9]+", "_", title) + ".png", dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def sa_results(best_tour, best_dist, history, worsening_moves, evaluation_count, runtime, seed,
               route_title="Simulated Annealing", save="figures/sa_behaviour.png", show=False):
    sa_history_df = pd.DataFrame(history)
    worsening_moves_df = pd.DataFrame(worsening_moves)

    print("\n--------------------------Simulated Annealing Results--------------------------\n")
    print(f"Seed: {seed}")
    print(f"Best Tour Distance: {best_dist:.2f} km")
    print(f"Number of Evaluations: {evaluation_count}")
    print(f"Runtime: {runtime:.3f} s")
    print(f"Accepted Worsening Moves: {len(worsening_moves)}")
    print(f"Valid Tour: {validate_tour(best_tour)}\nDistance: {calculate_tour_distance(best_tour, DIST_MATRIX):.2f} km ")
    print(f"\nBest Found Tour: {[int(c) for c in rotate_to_city_1(best_tour)]}\n")
    print("\n--------------------------Simulated Annealing History--------------------------\n")
    print(sa_history_df.head(10))
    print("\n--------------------------Simulated Annealing Worsening Moves--------------------------\n")
    print(worsening_moves_df.drop(columns=["Tour Before", "Tour After"], errors="ignore").head(10))

    print("\n--------------------------Simulated Annealing Route--------------------------\n")
    plot_route(
        cities_df,
        best_tour,
        DIST_MATRIX,
        title=route_title,
        show=show
    )

    print("\n--------------------------Simulated Annealing Visualization--------------------------\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.plot(
        sa_history_df["Evaluation"],
        sa_history_df["Current Distance"],
        label="Current Distance",
        alpha=0.6
    )

    ax1.plot(
        sa_history_df["Evaluation"],
        sa_history_df["Best Distance"],
        label="Best-so-far Distance",
        linewidth=2
    )

    ax1.set_xlabel("Objective Evaluations")
    ax1.set_ylabel("Route Distance (km)")
    ax1.set_title("Simulated Annealing Convergence")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(
        sa_history_df["Evaluation"],
        sa_history_df["Temperature"],
        label="Temperature"
    )

    ax2.set_xlabel("Objective Evaluations")
    ax2.set_ylabel("Temperature")
    ax2.set_title("Simulated Annealing Cooling Schedule")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


def plot_ga_behaviour(res, save="figures/ga_behaviour.png", show=False):
    
    ev, best, mean = zip(*res["history"])
    plt.figure(figsize=(7, 4))
    plt.plot(ev, best, label="Best-so-far", linewidth=2)
    plt.plot(ev, mean, label="Mean population distance", linewidth=1.5)
    plt.xlabel("Objective evaluations"); plt.ylabel("Tour distance (km)")
    plt.title(f"GA behaviour (seed {res['params']['seed']}, mutation rate {res['params']['mutation_rate']})")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(save, dpi=150)
    if show:
        plt.show()
    plt.close()