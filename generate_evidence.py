"""Generate missing evidence from saved results, without rerunning experiments."""
from pathlib import Path
import ast
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from data_utils import cities_df, DIST_MATRIX, validate_tour, calculate_tour_distance
from baselines import generate_random_tour, generate_nearest_neighbor_tour
from visualization import plot_city_map, plot_route

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
OUT = ROOT / 'Experimental Evidence' / '05_Visualizations'
OUT.mkdir(parents=True, exist_ok=True)

# Existing plotting functions call show(); save the figure instead.
def save_plot(filename, function, *args, **kwargs):
    original_show = plt.show
    plt.show = lambda *a, **k: None
    try:
        function(*args, **kwargs)
        plt.gcf().savefig(OUT / filename, dpi=200, bbox_inches='tight')
    finally:
        plt.show = original_show
        plt.close('all')
    print('Saved:', filename)

save_plot('city_map.png', plot_city_map, cities_df)
save_plot('random_baseline_route.png', plot_route, cities_df,
          generate_random_tour(seed=42), DIST_MATRIX, title='Random baseline (seed 42)')
save_plot('nearest_neighbor_route.png', plot_route, cities_df,
          generate_nearest_neighbor_tour(DIST_MATRIX), DIST_MATRIX, title='Nearest-neighbor baseline')

for algorithm in ('sa', 'ga'):
    runs = pd.read_csv(RESULTS / f'{algorithm}_final_30_runs.csv')
    best = runs.loc[runs['Best Distance'].idxmin()]
    tour = ast.literal_eval(best['Best Tour'])
    seed = int(best['Seed'])
    assert validate_tour(tour)
    assert abs(calculate_tour_distance(tour, DIST_MATRIX) - best['Best Distance']) < 1e-6
    save_plot(f'{algorithm}_best_found_route.png', plot_route, cities_df, tour,
              DIST_MATRIX, title=f'Best-found {algorithm.upper()} route (seed {seed})')
    print(f'  Seed {seed}: {best["Best Distance"]:.4f} km')

history = pd.read_csv(RESULTS / 'sa_final_convergence_history.csv')
h = history.loc[history['Seed'] == 0].sort_values('Evaluation')
assert not h.empty and h['Evaluation'].iloc[-1] == 20000
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
ax1.plot(h['Evaluation'], h['Current Distance'], label='Current distance', alpha=.7)
ax1.plot(h['Evaluation'], h['Best Distance'], label='Best-so-far distance')
ax1.set_ylabel('Tour distance (km)')
ax1.legend()
ax2.plot(h['Evaluation'], h['Temperature'], label='Temperature')
ax2.set_yscale('log')
ax2.set_ylabel('Temperature (log scale)')
ax2.set_xlabel('Objective evaluations')
ax2.legend()
for ax in (ax1, ax2):
    ax.grid(alpha=.3)
fig.suptitle('SA search behaviour (seed 0, 20,000 evaluations)')
fig.tight_layout()
fig.savefig(OUT / 'sa_behaviour.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print('Saved: sa_behaviour.png (from saved history checkpoints)')
print('Done. Original experimental CSVs were not modified.')
