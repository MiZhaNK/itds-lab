"""
run_pipeline.py
Runs the whole project in order and prints progress:
  1-2 load + clean  ->  3 features  ->  4 EDA  ->  5 hypothesis test
  ->  6 train models  ->  7 clustering

Run from the project folder:
    python src/run_pipeline.py
"""

import time

import utils
from clean_data import run_cleaning
from clustering import run_clustering
from eda import run_eda
from hypothesis_test import run_hypothesis_test
from train_model import run_training


def run_step(number, name, function):
    """Run one step, print how long it took and return its result."""
    print(f"\n>>> [{number}/5] {name} ...")
    start = time.time()
    result = function()
    print(f">>> [{number}/5] {name} finished in {time.time() - start:.1f} s")
    return result


def main():
    total_start = time.time()
    utils.make_folders()
    run_step(1, "Load and clean data", run_cleaning)
    run_step(2, "Exploratory data analysis", run_eda)
    run_step(3, "Hypothesis test", run_hypothesis_test)
    metrics = run_step(4, "Features + model training", run_training)
    clusters = run_step(5, "Area clustering", run_clustering)

    utils.print_header("PIPELINE COMPLETE")
    print(f"  Best model      : {metrics['best_model']}  (R2 = {metrics['best_metrics']['R2']:.3f})")
    print(f"  Clean listings  : {metrics['n_listings']:,} in {metrics['n_cities']} cities")
    print(f"  Area categories : {clusters[1]['n_areas']} areas clustered into Cheap / Mid-range / Premium")
    print(f"  Total time      : {time.time() - total_start:.0f} s")
    print("\n  Next step:  streamlit run app/app.py")


if __name__ == "__main__":
    main()
