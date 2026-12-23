# Independent verification of the saved experiment
"""Check saved runs and rebuild the results table without training a model."""

import json                                         # Read/write JSON metadata

import pandas as pd                                 # Tables and CSV files

import config                                       # Shared experiment settings

# A run is only complete when all three artifacts exist.
REQUIRED_FILES = ["test_results.json", "trainer_log.csv", "test_predictions.npz"]


# Completion audit
def verify(workspace, strict=True):
    """Return the frame of completed runs; raise when the experiment is incomplete."""
    # The completion markers are the authoritative record, because each one is
    # written only after that run's metrics and predictions were stored.
    if not workspace.root.exists():                 # There is nothing to verify
        raise RuntimeError("Results folder not found: " + str(workspace.root))

    records, missing = [], []
    for task in config.TASKS:                       # Audit every planned trial of the experiment
        for seed in config.SEEDS:
            run = workspace.run_dir(task, seed)
            absent = [f for f in REQUIRED_FILES if not (run / f).exists()]
            if absent:                              # Record the gap instead of treating the run as done
                missing.append((task, seed, absent))
                continue
            result = json.loads((run / "test_results.json").read_text())
            records.append(result)
            print(f"COMPLETE: {task}, seed={seed}, MCC={100 * result['test_MCC']:.3f}")

    if missing:                                     # Fail in strict mode; otherwise report the partial state loudly
        message = "Incomplete runs: " + "; ".join(
            f"{t} seed={s} missing {a}" for t, s, a in missing)
        if strict:
            raise RuntimeError(message)
        print("WARNING:", message)

    expected = len(config.TASKS) * len(config.SEEDS)
    if strict and len(records) != expected:         # The experiment cannot be reported as complete
        raise RuntimeError(f"Expected {expected} completed runs, found {len(records)}")
    # Every reported run belongs to one data/model/protocol version.
    if len({r["run_fingerprint"] for r in records}) > 1:
        raise RuntimeError("Inconsistent experiment fingerprints")

    print(f"\nALL {len(records)} EXPERIMENTS VERIFIED!")
    df = pd.DataFrame(records)
    # Rebuild the results table from the markers, not from the possibly stale CSV.
    df.to_csv(workspace.results_csv, index=False)
    return df


# Presentation of verified results
def show_seed_table(df):
    """Display the per-run metrics and model-selection columns."""
    from IPython.display import display

    print("\nINDIVIDUAL SEED RESULTS:")
    display(df[["task", "seed", "test_MCC", "test_accuracy", "test_F1_macro",
                "best_checkpoint_step", "best_dev_loss"]].round(4))


def show_figures(workspace):
    """Display every saved figure and return the list of files."""
    from IPython.display import Image, display

    graphs = sorted(workspace.figures.glob("*.png"))
    expected = 2 + 2 * len(config.TASKS)
    print(f"\nFOUND {len(graphs)} FIGURES (expected {expected})")
    for graph in graphs:                            # Show each saved PNG in the notebook output
        print(graph.name)
        display(Image(filename=str(graph)))
    return graphs
