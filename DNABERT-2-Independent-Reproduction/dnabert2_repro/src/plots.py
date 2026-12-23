# Summary table and research figures
"""Aggregate and visualize saved results.
Published MCC scores are external references; per-seed scores come from completed runs."""

import numpy as np                                  # Numerical arrays and operations
import pandas as pd                                 # Tables and CSV files
from sklearn.metrics import confusion_matrix        # Confusion matrix for test predictions

import config                                       # Shared experiment settings
from src.env import atomic_text                     # Write text files atomically


# Result aggregation
def summarize(results):
    """Return (per-seed frame, per-task means) with MCC expressed on the x100 scale."""
    result_df = pd.DataFrame(results)
    if result_df.empty:                             # There is nothing to aggregate
        return result_df, result_df
    result_df["MCC_100"] = result_df.test_MCC * 100  # Convert MCC to the scale used in the seminar
    result_df["Paper_MCC_100"] = result_df.paper_MCC * 100  # Published reference on the same scale
    result_df["Difference_pp"] = (result_df.test_MCC - result_df.paper_MCC) * 100

    means = (result_df.groupby("task")
             .agg(our_MCC_mean=("MCC_100", "mean"), our_MCC_std=("MCC_100", "std"),
                  n_seeds=("seed", "nunique"), paper_MCC=("Paper_MCC_100", "first"))
             .reset_index())
    means["delta_percentage_points"] = means.our_MCC_mean - means.paper_MCC
    return result_df, means


# Figure generation
def render(workspace, results, show=False):
    """Return the per-task summary and save every figure under figures/."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from IPython.display import display

    result_df, means = summarize(results)
    if result_df.empty:                             # Skip plotting instead of writing empty figures
        return None

    # Persist a table for independent analysis and validation.
    atomic_text(workspace.summary_csv, means.to_csv(index=False))
    print("\nPAPER TABLE 6 VS COLAB REPRODUCTION — MCC multiplied by 100:")
    display(means.round(3))

    sns.set_theme(style="whitegrid")

    # Save the current figure at publication resolution and close it
    def export_plot(stem):
        plt.tight_layout()
        plt.savefig(workspace.figures / (stem + ".png"), dpi=180, bbox_inches="tight")
        if show:                                    # Also display the figure inline, in the final rendering pass
            plt.show()
        plt.close()

    # Figure 1: the headline outcome, published scores versus the seed mean.
    x = np.arange(len(means))
    w = .36
    plt.figure(figsize=(10, 5))
    plt.bar(x - w / 2, means.paper_MCC, w, label="DNABERT-2 paper (Table 6)")
    plt.bar(x + w / 2, means.our_MCC_mean, w,
            label="Colab reproduction (mean of completed seeds)")
    plt.errorbar(x + w / 2, means.our_MCC_mean, yerr=means.our_MCC_std.fillna(0),
                 fmt="none", color="black", capsize=4)
    plt.xticks(x, means.task, rotation=12)
    plt.ylabel("Test MCC x 100")
    plt.title("Original GUE test sets: published vs reproduced DNABERT-2")
    plt.legend()
    export_plot("01_PAPER_VS_REPRODUCTION_MCC")

    # Figure 2: individual seeds are raw trial results, not bootstrap/artificial data.
    plt.figure(figsize=(10, 5))
    for j, task in enumerate(means.task):           # Plot every completed seed of the task against its published value
        sub = result_df[result_df.task == task]
        plt.scatter(np.full(len(sub), j), sub.MCC_100, s=65,
                    label="Each seed" if j == 0 else None)
        plt.plot([j - .22, j + .22], [config.SPEC[task]["paper_mcc"] * 100] * 2,
                 color="black", linestyle="--", linewidth=2,
                 label="Published MCC" if j == 0 else None)
    plt.xticks(range(len(means)), means.task, rotation=12)
    plt.ylabel("Test MCC x 100")
    plt.title("Variation across full fine-tuning runs")
    plt.legend()
    export_plot("02_PER_SEED_VS_PAPER")

    # Figure 3: train/DEV loss saved by the Trainer; no extra experiments.
    for task in means.task:                         # One loss figure per task, overlaying its seeds
        fig, ax = plt.subplots(figsize=(9, 4))
        for seed in config.SEEDS:                   # Prefer the final log, and fall back to the live log of an interrupted run
            path = workspace.run_dir(task, seed) / "trainer_log.csv"
            if not path.exists():                   # Use the live mirror written during training
                path = workspace.run_dir(task, seed) / "trainer_log_live.csv"
            if not path.exists():                   # This seed has not produced any log yet
                continue
            h = pd.read_csv(path)
            train = h.dropna(subset=["loss", "step"]) if "loss" in h else pd.DataFrame()
            valid = h.dropna(subset=["eval_loss", "step"]) if "eval_loss" in h else pd.DataFrame()
            if len(train):
                ax.plot(train.step, train.loss, alpha=.5, label=f"Train seed {seed}")
            if len(valid):
                ax.plot(valid.step, valid.eval_loss, marker="o", linewidth=1.5,
                        label=f"DEV seed {seed}")
        ax.set(xlabel="Optimizer step", ylabel="Cross-entropy loss",
               title=f"{task}: training and validation loss (original protocol)")
        ax.legend(ncol=2, fontsize=8)
        export_plot(f"03_LOSS_{task}")

    # Figure 4: errors at the selected checkpoint, on the untouched TEST split.
    for task in means.task:                         # One confusion-matrix panel per task, one column per seed
        fig, axes = plt.subplots(1, len(config.SEEDS),
                                 figsize=(4.2 * len(config.SEEDS), 3.8), squeeze=False)
        for ax, seed in zip(axes[0], config.SEEDS):  # Draw the saved TEST predictions without re-evaluating the model
            path = workspace.run_dir(task, seed) / "test_predictions.npz"
            if not path.exists():                   # Leave an empty panel for the unfinished seed
                ax.axis("off")
                continue
            with np.load(path) as z:
                cm = confusion_matrix(z["true"], z["predicted"], labels=[0, 1])
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
            ax.set(xlabel="Predicted", ylabel="True", title=f"seed {seed}")
        plt.suptitle(f"GUE {task} - final TEST confusion matrices")
        export_plot(f"04_CONFUSION_{task}")

    return means
