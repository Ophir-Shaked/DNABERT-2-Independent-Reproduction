# Complete experiment orchestration
"""Run the full DNABERT-2 reproduction or verify previously saved results.

Completed seeds are reused when a Colab session resumes."""

import config                                       # Shared experiment settings
from src import data as data_module
from src import env, plots, provenance, report, verify
from src.dataset import build_datasets
from src.model import load_tokenizer, preflight
from src.train import run_all


# Experiment preparation
def prepare(require_gpu=True, install=False):
    """Return (workspace, protocol, data, source_df) without training anything."""
    if install:                                     # Install the tested package versions inside the Colab runtime
        env.install_packages()
    workspace = env.setup(require_gpu=require_gpu)  # Check runtime and locate output folder

    previous = provenance.read_previous(workspace)  # Read metadata from an earlier session
    protocol = provenance.build_protocol(workspace, previous)  # Pin model and data revisions
    data, source_df = data_module.load_all(workspace, protocol.get("mirror_revision"))
    print("Dataset provenance:")
    try:
        from IPython.display import display
        display(source_df[["task", "split", "source", "examples"]])
    except Exception:
        # Outside a notebook the provenance table still has to be printed.
        print(source_df[["task", "split", "source", "examples"]].to_string(index=False))

    provenance.finalize_fingerprint(workspace, protocol, source_df, previous)
    return workspace, protocol, data, source_df


# Full experiment
def run_pipeline(require_gpu=True, install=False, run_preflight=True):
    """Run the complete experiment and return (workspace, results)."""
    workspace, protocol, data, source_df = prepare(require_gpu=require_gpu, install=install)

    tokenizer = load_tokenizer(protocol)            # Load the original BPE tokenizer
    if run_preflight:                               # Prove on the GPU that the port can train before hours are committed
        preflight(protocol, tokenizer)
    datasets = build_datasets(tokenizer, data, workspace)  # Tokenize each train/dev/test split

    # Refresh the figures after every finished seed
    def on_result(results):
        try:
            plots.render(workspace, results, show=False)
        except Exception as exc:
            # A plotting failure must never discard a completed measurement.
            print("Plot generation failed (results still saved):", repr(exc))

    results = run_all(workspace, protocol, datasets, source_df, on_result=on_result)
    plots.render(workspace, results, show=True)     # Generate the final figures
    report.finish(workspace)                        # Export the results ZIP
    return workspace, results


# Verification only
def verify_only(require_gpu=False, strict=True, figures=True):
    """Verify the completed experiment and return (workspace, results frame)."""
    config.validate()
    workspace = env.setup(require_gpu=require_gpu)  # Check runtime and locate output folder
    df = verify.verify(workspace, strict=strict)
    plots.render(workspace, df.to_dict("records"), show=False)
    verify.show_seed_table(df)
    if figures:                                     # Display the saved PNG files inside the notebook
        verify.show_figures(workspace)
    report.finish(workspace)                        # Export the results ZIP
    return workspace, df


if __name__ == "__main__":                          # Run the full experiment with the configured settings
    run_pipeline()
