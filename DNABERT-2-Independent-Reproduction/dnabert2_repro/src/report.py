# Provenance README and results archive
"""Export experiment logs, figures and metadata without weights or raw data."""

import zipfile                                      # Read/write ZIP archives
from datetime import datetime, timezone

import config                                       # Shared experiment settings

# Model weights, optimizer states and partial writes never enter the archive.
EXCLUDED_SUFFIXES = (".zip", ".safetensors", ".bin", ".pt", ".pth", ".tmp")
# Checkpoints, quarantined folders and the downloaded benchmark stay out as well.
EXCLUDED_PARTS = ("checkpoints", "quarantine", "datasets")


# Scope statement
def readme_text():
    """Return the README text that ships inside the results folder."""
    return f"""DNABERT-2 ICLR2024: paper-focused reproduction
Created: {datetime.now(timezone.utc).isoformat()}

WHAT WAS REPRODUCED:
- DNABERT-2 weights (via Taykhoom's updated port of original checkpoint).
- Full model fine-tuning on ORIGINAL GUE tasks: {', '.join(config.TASKS)}.
- Original unmodified train/dev/test sizes, original labels and real sequences.
- Original task-specific maximum token lengths & truncation, epoch budgets.
- Original 3e-5 learning rate, AdamW, linear warmup, weight decay, FP16.
- Original validation-loss checkpoint criterion and MCC on held-out TEST.

WHAT IS NOT BIT-FOR-BIT IDENTICAL:
- Authors' repository specifies DataParallel across 4 GPUs (8 samples per GPU).
  This uses one T4, modern HF port + SDPA + gradient accumulation to reach 32.
- The classification head may not match original legacy-code implementation
  exactly (the modern port verifies backbone parity, not training equivalence).
- The paper states 3 seeds but official public shell script lists seed 42 only;
  identities for the other 2 seeds are not verified;
  this project chooses {config.SEEDS}.
- If 'input_sources_and_sha256.csv' says HF_MIRROR, the official ZIP was
  unavailable and a public copy of GUE was used; exact byte identity unverified.
- Published paper scores are independent reference results, NOT our measurements.
- Due to software/hardware/rng differences, exact numeric reproduction is not guaranteed.

FILES:
- protocol.json, input_sources_and_sha256.csv, original_length_truncation_audit.csv
- reproduction_results.csv (one row per seed), paper_vs_reproduction_summary.csv
- figures/*.png
- runs/*/trainer_log.csv, runs/*/test_results.json, runs/*/test_predictions.npz

SOURCES:
- https://github.com/MAGICS-LAB/DNABERT_2/finetune/scripts/run_dnabert2.sh
- https://github.com/MAGICS-LAB/DNABERT_2/finetune/train.py
- https://huggingface.co/zhihan1996/DNABERT-2-117M
- https://huggingface.co/Taykhoom/DNABERT2
- https://huggingface.co/datasets/leannmlindsey/GUE
"""


def write_readme(workspace):
    """Write README_REPRODUCTION.txt and return its path."""
    path = workspace.root / "README_REPRODUCTION.txt"
    path.write_text(readme_text())
    return path


# Results archive
def build_zip(workspace):
    """Create the results ZIP and verify it, returning its path."""
    zip_path = workspace.results_zip
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in workspace.root.rglob("*"):         # Include evidence, exclude weights and raw data
            if not p.is_file() or p == zip_path:    # Nothing to add
                continue
            rel = p.relative_to(workspace.root)
            if p.suffix in EXCLUDED_SUFFIXES:       # Keep weights, optimizer states and temp files out
                continue
            # Keep checkpoints, quarantine and benchmark data out.
            if any(part in rel.parts for part in EXCLUDED_PARTS):
                continue
            z.write(p, arcname=str(rel))
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:                 # The archive is damaged and must not be presented as results
            raise RuntimeError("Results ZIP failed its own CRC check")
        print(f"ZIP VERIFIED: {len(z.namelist())} files")
    print("Results ZIP:", zip_path,
          "| Size (MB):", round(zip_path.stat().st_size / 1024 ** 2, 2))
    return zip_path


def maybe_download(zip_path):
    """Download the ZIP through Colab, only when AUTO_DOWNLOAD_RESULTS is on."""
    if not config.AUTO_DOWNLOAD_RESULTS:            # Leave the archive in persistent storage
        print("AUTO_DOWNLOAD_RESULTS is off; the ZIP stays on Drive:", zip_path)
        return
    try:
        from google.colab import files
        files.download(str(zip_path))
    except Exception as exc:
        print("Automatic download not available; retrieve manually from:", zip_path,
              "| error:", str(exc)[:180])


def finish(workspace):
    """Produce the final artifacts of the experiment and return the ZIP path."""
    write_readme(workspace)
    zip_path = build_zip(workspace)
    print("\nDONE.")
    # Same original benchmark, but a different T4-era runtime; see the README.
    print("IMPORTANT: same original benchmark, but different T4-era runtime; see README.")
    maybe_download(zip_path)
    return zip_path
