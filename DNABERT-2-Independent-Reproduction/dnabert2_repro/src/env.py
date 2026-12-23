# Runtime environment and persistent output folders
"""Set up Colab dependencies, GPU and persistent output paths.
Keep Colab's torch/CUDA installation unchanged."""

import os                                           # File and environment utilities
import shutil                                       # Copy or remove files and directories
import subprocess                                   # Run package installation commands
import sys                                          # Python runtime and executable path
from pathlib import Path                            # Filesystem paths

import config                                       # Shared experiment settings

# Set before transformers is imported, so the libraries stay quiet and offline-friendly.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


# Package installation and environment detection
def install_packages(packages=None):
    """Install the pinned packages, leaving the Colab torch/CUDA stack intact."""
    # Reinstalling torch in Colab commonly breaks the CUDA build and silently
    # moves the experiment to CPU, which no longer matches the reported runtime.
    packages = list(packages or config.PIP_PACKAGES)
    print("Installing tested package versions (leaving torch/CUDA intact) ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])


def in_colab():
    """True when a Colab runtime is detected."""
    return "google.colab" in sys.modules or os.path.isdir("/content")


def atomic_text(path, content):
    """Write text to a temporary file and move it over the target."""
    # A truncated protocol.json would make a later session unable to verify that
    # saved results belong to the same experiment.
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


# Output folders of one experiment
class Workspace:
    """Single source of truth for every path an experiment writes to."""

    def __init__(self, root, gpu_name, vram_gib, torch_version, transformers_version):
        self.root = Path(root)
        self.gpu_name = gpu_name
        self.vram_gib = vram_gib
        self.torch_version = torch_version
        self.transformers_version = transformers_version
        self.datasets = self.root / "datasets"
        self.figures = self.root / "figures"
        self.runs = self.root / "runs"
        # Create every output folder once, so later writes cannot fail on a missing parent.
        for folder in (self.root, self.datasets, self.figures, self.runs):
            folder.mkdir(parents=True, exist_ok=True)

    @property
    def protocol_path(self):
        """Full description of the run, including the pinned revisions."""
        return self.root / "protocol.json"

    @property
    def results_csv(self):
        """One row per completed (task, seed)."""
        return self.root / "reproduction_results.csv"

    @property
    def summary_csv(self):
        """Our mean MCC per task against the published value."""
        return self.root / "paper_vs_reproduction_summary.csv"

    @property
    def sources_csv(self):
        """Provenance and SHA-256 of every data file actually used."""
        return self.root / "input_sources_and_sha256.csv"

    @property
    def truncation_csv(self):
        """How many sequences the official max_length truncated, per split."""
        return self.root / "original_length_truncation_audit.csv"

    @property
    def archive_path(self):
        """Local copy of the authors' GUE_v2.zip."""
        return self.root / "GUE_v2_official.zip"

    @property
    def results_zip(self):
        """Exported results, without weights or raw data."""
        return self.root / "DNABERT2_PAPER_REPRO_RESULTS.zip"

    def run_dir(self, task, seed):
        """Folder holding the log, result marker and predictions of one run."""
        return self.runs / f"{task}_seed{seed}"


# Google Drive and environment setup
def _mount_drive():
    """Return the Drive experiment folder, or None when Drive is unavailable."""
    try:
        from google.colab import drive
    except Exception as exc:
        print("Not running inside Google Colab; no Drive:", repr(exc)[:160])
        return None
    drive.mount("/content/drive")
    if not Path("/content/drive/MyDrive").is_dir():  # Treat an unauthorized mount as no Drive at all
        return None
    return Path(config.DRIVE_DIR)


def setup(require_gpu=True):
    """Prepare the runtime and return the Workspace of this experiment."""
    # The published protocol assumes GPU fine-tuning. Running on CPU would not
    # reproduce the paper within any realistic Colab session, so it is refused.
    config.validate()

    import torch                                    # Tensors, GPU and training operations
    import transformers

    if require_gpu and not torch.cuda.is_available():  # Stop before downloading several GB of data and weights
        raise RuntimeError(
            "No CUDA GPU! In Google Colab choose Runtime > Change runtime type > T4 GPU.")
    if torch.cuda.is_available():                   # Record the real accelerator, which is part of the protocol record
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    else:
        gpu_name, vram = "cpu", 0.0

    root = None
    if config.SAVE_TO_GOOGLE_DRIVE:                 # Prefer persistent storage so finished seeds survive a disconnect
        root = _mount_drive()
        if root is None:                            # Drive was requested but is not usable in this session
            if config.REQUIRE_GOOGLE_DRIVE:         # Refuse to spend hours of training on storage that will vanish
                raise RuntimeError(
                    "Google Drive not mounted. Stop and authorize Drive, or set "
                    "REQUIRE_GOOGLE_DRIVE = False in config.py (results are then lost "
                    "when the Colab session ends).")
            print("WARNING: Drive unavailable; using ephemeral Colab storage.")
    if root is None:                                # Fall back to the local output directory
        root = Path(config.OUTPUT_DIR)

    workspace = Workspace(root, gpu_name, round(vram, 2),
                          torch.__version__, transformers.__version__)

    # Prove the output folder is writable now, not after the first epoch.
    atomic_text(workspace.root / ".write_test", "OK")
    (workspace.root / ".write_test").unlink()

    print("GPU:", gpu_name, "| VRAM (GiB):", workspace.vram_gib,
          "| torch:", torch.__version__, "| transformers:", transformers.__version__)
    print("Persistent storage:", workspace.root)
    print("Free space (reported GiB):", round(shutil.disk_usage(workspace.root).free / 2 ** 30, 1))
    print("Allow several GB of free space for active checkpoints (model + optimizer).")
    # State the scope of the reproduction in the log itself, next to the numbers.
    print("NOTE: All sequences, official train/dev/test partitions, full fine-tuning.")
    print("NOT EXACT: T4+SDPA/port, effective batch via gradient accumulation, seed identities.")
    return workspace
