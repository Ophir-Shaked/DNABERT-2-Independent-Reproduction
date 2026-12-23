# Checkpoint integrity and live progress
"""Save training progress and validate checkpoints before resuming.
Incomplete or damaged checkpoints are moved aside for inspection."""

import json                                         # Read/write JSON metadata
import os                                           # File and environment utilities
import zipfile                                      # Read/write ZIP archives
from pathlib import Path                            # Filesystem paths

import pandas as pd                                 # Tables and CSV files
from transformers import TrainerCallback

from src.env import atomic_text                     # Write text files atomically


# Live progress mirroring
class PersistentProgress(TrainerCallback):
    """Keeps a readable record of an in-flight run on persistent storage."""

    def __init__(self, run_dir, fingerprint):
        self.run_dir = Path(run_dir)
        self.fingerprint = fingerprint

    def on_log(self, args, state, control, **kwargs):
        path = self.run_dir / "trainer_log_live.csv"
        tmp = path.with_suffix(".csv.tmp")
        pd.DataFrame(state.log_history).to_csv(tmp, index=False)
        os.replace(tmp, path)
        atomic_text(self.run_dir / "progress.json", json.dumps({
            "step": state.global_step, "max_steps": state.max_steps,
            "epoch": state.epoch, "run_fingerprint": self.fingerprint}, indent=2))

    def on_save(self, args, state, control, **kwargs):
        p = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if p.is_dir():                              # Store the size of every file written into it
            sizes = {f.name: f.stat().st_size for f in p.iterdir() if f.is_file()}
            # The manifest is written last, so its presence means the write finished.
            atomic_text(p / "_SAVE_COMPLETE.json", json.dumps({
                "run_fingerprint": self.fingerprint, "sizes": sizes}, indent=2))
            print("Persistent checkpoint saved:", p, flush=True)


# Checkpoint validation
def checkpoint_complete(p, fingerprint):
    """Validate the Trainer files, the manifest and the serialized tensors."""
    # New checkpoints carry a size manifest; older ones are accepted only after
    # their required files and archive integrity have been checked directly.
    try:
        required = ["trainer_state.json", "optimizer.pt", "scheduler.pt",
                    "rng_state.pth", "scaler.pt"]
        if not p.is_dir() or not all((p / f).is_file() and (p / f).stat().st_size > 0  # The write did not finish
                                     for f in required):
            return False
        weights = p / "model.safetensors"
        if not weights.is_file():                   # Fall back to the legacy weight file name
            weights = p / "pytorch_model.bin"
        if not weights.is_file() or weights.stat().st_size == 0:  # There is nothing to restore
            return False
        state = json.loads((p / "trainer_state.json").read_text())
        # The folder name must match the global step recorded inside it.
        if int(state["global_step"]) != int(p.name.split("-")[-1]):
            return False

        marker = p / "_SAVE_COMPLETE.json"
        if marker.exists():                         # Verify the fingerprint and every recorded file size
            m = json.loads(marker.read_text())
            if m["run_fingerprint"] != fingerprint:  # The checkpoint belongs to another experiment
                return False
            # The file was truncated after the manifest was planned.
            if not all((p / n).is_file() and (p / n).stat().st_size == sz
                       for n, sz in m["sizes"].items()):
                return False

        if weights.suffix == ".safetensors":        # Open the container and require at least one tensor key
            from safetensors import safe_open
            with safe_open(str(weights), framework="pt", device="cpu") as f:
                if not list(f.keys()):
                    return False
        else:
            with zipfile.ZipFile(weights) as z:
                if z.testzip() is not None:
                    return False

        if not marker.exists():                     # Fall back to CRC-checking the torch archives themselves
            # Validate each serialized archive before trusting it.
            for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt"):
                with zipfile.ZipFile(p / name) as z:
                    if z.testzip() is not None:
                        return False
        return True
    except Exception as exc:
        print("Invalid checkpoint:", p, str(exc)[:200])
        return False


# Resume selection
def select_resume_checkpoint(run_dir, fingerprint):
    """Return (resume_path_or_None, whether any checkpoint folder existed)."""
    import time                                     # Measure elapsed training time

    checkpoints_dir = run_dir / "checkpoints"
    existing = list(checkpoints_dir.glob("checkpoint-*"))
    complete = [p for p in existing if checkpoint_complete(p, fingerprint)]

    # An interrupted write can leave a partial newest checkpoint. Exclude
    # it from Trainer rotation and keep it for manual inspection.
    for p in existing:                              # Move every unusable folder out of the Trainer's way
        if p not in complete:                       # Quarantine instead of deleting, so the failure stays inspectable
            quarantine = run_dir / "quarantine"
            quarantine.mkdir(exist_ok=True)
            target = quarantine / (p.name + "-" + str(time.time_ns()))
            p.rename(target)
            print("Moved incomplete checkpoint to:", target)

    eligible = []
    for p in complete:                              # Accept only those whose recorded best checkpoint still exists
        state = json.loads((p / "trainer_state.json").read_text())
        best = state.get("best_model_checkpoint")
        if not best or Path(best) in complete:      # This checkpoint can restore model selection
            eligible.append(p)
    if complete and not eligible:                   # The selected best model was lost; require inspection
        raise RuntimeError("Saved best checkpoint is missing or damaged. Inspect " + str(run_dir))

    resume = max(eligible, key=lambda p: int(p.name.split("-")[-1])) if eligible else None
    return str(resume) if resume else None, bool(existing)
