# Central research configuration
"""Experiment settings and task-specific hyperparameters.

Keep the fine-tuning protocol fixed when comparing results with DNABERT-2.
Published MCC scores are reference values, not results of this project."""

# User configuration
# Three GUE tasks for full fine-tuning
TASKS = ["prom_core_tata", "prom_300_tata", "emp_H3"]
SEEDS = [42, 43, 44]  # Paper reports three runs; the authors' seed identities are unpublished.

DATA_SOURCE = "OFFICIAL_FIRST"        # 'OFFICIAL_FIRST' or 'HF_MIRROR'.
SAVE_TO_GOOGLE_DRIVE = True           # Preserves completed seeds/checkpoints across Colab sessions.
REQUIRE_GOOGLE_DRIVE = True           # True = refuse to train on ephemeral Colab storage.
KEEP_LARGE_MODEL_CHECKPOINTS = False  # Cleanup only after a successful seed; metrics/predictions persist.
AUTO_DOWNLOAD_RESULTS = False         # Final ZIP stays on Drive; download it manually.

# Gradient accumulation on one T4: 2 * 16 = 32
# If OOM set MICRO_BATCH=1 and ACCUMULATION=32; the effective batch remains 32.
MICRO_BATCH = 2                                     # Sequences processed at once on the T4
ACCUMULATION = 16                                   # Micro-batches per optimizer update
EVAL_BATCH = 16                                     # Batch size during evaluation

MODEL_ID = "Taykhoom/DNABERT2"              # Verified port of the original DNABERT-2 weights.
MODEL_CODE_REPO = "Taykhoom/MosaicBERT-updated"  # Remote implementation used by that port.
MIRROR_REPO = "leannmlindsey/GUE"           # Public copy of the original GUE benchmark.
OFFICIAL_GUE_GOOGLE_DRIVE_ID = "1uOrwlf07qGQuruXqGXWMpPn8avBoW7T-"

DRIVE_DIR = "/content/drive/MyDrive/DNABERT2_PAPER_REPRO"  # Used when Drive is mounted.
OUTPUT_DIR = "/content/DNABERT2_PAPER_REPRO"               # Fallback / local runs.

# Versions tested for the modern DNABERT-2 Hugging Face port.
# torch and CUDA shipped by Colab are deliberately left untouched.
PIP_PACKAGES = [
    "transformers==4.57.6", "accelerate==1.8.1", "huggingface_hub==0.34.4",
    "einops>=0.7,<1", "gdown>=5.2,<6", "pandas>=2", "scikit-learn>=1.3",
    "matplotlib>=3.7", "seaborn>=0.13", "tqdm>=4.66",
]

# Published fine-tuning protocol (keep fixed for comparison)
# The official repository stores GUE/prom/<task> and GUE/EMP/H3; the Hugging Face
# mirror flattens those names. Each entry also carries the paper's split sizes,
# the official token budget, the epoch budget and the published MCC.
SPEC = {
    "prom_core_tata": dict(folder="GUE/prom/prom_core_tata", mirror="GUE/prom_core_tata",
                           counts=(4904, 613, 613), length=20, epochs=10,
                           save_steps=200, eval_steps=200, warmup=50,
                           paper_mcc=0.7417, description="Human core promoter TATA"),
    "prom_300_tata":  dict(folder="GUE/prom/prom_300_tata", mirror="GUE/prom_300_tata",
                           counts=(4904, 613, 613), length=70, epochs=10,
                           save_steps=200, eval_steps=200, warmup=50,
                           paper_mcc=0.7159, description="Human promoter TATA"),
    "emp_H3":         dict(folder="GUE/EMP/H3", mirror="GUE/emp_H3",
                           counts=(11971, 1497, 1497), length=128, epochs=3,
                           save_steps=200, eval_steps=200, warmup=50,
                           paper_mcc=0.7827, description="Yeast H3 epigenetic mark"),
}

# Optimization recipe of the official fine-tuning script.
LEARNING_RATE = 3e-5                                # Maximum learning rate
WEIGHT_DECAY = 0.01                                 # AdamW weight decay
OPTIMIZER = "adamw_torch"                           # Optimizer used for fine-tuning
SCHEDULER = "linear"                                # Linear learning-rate schedule
EFFECTIVE_BATCH = 32     # Global batch size from the paper
FP16 = True                                         # Mixed-precision training
LOGGING_STEPS = 50                                  # Update steps between training log entries
SAVE_TOTAL_LIMIT = 3     # Retain best and recent checkpoints; requires extra Drive space.
VOCAB_SIZE = 4096        # Paper BPE vocabulary; a different size means the wrong tokenizer.

SPLITS = ("train", "dev", "test")                   # Original train, validation and test files

# Limitations included in the exported experiment report
LIMITATIONS = [
    "Original repository README specifies 4 GPUs x batch 8 = global 32; this run uses one T4 with gradient accumulation to reach global 32",
    "Modern HF port of original weights, SDPA instead of original Triton attention; classification-head implementation cannot be guaranteed identical",
    "Three seeds are used, but exact published seed identities are not given",
    "HF mirror fallback does not prove byte-for-byte identity with official archive",
    "Training history and final MCC are generated on user Colab, not by this file creator",
]


# Configuration validation
def validate():
    """Fail fast on a configuration that cannot reproduce the published protocol."""
    # Keep the effective batch size at 32 when adjusting memory usage.
    assert MICRO_BATCH >= 1 and ACCUMULATION >= 1, "batch sizes must be positive"
    assert MICRO_BATCH * ACCUMULATION == EFFECTIVE_BATCH, (
        "Paper global batch size is 32; MICRO_BATCH * ACCUMULATION must be 32")
    assert DATA_SOURCE in ("OFFICIAL_FIRST", "HF_MIRROR"), "unknown DATA_SOURCE"
    assert TASKS and len(set(TASKS)) == len(TASKS), "TASKS must be unique and non-empty"
    assert SEEDS and len(set(SEEDS)) == len(SEEDS), "SEEDS must be unique and non-empty"
    unknown = set(TASKS) - set(SPEC)
    # A task without an official specification has no published MCC to compare against.
    if unknown:
        raise ValueError("Unknown task: " + str(unknown))
    return True
