# DNABERT-2 — Partial Reproduction of GUE Results

Developed by [Ophir Shaked](https://github.com/Ophir-Shaked)

## 1) Overview

This project implements a **partial reproduction of the DNABERT-2 fine-tuning experiments** on three datasets from the **Genome Understanding Evaluation (GUE)** benchmark.

The project accompanies Chapter 6 of my computer science seminar on genome language models and Transformer architectures.

The objective is to compare the predictive performance of DNABERT-2 with the results reported in the original paper, using limited computational resources.

The implementation is modular and designed to run in **Google Colab on a single NVIDIA Tesla T4 GPU**, with experiment artifacts saved to Google Drive.

This is a partial reproduction of the downstream fine-tuning experiments, not a reproduction of pretraining or an exact re-execution of the authors' original setup.

---

## 2) Key Features

- Three original GUE datasets
- Full fine-tuning of pretrained DNABERT-2 weights
- Three random seeds per dataset (nine runs in total)
- Original train / validation / test splits
- Gradient accumulation with an effective batch size of 32
- FP16 training using a modern Hugging Face implementation
- Checkpoint selection using minimum validation loss
- Final test evaluation using MCC
- Per-seed results, sample standard deviations and confusion matrices
- Checkpoint recovery across Colab sessions
- Saved model revisions, dataset hashes, logs and predictions
- Automatic CSV, JSON, PNG and ZIP export

---

## 3) Run in Google Colab (Recommended)

### 3.1 Upload and Extract

Open a new Google Colab notebook and select **Runtime → Change runtime type → T4 GPU**.

Upload the ZIP archive to Colab:

```python
from google.colab import files

files.upload()
```

Extract the archive and enter the project directory:

```python
!unzip -q dnabert2_repro_final.zip
%cd /content/dnabert2_repro
```

If you use a different ZIP filename, update the filename in the extraction command.

Mount Google Drive to keep results and checkpoints between Colab sessions:

```python
from google.colab import drive

drive.mount("/content/drive")
```

You can also extract the source folder directly to Google Drive and change to that folder instead.

### 3.2 Install Dependencies

```python
!python -m pip install -q -r requirements.txt
```

The package versions are specified for the modern DNABERT-2 port.

The existing Colab PyTorch and CUDA installation is preserved.

### 3.3 Run the Full Experiment

```python
from main import run_pipeline

workspace, results = run_pipeline()
```

The pipeline downloads and validates the data, loads the pretrained model, performs a GPU preflight check, runs the nine fine-tuning experiments, and exports the results.

After a Colab disconnect, run the same command again. Completed runs are skipped and unfinished runs resume from a valid checkpoint if one is available.

### 3.4 Verify a Finished Experiment

```python
from main import verify_only

workspace, df = verify_only()
```

This command reads stored results, checks that all planned runs are complete and share the same experiment fingerprint, and rebuilds the summary tables, figures and ZIP archive without training.

For a partially completed experiment:

```python
workspace, df = verify_only(strict=False)
```

---

## 4) Repository Structure

```text
dnabert2_repro/
├── config.py                       # Experiment settings and hyperparameters
├── main.py                         # Main execution and verification
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── .gitignore
└── src/
    ├── __init__.py                 # Package marker
    ├── env.py                      # Environment setup and Drive storage
    ├── data.py                     # Data download, validation and hashing
    ├── dataset.py                  # Tokenization and truncation audit
    ├── model.py                    # Pretrained model and GPU preflight
    ├── train.py                    # Full fine-tuning and test evaluation
    ├── metrics.py                  # MCC, macro F1 and accuracy
    ├── checkpoints.py              # Training progress and checkpoint recovery
    ├── provenance.py               # Revisions and experiment fingerprint
    ├── plots.py                    # Summary tables and figures
    ├── report.py                   # Results documentation and ZIP export
    └── verify.py                   # Verification of saved runs
```

---

## 5) Data — GUE

The project uses three binary classification datasets from the original GUE benchmark.

| Dataset | Task ID | Sequence length (nt) | Train | Validation | Test |
|---|---|---:|---:|---:|---:|
| Core Promoter - TATA | `prom_core_tata` | 70 | 4,904 | 613 | 613 |
| Promoter - TATA | `prom_300_tata` | 300 | 4,904 | 613 | 613 |
| H3 | `emp_H3` | 500 | 11,971 | 1,497 | 1,497 |

### 5.1 Dataset Sources

The default configuration attempts to load the official GUE archive first.

If the official archive is unavailable, the pipeline uses a pinned revision of the public Hugging Face mirror:

```text
leannmlindsey/GUE
```

All three splits for a given task come from the same source. The loader checks split sizes and binary labels, and records the SHA-256 hash of every input file.

The original sequences, labels and split assignments are preserved. A mirror fallback is recorded separately and its byte-for-byte equivalence to the official archive is not guaranteed.

### 5.2 Tokenization

DNABERT-2 uses Byte Pair Encoding (BPE) with a vocabulary of 4,096 tokens.

Each sequence is converted to token IDs and an attention mask using the original task-specific token limits:

| Dataset | Maximum input length (tokens) |
|---|---:|
| Core Promoter - TATA | 20 |
| Promoter - TATA | 70 |
| H3 | 128 |

The maximum token length is not the same as the nucleotide length of the original sequence.

Sequences exceeding the token limit are truncated. The number of truncated sequences in each split is recorded in:

```text
original_length_truncation_audit.csv
```

---

## 6) Model — DNABERT-2

The project uses the pretrained weights from:

```text
Taykhoom/DNABERT2
```

The associated remote model implementation is:

```text
Taykhoom/MosaicBERT-updated
```

Both repository revisions are recorded in the experiment protocol.

The pretrained backbone and a binary classification head are trained using **Full Fine-tuning**. No LoRA, probing, additional pretraining or additional model comparisons are performed by this pipeline.

The modern port uses SDPA instead of the original legacy attention kernel.

---

## 7) Training Configuration

| Parameter | Value |
|---|---|
| Learning rate | 3e-5 |
| Optimizer | AdamW |
| Learning-rate scheduler | Linear |
| Warmup steps | 50 |
| Weight decay | 0.01 |
| Micro-batch size | 2 |
| Gradient accumulation steps | 16 |
| Effective batch size | 32 |
| Evaluation batch size | 16 |
| Epochs (promoter datasets) | 10 |
| Epochs (H3) | 3 |
| Evaluation and checkpoint interval | 200 optimizer steps |
| Logging interval | 50 optimizer steps |
| Precision | FP16 |
| Random seeds | 42, 43, 44 |
| Transformers | 4.57.6 |

### 7.1 Gradient Accumulation

The original fine-tuning setup uses a global batch size of 32.

To train on a single T4, gradients are accumulated across smaller batches:

```text
Effective Batch Size = Micro-batch Size * Accumulation Steps
                     = 2 * 16
                     = 32
```

Gradient accumulation preserves the effective batch size for a complete accumulation group, but does not guarantee identical numerical results to multi-GPU training.

### 7.2 Configuration

The main settings are in `config.py`.

- `TASKS`, `SEEDS`: datasets and seeds to run
- `MICRO_BATCH`, `ACCUMULATION`: adjust together to maintain an effective batch of 32
- `DATA_SOURCE`: official archive first or Hugging Face mirror
- `SAVE_TO_GOOGLE_DRIVE`, `REQUIRE_GOOGLE_DRIVE`: persistent storage options
- `KEEP_LARGE_MODEL_CHECKPOINTS`: retain model checkpoints after completed runs
- `AUTO_DOWNLOAD_RESULTS`: download the final archive through Colab

If GPU memory is insufficient:

```python
MICRO_BATCH = 1
ACCUMULATION = 32
```

Keep the published task-specific settings in `SPEC` unchanged when reproducing the experiments.

---

## 8) Evaluation Protocol

The project uses the original GUE splits:

```text
Train       -> Full fine-tuning
Validation  -> Checkpoint selection (minimum Validation Loss)
Test        -> Final evaluation (MCC)
```

The test split is not used to choose a model checkpoint or training hyperparameters.

### 8.1 Matthews Correlation Coefficient (MCC)

MCC is the main metric used to compare the reproduced results with the paper:

$$
MCC = \frac{TP\cdot TN-FP\cdot FN}
{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}
$$

where TP, TN, FP and FN are the entries of the binary classification confusion matrix.

Macro-F1 and accuracy are also saved as supporting metrics.

### 8.2 Comparison with the Paper

| Dataset | Published DNABERT-2 MCC × 100 |
|---|---:|
| Core Promoter - TATA | 74.17 |
| Promoter - TATA | 71.59 |
| H3 | 78.27 |

Source: DNABERT-2 paper, Table 6.

The results of each seed are saved separately. The summary computes the mean MCC, sample standard deviation and difference from the published reference.

The values above are **published reference results**, not newly measured results. The project does not include the original seminar run logs; actual reproduction scores are generated when the pipeline is executed.

---

## 9) Output Artifacts

By default, the output folder is:

```text
MyDrive/DNABERT2_PAPER_REPRO/
```

Important files:

| File | Description |
|---|---|
| `protocol.json` | Model revisions, configuration and experiment fingerprint |
| `input_sources_and_sha256.csv` | Data split sources and file hashes |
| `original_length_truncation_audit.csv` | Truncated sequence counts |
| `reproduction_results.csv` | Results for each completed seed |
| `paper_vs_reproduction_summary.csv` | Mean MCC, sample standard deviation and reference comparison |
| `figures/*.png` | MCC comparisons, loss curves and confusion matrices |
| `runs/<task>_seed<N>/trainer_log.csv` | Training and validation history, including validation MCC |
| `runs/<task>_seed<N>/test_results.json` | Final metrics and selected checkpoint |
| `runs/<task>_seed<N>/test_predictions.npz` | Test labels, predicted labels and logits |
| `README_REPRODUCTION.txt` | Experiment scope and limitations |
| `DNABERT2_PAPER_REPRO_RESULTS.zip` | Exported results archive |

The results ZIP excludes downloaded benchmark data, model weights and optimizer checkpoints.

---

## 10) Reproducibility and Checkpoint Recovery

Google Drive storage is enabled by default to preserve results across Colab sessions.

The pipeline:

- Records the model, code and fallback dataset revisions
- Checks the input split hashes and the experiment fingerprint
- Validates checkpoint files before resuming training
- Saves logs and final predictions for completed runs
- Reuses completed seeds instead of repeating them
- Verifies the output ZIP after creating it

The exact versions first resolved at execution time are stored in `protocol.json`. The source archive alone does not establish the revisions or PyTorch version of a previous execution.

---

## 11) Quick GPU Check

Before starting the nine full experiments, you can test the model on the T4 GPU without training on the GUE datasets or modifying saved experiment results.

```python
import config
from src import env, provenance
from src.model import load_tokenizer, preflight

config.SAVE_TO_GOOGLE_DRIVE = False
config.REQUIRE_GOOGLE_DRIVE = False
config.OUTPUT_DIR = "/content/quick_check"

workspace = env.setup()
protocol = provenance.build_protocol(workspace, {})
tokenizer = load_tokenizer(protocol)
preflight(protocol, tokenizer)
```

The preflight checks model and tokenizer loading, FP16 forward propagation, loss calculation, and backward propagation. A successful check prints `Preflight PASS`.

This check uses synthetic sequences and does not reproduce the full training experiments. Before starting the full experiments after this check, restore the original configuration by restarting the Colab runtime, or run:

```python
import importlib

importlib.reload(config)
```

---

## 12) Limitations

- Only three GUE datasets and three seeds per dataset are evaluated.
- Pretraining of DNABERT-2 is not reproduced.
- The original multi-GPU setup is replaced by one T4 with gradient accumulation.
- The modern implementation, attention kernel and classification head can differ from the original implementation.
- The identities of all original random seeds are not known.
- An official-data fallback to a mirror does not establish byte-for-byte equivalence.

For these reasons the project is a **partial reproduction**, not an exact replication of the original experiments.

---

## 13) References

- Zhou, Z. et al. *DNABERT-2: Efficient Foundation Model and Benchmark for Multi-Species Genome*. ICLR 2024. [Paper](https://openreview.net/forum?id=oMLQB4EZE1)
- [Official DNABERT-2 repository and GUE benchmark](https://github.com/MAGICS-LAB/DNABERT_2)
- [Original pretrained checkpoint](https://huggingface.co/zhihan1996/DNABERT-2-117M)
- [DNABERT-2 port used in this project](https://huggingface.co/Taykhoom/DNABERT2)
- [Remote model implementation](https://huggingface.co/Taykhoom/MosaicBERT-updated)
- [GUE Hugging Face mirror](https://huggingface.co/datasets/leannmlindsey/GUE)

The source repository does not redistribute model weights or benchmark data. A software license has not yet been assigned to the project.

---

## 14) Summary

The project provides a reproducible workflow for partial DNABERT-2 fine-tuning experiments under limited GPU resources:

- original GUE evaluation protocol
- full fine-tuning on three datasets
- validation-loss checkpoint selection
- final test MCC comparison
- saved predictions, logs and research artifacts

The main execution command is:

```python
from main import run_pipeline

workspace, results = run_pipeline()
```
