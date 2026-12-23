# Pinned revisions, protocol record and run fingerprint
"""Record model and data revisions, input hashes and experiment settings.
Use a fingerprint to distinguish experiments when resuming training."""

import hashlib                                      # SHA-256 hashes for input files and protocol
import json                                         # Read/write JSON metadata

import config                                       # Shared experiment settings
from src.env import atomic_text                     # Write text files atomically


# Previous session state
def read_previous(workspace):
    """Return the previous protocol.json as a dict, or an empty dict."""
    path = workspace.protocol_path
    if path.exists():                               # Reuse the recorded protocol of the interrupted experiment
        return json.loads(path.read_text())
    has_training_files = (any(workspace.runs.glob("*/checkpoints/checkpoint-*"))
                          or any(workspace.runs.glob("*/test_results.json"))
                          or workspace.results_csv.exists())
    if has_training_files:                          # Their provenance cannot be verified at all
        raise RuntimeError(
            "Existing training files have no protocol.json; cannot verify compatibility.")
    return {}


# Protocol record
def build_protocol(workspace, previous):
    """Return the protocol dict of this run, with pinned Hugging Face revisions."""
    # The weights and the remote modeling code live in two different repositories;
    # both are pinned, because either one can change the computation.
    from huggingface_hub import HfApi

    protocol = dict(
        tasks=config.TASKS, seeds=config.SEEDS, checkpoint=config.MODEL_ID,
        source_preference=config.DATA_SOURCE,
        official_drive_id=config.OFFICIAL_GUE_GOOGLE_DRIVE_ID,
        gpu=workspace.gpu_name, gpu_vram_gib=workspace.vram_gib,
        torch=workspace.torch_version, transformers=workspace.transformers_version,
        model_architecture="AutoModelForSequenceClassification (HF MosaicBERT port)",
        attention="sdpa (T4 port; not official Triton kernel)",
        training="FULL finetuning (all pretrained model weights trainable)",
        optimizer=config.OPTIMIZER, scheduler=config.SCHEDULER, lr=config.LEARNING_RATE,
        effective_batch=config.EFFECTIVE_BATCH, micro_batch=config.MICRO_BATCH,
        accumulation=config.ACCUMULATION, weight_decay=config.WEIGHT_DECAY,
        fp16=config.FP16, precision="T4 FP16",
        best_checkpoint="minimum validation cross-entropy; evaluated every 200 optimizer steps",
        eval_metric="MCC for all chosen binary tasks",
        original_repo="https://github.com/MAGICS-LAB/DNABERT_2",
        model_original="https://huggingface.co/zhihan1996/DNABERT-2-117M",
        original_paper="https://openreview.net/forum?id=oMLQB4EZE1",
        specs={t: config.SPEC[t] for t in config.TASKS},
        limitations=list(config.LIMITATIONS),
    )

    api = HfApi()
    # Pin each repository to one commit for the whole experiment.
    for key, repo in [("model_revision", config.MODEL_ID),
                      ("model_code_revision", config.MODEL_CODE_REPO)]:
        protocol[key] = previous.get(key) or api.model_info(repo).sha
        if not protocol[key]:                       # Refuse an unpinned scientific reproduction
            raise RuntimeError("Cannot pin " + key)

    if "mirror_revision" in previous:               # Keep the revision the earlier session actually used
        protocol["mirror_revision"] = previous["mirror_revision"]
    else:
        try:
            protocol["mirror_revision"] = api.dataset_info(config.MIRROR_REPO).sha
        except Exception as exc:
            # The mirror is needed only if the official archive is inaccessible.
            print("NOTE: mirror revision lookup failed; official archive may still work:",
                  repr(exc)[:200])
            protocol["mirror_revision"] = None

    print("Pinned model revision:", protocol["model_revision"])
    print("Pinned code revision:", protocol["model_code_revision"])
    return protocol


# Experiment fingerprint
def finalize_fingerprint(workspace, protocol, source_df, previous):
    """Add run_fingerprint to the protocol, persist it, and refuse mixed experiments."""
    # The fingerprint deliberately includes the SHA-256 of every input file, so a
    # changed benchmark copy cannot be combined with seeds trained on the old one.
    payload = dict(
        files=source_df.sort_values(["task", "split"])
                       [["task", "split", "sha256", "source"]].to_dict("records"),
        tasks=config.TASKS, seeds=config.SEEDS,
        specs={t: config.SPEC[t] for t in config.TASKS},
        model=config.MODEL_ID, model_revision=protocol["model_revision"],
        model_code_revision=protocol["model_code_revision"],
        effective_batch=config.MICRO_BATCH * config.ACCUMULATION,
        micro_batch=config.MICRO_BATCH, accumulation=config.ACCUMULATION,
        lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY, warmup=50,
        fp16=config.FP16, checkpoint_policy="best_eval_loss_every_200_steps")
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    protocol["run_fingerprint"] = fingerprint

    # Stop instead of blending two experiments.
    if previous and previous.get("run_fingerprint") not in (None, fingerprint):
        raise RuntimeError(
            "Existing results belong to another data/model/protocol version. "
            "Move or rename the old DNABERT2_PAPER_REPRO Drive folder, "
            "or restore the original configuration; no mixed results allowed.")

    # Write structured experiment metadata for independent audit.
    atomic_text(workspace.protocol_path, json.dumps(protocol, indent=2))
    print("Audited experiment fingerprint:", fingerprint[:20])
    return fingerprint
