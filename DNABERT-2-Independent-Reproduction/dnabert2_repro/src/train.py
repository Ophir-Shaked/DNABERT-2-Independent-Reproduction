# Fine-tuning runs under the official protocol
"""Fine-tune all parameters and select the checkpoint with minimum validation loss.
Evaluate MCC on the test split only after checkpoint selection."""

import json                                         # Read/write JSON metadata
import os                                           # File and environment utilities
import shutil                                       # Copy or remove files and directories
import time                                         # Measure elapsed training time

import numpy as np                                  # Numerical arrays and operations
import pandas as pd                                 # Tables and CSV files
import torch                                        # Tensors, GPU and training operations
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef  # Classification metrics
from transformers import Trainer, TrainingArguments, default_data_collator, set_seed

import config                                       # Shared experiment settings
from src.checkpoints import PersistentProgress, select_resume_checkpoint
from src.metrics import compute_metrics
from src.model import create_model


# Saved results of earlier sessions
def load_saved_results(workspace, fingerprint):
    """Return the result records already on disk, repairing an interrupted CSV."""
    # The per-run JSON marker is authoritative: it is written only after metrics
    # and predictions are stored, so it cannot describe an unfinished run.
    results = []
    if workspace.results_csv.exists():              # Load it, but only if it belongs to this experiment
        results = pd.read_csv(workspace.results_csv).to_dict("records")
        # Refuse to extend another experiment's table.
        if any(r.get("run_fingerprint") != fingerprint for r in results):
            raise RuntimeError("Saved results do not match the current experiment fingerprint")

    for task in config.TASKS:                       # Recover completed runs whose row never reached the CSV
        for seed in config.SEEDS:
            marker = workspace.run_dir(task, seed) / "test_results.json"
            if not marker.exists():                 # This run never completed
                continue
            rec = json.loads(marker.read_text())
            if rec.get("run_fingerprint") != fingerprint:  # The saved seed describes a different protocol
                raise RuntimeError("Incompatible saved seed: " + str(marker))
            if not any(r.get("task") == task and int(r.get("seed", -1)) == seed  # Add the recovered run to the table
                       for r in results):
                results.append(rec)
    return results


def save_results(workspace, results):
    """Write reproduction_results.csv through a temporary file."""
    temp = workspace.results_csv.with_suffix(".csv.tmp")
    pd.DataFrame(results).to_csv(temp, index=False)
    os.replace(temp, workspace.results_csv)


# Official training arguments
def _training_arguments(run_dir, task, seed):
    """Return the TrainingArguments of one run, following run_dnabert2.sh."""
    spec = config.SPEC[task]
    return TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        overwrite_output_dir=False,
        run_name=f"{task}_seed{seed}",
        seed=int(seed), data_seed=int(seed),        # Random seeds for training and data ordering
        per_device_train_batch_size=config.MICRO_BATCH,  # Sequences per micro-batch
        gradient_accumulation_steps=config.ACCUMULATION,  # Accumulate gradients before an update
        per_device_eval_batch_size=config.EVAL_BATCH,
        num_train_epochs=spec["epochs"],            # Task-specific epoch budget
        learning_rate=config.LEARNING_RATE,
        warmup_steps=spec["warmup"],                # Learning-rate warmup steps
        weight_decay=config.WEIGHT_DECAY,
        optim=config.OPTIMIZER,
        lr_scheduler_type=config.SCHEDULER,
        fp16=config.FP16, bf16=False,               # Use FP16 rather than BF16
        eval_strategy="steps", eval_steps=spec["eval_steps"],  # Evaluate on validation every 200 updates
        save_strategy="steps", save_steps=spec["save_steps"],  # Save a checkpoint at each evaluation
        save_total_limit=config.SAVE_TOTAL_LIMIT,
        load_best_model_at_end=True,                # Restore the selected checkpoint
        metric_for_best_model="eval_loss", greater_is_better=False,  # Select minimum validation loss
        logging_strategy="steps", logging_steps=config.LOGGING_STEPS,
        report_to="none",
        dataloader_num_workers=0, dataloader_pin_memory=True,
        save_safetensors=True,
        remove_unused_columns=False,
        # Disable activation recomputation during backpropagation.
        gradient_checkpointing=False,
    )


# One fine-tuning run
def run_one(workspace, protocol, datasets, source_df, task, seed):
    """Return the result record of one run, training only when it is not finished."""
    fingerprint = protocol["run_fingerprint"]
    spec = config.SPEC[task]
    name = f"{task}_seed{seed}"
    run_dir = workspace.run_dir(task, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file = run_dir / "test_results.json"

    if result_file.exists():                        # Reuse the finished run instead of retraining it
        existing_result = json.loads(result_file.read_text())
        if existing_result.get("run_fingerprint") != fingerprint:  # The folder holds a result from another experiment
            raise RuntimeError(f"Conflicting saved result: {name} has different fingerprint")
        print("Already completed; loading saved result:", name)
        return existing_result

    set_seed(seed)                                  # Set random seed before model construction
    model = create_model(protocol)                  # Start each run from pretrained weights
    # Uses the updated-port sequence-classification head; original-head
    # equivalence with the authors' legacy implementation is not established.
    trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== {name} | {trainable_n:,} trainable parameters | "
          f"{spec['epochs']} original epochs ===")

    trainer = Trainer(
        model=model, args=_training_arguments(run_dir, task, seed),
        train_dataset=datasets[task]["train"],
        eval_dataset=datasets[task]["dev"],         # Validation, not test, for model selection
        data_collator=default_data_collator,
        compute_metrics=compute_metrics,
        callbacks=[PersistentProgress(run_dir, fingerprint)])

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        resume, had_existing = select_resume_checkpoint(run_dir, fingerprint)
        if resume:                                  # Continue the same seed from where it stopped
            print("Resuming from:", resume, flush=True)
        elif had_existing:                          # Restart only this unfinished seed
            print("No valid checkpoint; restarting ONLY this unfinished seed.", flush=True)
        else:
            print("Starting new seed:", name, flush=True)

        trainer.train(resume_from_checkpoint=resume)  # Restores the best DEV checkpoint at the end.

        # TEST is evaluated once only after checkpoint selection, never for tuning.
        pred = trainer.predict(datasets[task]["test"], metric_key_prefix="test")
        y = np.asarray(pred.label_ids)              # True test labels
        logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        logits = np.asarray(logits)
        yhat = np.argmax(logits, axis=1)            # Predicted class per sequence
        mcc = float(matthews_corrcoef(y, yhat))     # Test MCC

        best_ckpt = trainer.state.best_model_checkpoint
        stats = dict(
            task=task, seed=seed, run_fingerprint=fingerprint,
            train_n=len(datasets[task]["train"]),
            dev_n=len(datasets[task]["dev"]), test_n=len(y),
            test_MCC=mcc, paper_MCC=spec["paper_mcc"],
            delta_MCC=mcc - spec["paper_mcc"],
            test_F1_macro=float(f1_score(y, yhat, average="macro", zero_division=0)),
            test_accuracy=float(accuracy_score(y, yhat)),
            trainable_parameters=trainable_n,
            gpu_peak_allocated_GiB=float(torch.cuda.max_memory_allocated() / 2 ** 30),
            wall_seconds=float(time.perf_counter() - t0),
            best_checkpoint=str(best_ckpt),
            best_checkpoint_step=int(str(best_ckpt).split("-")[-1]) if best_ckpt else None,
            checkpoint_retained=bool(config.KEEP_LARGE_MODEL_CHECKPOINTS),
            best_dev_loss=float(trainer.state.best_metric)
            if trainer.state.best_metric is not None else None,
            actual_optimizer_steps=int(trainer.state.global_step),
            epochs_scheduled=int(spec["epochs"]),
            effective_batch=config.EFFECTIVE_BATCH, fp16=config.FP16,
            model_revision=protocol["model_revision"],
            data_source=source_df[source_df.task == task].source.iloc[0])

        # Save TEST predictions so confusion matrices never require re-evaluation.
        np.savez_compressed(run_dir / "test_predictions.npz", true=y, predicted=yhat,
                            logits=logits.astype(np.float32))
        pd.DataFrame(trainer.state.log_history).to_csv(run_dir / "trainer_log.csv", index=False)

        # Write the completion marker LAST and atomically, after all metrics and
        # predictions are saved; interrupted sessions cannot masquerade as done.
        temporary_result = run_dir / "test_results.json.tmp"
        temporary_result.write_text(json.dumps(stats, indent=2))
        os.replace(temporary_result, result_file)
        print(f"COMPLETED {name}: test MCC={mcc * 100:.2f}; "
              f"paper reference={spec['paper_mcc'] * 100:.2f}; "
              f"difference={(mcc - spec['paper_mcc']) * 100:+.2f} points")
        return stats
    finally:
        # Free the GPU before the next seed, and drop checkpoints only once the run is done.
        del trainer, model
        torch.cuda.empty_cache()
        if result_file.exists() and not config.KEEP_LARGE_MODEL_CHECKPOINTS:  # Reclaim several GB of Drive space
            shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)


# Experiment loop
def run_all(workspace, protocol, datasets, source_df, on_result=None):
    """Return the result records of all runs, saving after each finished seed."""
    results = load_saved_results(workspace, protocol["run_fingerprint"])
    if results:                                     # Persist the repaired table and refresh derived output
        save_results(workspace, results)
        if on_result:
            on_result(results)

    total = len(config.TASKS) * len(config.SEEDS)
    for task in config.TASKS:                       # Train the planned trials in a fixed, reproducible order
        for seed in config.SEEDS:
            # Keep the stored measurement untouched.
            if any((r.get("task"), int(r.get("seed", -1))) == (task, seed) for r in results):
                print("Previously completed:", (task, seed))
                continue
            results.append(run_one(workspace, protocol, datasets, source_df, task, seed))
            save_results(workspace, results)
            print(f"Saved completed run {len(results)}/{total}")
            if on_result:                           # Rebuild figures now, so a later crash loses nothing
                on_result(results)
    return results
