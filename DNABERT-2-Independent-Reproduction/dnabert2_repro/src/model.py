# Pretrained DNABERT-2 weights and preflight checks
"""Load the pretrained DNABERT-2 backbone, tokenizer and binary classification head.
Check the model with a forward and backward pass before training."""

import gc                                           # Release unused Python objects

import torch                                        # Tensors, GPU and training operations
from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
                          set_seed)

import config                                       # Shared experiment settings


# Tokenizer
def load_tokenizer(protocol):
    """Return the tokenizer at the pinned revision, after checking its vocabulary."""
    print("Loading model tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_ID, revision=protocol["model_revision"],
        trust_remote_code=True, use_fast=True, padding_side="right",
        code_revision=protocol["model_code_revision"])
    if tokenizer.pad_token_id is None:              # Batching with padding='longest' would be impossible
        raise RuntimeError("DNABERT-2 tokenizer lacks a pad token; cannot continue")
    if tokenizer.vocab_size != config.VOCAB_SIZE:   # The wrong tokenizer was downloaded
        raise RuntimeError(
            f"Unexpected BPE vocabulary size: {tokenizer.vocab_size} (paper: {config.VOCAB_SIZE})")
    return tokenizer


# Model construction
def create_model(protocol, nclasses=2):
    """Return a sequence-classification model with a verified pretrained backbone."""
    # A newly initialized classification head is expected; missing backbone
    # weights are not acceptable in a claimed reproduction.
    model_config = AutoConfig.from_pretrained(
        config.MODEL_ID, revision=protocol["model_revision"],
        trust_remote_code=True, code_revision=protocol["model_code_revision"])
    model_config.num_labels = nclasses              # Two output classes for the selected GUE tasks
    model, load_info = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_ID, config=model_config, revision=protocol["model_revision"],
        trust_remote_code=True, code_revision=protocol["model_code_revision"],
        attn_implementation="sdpa", output_loading_info=True)
    if not hasattr(model, "classifier"):            # The port may name the head differently; inspect parameters
        print("NOTICE: classification head has a different name; checking parameters")
    missing = load_info.get("missing_keys", [])     # Parameters absent from the checkpoint
    nonhead = [k for k in missing
               if not any(t in k for t in ("classifier", "score", "pooler"))]
    if nonhead:                                     # The model would train from partly random weights
        raise RuntimeError("Backbone weights were not loaded! Unexpected missing: "
                           + str(nonhead[:15]))
    # The head must emit exactly the number of classes of the binary GUE task.
    if getattr(model.config, "num_labels", None) != nclasses:
        raise RuntimeError("Incorrect classification head output count")
    return model


# Preflight
def preflight(protocol, tokenizer, device="cuda"):
    """Train-mode smoke check of the checkpoint, the head, FP16 and the gradients."""
    print("Preflight: actual DNABERT-2 checkpoint, classifier, FP16, forward/backward")
    set_seed(config.SEEDS[0])
    probe = create_model(protocol).to(device)
    probe.train()
    micro = config.MICRO_BATCH
    # Use the longest selected task's token budget and the configured microbatch.
    # This still does not guarantee peak optimizer-memory usage during training.
    demo = tokenizer((["ACGT" * 150, "TGCA" * 150] * (micro // 2 + 1))[:micro],
                     truncation=True, padding=True,
                     max_length=max(config.SPEC[t]["length"] for t in config.TASKS),
                     return_tensors="pt")
    demo = {k: v.to(device) for k, v in demo.items()}
    out = loss = gradients = None
    try:
        with torch.autocast("cuda", dtype=torch.float16):
            out = probe(**demo, labels=torch.arange(micro, device=device) % 2)
            if out.logits.shape != (micro, 2):      # The head is not a binary classifier
                raise RuntimeError(f"Unexpected classification logits shape: {out.logits.shape}")
            loss = out.loss
        if not torch.isfinite(loss):                # FP16 already diverged on a trivial batch
            raise RuntimeError("nonfinite preflight loss")
        loss.backward()
        gradients = [p.grad for _, p in probe.named_parameters()
                     if p.requires_grad and p.grad is not None]
        # Backpropagation through the port is broken.
        if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise RuntimeError("missing or nonfinite gradients")
        print("Preflight PASS. Trainable parameters:",
              sum(p.numel() for p in probe.parameters()))
    finally:
        # Release the probe before real training, so it cannot cause an OOM.
        del probe, demo, out, loss, gradients
        gc.collect()
        torch.cuda.empty_cache()
