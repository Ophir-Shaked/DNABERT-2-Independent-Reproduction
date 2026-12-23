# Tokenization of the GUE splits
"""Convert GUE sequences into token IDs and attention masks.
Use the original token limits and record how many sequences are truncated."""

import numpy as np                                  # Numerical arrays and operations
import pandas as pd                                 # Tables and CSV files
import torch                                        # Tensors, GPU and training operations
from torch.utils.data import Dataset                # PyTorch dataset interface

import config                                       # Shared experiment settings


# Torch dataset
class GUEData(Dataset):
    """Matches official tokenizer(..., padding='longest', truncation=True)."""

    def __init__(self, tokenizer, frame, task, split):
        spec = config.SPEC[task]
        sequences = frame.sequence.astype(str).tolist()  # Raw DNA strings
        self.y = torch.tensor(frame.label.to_numpy(dtype=np.int64), dtype=torch.long)
        # The official script applies max_length and truncation. Do not remove this:
        # a longer budget would be a different experiment, not a reproduction.
        enc = tokenizer(sequences, padding="longest", truncation=True,
                        max_length=spec["length"], return_tensors="pt")
        self.ids = enc["input_ids"].long()          # Token IDs
        self.attention = enc["attention_mask"].long()  # Mask for padding tokens
        if len(self.ids) != len(self.y):            # The split would be silently misaligned
            raise RuntimeError("Tokenization count mismatch")

        # Audit true truncations; replicate the paper even when the count is above zero.
        truncated = 0                               # Number of sequences exceeding the token budget
        for i in range(0, len(sequences), 256):     # Re-tokenize without truncation in batches to count real cuts
            ids = tokenizer(sequences[i:i + 256], add_special_tokens=True,
                            truncation=False, padding=False)["input_ids"]
            truncated += sum(len(a) > spec["length"] for a in ids)
        self.truncated = truncated
        print(f"Tokenized {task}/{split}: tensor {tuple(self.ids.shape)}, "
              f"cut by official max_length={spec['length']}: {truncated}/{len(self.y)}")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {"input_ids": self.ids[idx], "attention_mask": self.attention[idx],
                "labels": self.y[idx]}


# Dataset construction and truncation audit
def build_datasets(tokenizer, data, workspace):
    """Return nested task/split datasets and write the truncation audit CSV."""
    datasets = {task: {split: GUEData(tokenizer, data[task][split], task, split)
                       for split in config.SPLITS}
                for task in config.TASKS}
    audit = pd.DataFrame([
        {"task": t, "split": s, "max_length": config.SPEC[t]["length"],
         "truncated_sequences": datasets[t][s].truncated,
         "rows": len(datasets[t][s])}
        for t in config.TASKS for s in config.SPLITS])
    # Persist a table for independent analysis and validation.
    audit.to_csv(workspace.truncation_csv, index=False)
    return datasets
