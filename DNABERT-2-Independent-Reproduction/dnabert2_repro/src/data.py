
import hashlib                                      # SHA-256 hashes for input files and protocol
import shutil                                       # Copy or remove files and directories
import zipfile                                      # Read/write ZIP archives

import pandas as pd                                 # Tables and CSV files

import config                                       # Shared experiment settings


# Official archive acquisition
def fetch_official_archive(workspace):
    """Return the member names of a validated official archive, or None."""
    # A Google Drive quota error returns an HTML page instead of a ZIP, so the
    # archive is CRC-checked before any split is read out of it.
    if config.DATA_SOURCE != "OFFICIAL_FIRST":      # The user asked for the mirror explicitly
        return None

    import gdown

    archive = workspace.archive_path
    if not archive.exists():                        # Fetch it once; later sessions reuse the cached copy
        print("Attempting official GUE_v2.zip from authors' Google Drive ...")
        try:
            result = gdown.download(id=config.OFFICIAL_GUE_GOOGLE_DRIVE_ID,
                                    output=str(archive), quiet=False, fuzzy=True)
            if result is None:                      # gdown produced no file, typically a Drive quota limit
                raise RuntimeError("gdown returned no file (perhaps Drive quota)")
        except Exception as exc:
            print("Official Drive archive unavailable:", repr(exc)[:350])
            if archive.exists():                    # Delete it, so it cannot be mistaken for the real archive
                archive.unlink()

    if not archive.exists():                        # Signal the caller to fall back to the pinned mirror
        return None
    try:
        with zipfile.ZipFile(archive) as z:
            bad = z.testzip()  # Checks archive integrity before use.
            if bad is not None:                     # A failed CRC means a truncated or damaged download
                raise RuntimeError(f"ZIP CRC failure: {bad}")
            names = z.namelist()
        print("Original GUE ZIP validated:", archive.stat().st_size // 2 ** 20, "MiB")
        return names
    except Exception as exc:
        print("Original GUE ZIP unusable:", repr(exc)[:300])
        archive.unlink(missing_ok=True)
        return None


# Provenance resolution
def _official_member(archive_names, task, split):
    """Return the archive entry for one split, or None when it is absent."""
    if archive_names is None:                       # No official archive was obtained at all
        return None
    suffix = "/" + config.SPEC[task]["folder"] + "/" + split + ".csv"
    matches = [n for n in archive_names if ("/" + n.lstrip("/")).endswith(suffix)]
    if len(matches) > 1:                            # An ambiguous path could silently select the wrong file
        raise RuntimeError(f"Ambiguous path in official ZIP: {task}/{split} -> {matches}")
    return matches[0] if matches else None


def resolve_sources(archive_names, mirror_revision):
    """Map every task to ('OFFICIAL_ZIP', members) or ('HF_MIRROR', {})."""
    # A partially present task in the archive is treated as absent: all three
    # splits then come from the mirror, and the choice is reported.
    sources = {}
    for task in config.TASKS:                       # Resolve the provenance of every task before any file is read
        members = {s: _official_member(archive_names, task, s) for s in config.SPLITS}
        if all(members.values()):                   # Use the authors' archive for this task
            sources[task] = ("OFFICIAL_ZIP", members)
        else:
            if any(members.values()):               # Say out loud that the whole task moves to the mirror
                print(f"WARNING: official archive lacks some splits for {task}; "
                      "switching ALL three splits to HF mirror")
            if mirror_revision is None:             # Without a pinned mirror there is no auditable fallback
                raise RuntimeError(
                    f"Official data missing for {task}, and mirror could not be pinned")
            sources[task] = ("HF_MIRROR", {})
    return sources


# Split loading and validation
def _load_split(workspace, task_sources, mirror_revision, task, split, records):
    """Return the sequence/label frame of one split and append its provenance record."""
    from huggingface_hub import hf_hub_download

    spec = config.SPEC[task]
    dest = workspace.datasets / task / (split + ".csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    source, members = task_sources[task]

    if source == "OFFICIAL_ZIP":                    # Extract the documented member from the validated archive
        with zipfile.ZipFile(workspace.archive_path) as z, open(dest, "wb") as out:
            shutil.copyfileobj(z.open(members[split]), out)
    else:
        # Download the mirror at the pinned revision, never at its moving head.
        remote_path = spec["mirror"] + "/" + split + ".csv"
        src_path = hf_hub_download(repo_id=config.MIRROR_REPO, repo_type="dataset",
                                   filename=remote_path, revision=mirror_revision)
        shutil.copy2(src_path, dest)

    raw_bytes = dest.read_bytes()
    data = pd.read_csv(dest)
    if not {"sequence", "label"}.issubset(data.columns):  # The file is not the GUE classification format
        raise ValueError(f"Unexpected columns in {dest}: {list(data.columns)}")
    # Stop rather than impute anything into a benchmark split.
    if data.isna().any().any() or (data.sequence.astype(str).str.len() == 0).any():
        raise ValueError(f"Missing/empty sequences or labels in {dest}; abort, no silent cleanup")
    # The authors use raw DNA strings and integer labels. No resampling/normalizing.
    if sorted(data.label.unique().tolist()) != [0, 1]:  # A different label set would change the reported MCC
        raise ValueError(f"Expected raw binary 0/1 labels in {dest}, got {data.label.unique()}")

    # Persist a provenance row for every file in use.
    records.append(dict(task=task, split=split, source=source,
                        sha256=hashlib.sha256(raw_bytes).hexdigest(), examples=len(data)))
    return data[["sequence", "label"]]


def load_all(workspace, mirror_revision):
    """Return (DATA, source_df) after validating all splits of all tasks."""
    archive_names = fetch_official_archive(workspace)
    task_sources = resolve_sources(archive_names, mirror_revision)

    records = []
    data = {}
    for task in config.TASKS:                       # Load train/dev/test of each task from its single chosen provenance
        splits = {s: _load_split(workspace, task_sources, mirror_revision, task, s, records)
                  for s in config.SPLITS}
        actual = tuple(len(splits[s]) for s in config.SPLITS)
        if actual != config.SPEC[task]["counts"]:   # Refuse to produce an invalid paper comparison
            raise RuntimeError(
                f"DATA COUNT MISMATCH {task}: found {actual} vs paper "
                f"{config.SPEC[task]['counts']}; not proceeding with an invalid paper comparison")
        data[task] = splits
        print(f"Verified {task}: train/dev/test={actual}, class labels 0/1")

    source_df = pd.DataFrame(records)
    source_df.to_csv(workspace.sources_csv, index=False)
    return data, source_df
