"""The Geneformer cell-type classifier: model specs, tokenisation, the training-set split, forward passes and the
saved-classifier reader, carved out of the built-in single-cell runner.

Vendored from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8, run_scripts/run_geneformer.py (559 lines): the
constants and every function the `finetune` and `inference` modes use, verbatim, except (1) a checkpoint is looked up at
$GENEFORMER_WEIGHTS/<name> (the Hugging Face repository layout) instead of $GENEFORMER_WEIGHTS/models/<name>, and
(2) `run_finetune` / `run_inference` are rebuilt below as functions the tracking and predictor code can call. The `embed`
mode, the command line, and the gene-dictionary files (which come from the upstream `geneformer` package) are not part of
this file.

Tokenization is upstream's rank value encoding (geneformer/tokenizer.py): each gene's count is divided by its non-zero
median across the pretraining corpus, the cell's detected genes are ranked by that value, and the ranking is cut to the
model's input size; V2 models add <cls> and <eos>. Fine-tuning is upstream's Classifier.train_classifier on those tokens.
"""
# ruff: noqa: RUF046  (vendored code kept as it is upstream)
import json
import os
import pickle
import shutil
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

import gf_io as scio

TOOL = "geneformer"
# obsm["X_geneformer"], obs["geneformer_label"]: one key for every checkpoint, so the viewer and
# later tools read one name; the checkpoint itself is in summary.json.
OUTPUT_KEY = "geneformer"
WEIGHTS_DIR = os.environ.get("GENEFORMER_WEIGHTS", "/opt/geneformer-weights")

# The checkpoints the form offers, keyed by the setting value. V2 models read 4096 tokens with
# <cls>/<eos> and the 104M-cell dictionaries; V1 reads 2048 tokens and the 30M-cell dictionaries.
MODELS = {
    "V2-316M": {"dir": "Geneformer-V2-316M", "version": "V2"},
    "V2-104M": {"dir": "Geneformer-V2-104M", "version": "V2"},
    "V2-104M_CLcancer": {"dir": "Geneformer-V2-104M_CLcancer", "version": "V2"},
    "V1-10M": {"dir": "Geneformer-V1-10M", "version": "V1"},
}
DEFAULT_MODEL = "V2-316M"
INPUT_SIZE = {"V1": 2048, "V2": 4096}

# Rows per forward pass, halved on a CUDA out-of-memory error. Sized for a 48 GB L40S at full
# 4096-token cells under bf16; batches are length-sorted, longest first.
FORWARD_BATCH = {"V2-316M": 32, "V2-104M": 64, "V2-104M_CLcancer": 64, "V1-10M": 128}
MIN_GENES = 500
# Host memory measured at 11.5k PBMC cells: ~1.5 GB base + ~0.17 MB per cell (the matrix, its gene-mapped
# copy and results.h5ad), so 200k cells fits the 48Gi T2 pod with room. ~45 cells/s for V2-316M on an L40S.
MAX_CELLS = 200_000
# The same sizing for the file itself: loading keeps the uploaded matrix, a raw-counts copy and the
# gene-mapped copy at once, so a file that expands past this would not fit the pod whatever its cells.
MAX_INPUT_BYTES = 12 * 1024**3
MIN_CELLS_PER_CLASS = 5
# training_batch_size needs more than five batches of at least one cell.
MIN_TRAIN_CELLS = 6
# Training cells x epochs. Measured ~14 cells/s per epoch for V2-316M on an L40S, so this is ~20 h,
# inside the trainer's 24 h T2 timeout.
MAX_CELL_EPOCHS = 1_000_000
# Not in the built-in (review round 2): upstream's Trainer also scores every validation cell once per epoch (evaluation_strategy
# "epoch"), forward only, and the cap above does not count that. The rates are the ones measured for V2-316M on an L40S
# (~14 cells/s training, above; ~45 cells/s forward, at MAX_CELLS). The trainer's evaluation batches are not length-sorted, so
# the real forward rate is lower: the estimate is a floor, and only a run that cannot finish in time is refused.
TRAIN_CELLS_PER_SECOND = 14
EVAL_CELLS_PER_SECOND = 45
TRAINER_TIMEOUT_HOURS = 24
MAX_CLASSES = 500
SEED = 42
CLASSIFIER_META = "tamarind_classifier.json"
DEFAULT_FROZEN_SHARE = 0.33


def model_spec(name):
    if name not in MODELS:
        raise scio.InputError(f"Unknown Geneformer model {name!r}. Choose one of {', '.join(MODELS)}.")
    spec = dict(MODELS[name])
    spec["name"] = name
    spec["path"] = os.path.join(WEIGHTS_DIR, spec["dir"])
    spec["input_size"] = INPUT_SIZE[spec["version"]]
    spec["special_tokens"] = spec["version"] == "V2"
    return spec


def load_dictionaries(version):
    """(token, median, mapping, name->id) dictionaries for a model series, from the geneformer package."""
    import geneformer

    if version == "V1":
        files = (geneformer.TOKEN_DICTIONARY_FILE_30M, geneformer.GENE_MEDIAN_FILE_30M,
                 geneformer.ENSEMBL_MAPPING_FILE_30M, geneformer.ENSEMBL_DICTIONARY_FILE_30M)
    else:
        files = (geneformer.TOKEN_DICTIONARY_FILE, geneformer.GENE_MEDIAN_FILE,
                 geneformer.ENSEMBL_MAPPING_FILE, geneformer.ENSEMBL_DICTIONARY_FILE)
    loaded = []
    for path in files:
        with open(path, "rb") as fh:
            loaded.append(pickle.load(fh))
    return tuple(loaded)


def gene_vocab(token_dict, name_id_dict):
    """The model's genes as the table map_genes reads: ensembl_id, plus a symbol where one is known."""
    genes = [g for g in token_dict if str(g).startswith("ENS")]
    gene_set = set(genes)
    named = [(gid, name) for name, gid in name_id_dict.items() if gid in gene_set]
    unnamed = gene_set - {gid for gid, _ in named}
    rows = named + [(gid, None) for gid in sorted(unnamed)]
    return pd.DataFrame(rows, columns=["ensembl_id", "symbol"])


def gene_aliases(mapping_dict, token_dict):
    """Upstream's ID-collapsing map (retired IDs, symbols) restricted to genes the model knows."""
    return {k: v for k, v in mapping_dict.items() if v in token_dict}


def tokenize(adata, token_dict, median_dict, input_size, special_tokens):
    """Rank value encoding of every cell. adata: raw counts, var_names = the model's Ensembl IDs.

    Returns (list of int64 token arrays, one per cell; per-cell count of detected model genes).
    A cell with no detected model gene gets an empty array (the caller drops it, as upstream does).
    """
    genes = list(adata.var_names)
    tokens = np.array([token_dict[g] for g in genes], dtype=np.int64)
    medians = np.array([median_dict[g] for g in genes], dtype=np.float64)
    X = sp.csr_matrix(adata.X)
    keep = input_size - 2 if special_tokens else input_size
    cls_id, eos_id = token_dict.get("<cls>"), token_dict.get("<eos>")
    cells, detected = [], np.zeros(X.shape[0], dtype=np.int64)
    for i in range(X.shape[0]):
        start, end = X.indptr[i], X.indptr[i + 1]
        cols, vals = X.indices[start:end], X.data[start:end]
        nonzero = vals > 0
        cols, vals = cols[nonzero], vals[nonzero]
        detected[i] = len(cols)
        if not len(cols):
            cells.append(np.zeros(0, dtype=np.int64))
            continue
        # Stable, so genes tied on the scaled value keep matrix order and reruns agree.
        order = np.argsort(-(vals / medians[cols]), kind="stable")[:keep]
        ranked = tokens[cols[order]]
        if special_tokens:
            ranked = np.concatenate(([cls_id], ranked, [eos_id])).astype(np.int64)
        cells.append(ranked)
    return cells, detected


def prepare(job, spec):
    """Read the staged file, map genes onto the model and tokenize.

    Returns (original AnnData restricted to the cells kept, token arrays for those cells, stats).
    """
    original, working = scio.load_job_input(job, max_cells=MAX_CELLS, max_bytes=MAX_INPUT_BYTES)
    if working.n_obs > MAX_CELLS:
        raise scio.InputError(f"The file has {working.n_obs:,} cells; Geneformer jobs take at most {MAX_CELLS:,}.")
    token_dict, median_dict, mapping_dict, name_id_dict = load_dictionaries(spec["version"])
    mapped, gene_stats = scio.map_genes(
        working, gene_vocab(token_dict, name_id_dict), target="ensembl",
        gene_column=job.get("gene_column"), min_genes=MIN_GENES, species="human",
        aliases=gene_aliases(mapping_dict, token_dict),
    )
    cells, detected = tokenize(mapped, token_dict, median_dict, spec["input_size"], spec["special_tokens"])
    kept = np.flatnonzero(detected > 0)
    if not len(kept):
        raise scio.InputError("No cell expresses any gene Geneformer knows; check that the matrix holds counts per gene.")
    limit = spec["input_size"] - (2 if spec["special_tokens"] else 0)
    stats = dict(gene_stats)
    stats.update({
        "counts_source": working.uns.get("tamarind_counts_source", "X"),
        "cells_in_file": int(working.n_obs),
        "cells_without_model_genes": int(working.n_obs - len(kept)),
        "median_genes_per_cell": float(np.median(detected[kept])),
        "cells_truncated": int(np.sum(detected[kept] > limit)),
    })
    # results.h5ad carries the cells as uploaded (all genes, feature-type filter undone); the
    # working copy's obs_names are the same cells in the same order.
    original = original[working.obs_names[kept]].copy()
    return original, [cells[i] for i in kept], stats, working.obs.iloc[kept]


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast(device):
    """bf16 autocast on a GPU that has it: the forward pass runs ~3x faster in half the memory. The
    box parity check against upstream's fp32 EmbExtractor is what this rests on."""
    import contextlib

    import torch

    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def precision():
    import torch

    return "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp32"


def pool(hidden, lengths, special_tokens):
    """One vector per cell from a layer's hidden states: <cls> (V2) or the mean over the cell's genes (V1)."""
    import torch

    if special_tokens:
        return hidden[:, 0, :]
    positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
    mask = (positions < lengths[:, None]).unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / lengths[:, None].to(hidden.dtype)


def forward_cells(model, cells, pad_id, batch_size, special_tokens, with_logits=False, log_every=50):
    """Embeddings (second-to-last layer, pooled) and optionally class probabilities, in `cells` order."""
    import torch

    device = next(model.parameters()).device
    layer = model.config.num_hidden_layers - 1
    order = np.argsort([-len(c) for c in cells], kind="stable")
    embs = [None] * len(cells)
    probs = [None] * len(cells) if with_logits else None
    start, batch, step = 0, batch_size, 0
    model.eval()
    while start < len(order):
        idx = order[start:start + batch]
        width = max(len(cells[i]) for i in idx)
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        for row, i in enumerate(idx):
            ids[row, :len(cells[i])] = torch.as_tensor(cells[i])
        lengths = torch.tensor([len(cells[i]) for i in idx], device=device)
        mask = (torch.arange(width)[None, :] < lengths.cpu()[:, None]).long()
        try:
            with torch.no_grad(), _autocast(device):
                out = model(input_ids=ids.to(device), attention_mask=mask.to(device), output_hidden_states=True)
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            print(f"CUDA out of memory; forward batch now {batch}", flush=True)
            continue
        pooled = pool(out.hidden_states[layer], lengths, special_tokens).float().cpu().numpy()
        p = torch.softmax(out.logits.float(), dim=-1).cpu().numpy() if with_logits else None
        for row, i in enumerate(idx):
            embs[i] = pooled[row]
            if with_logits:
                probs[i] = p[row]
        start += len(idx)
        step += 1
        if step % log_every == 0:
            print(f"  {start:,}/{len(order):,} cells", flush=True)
    return np.stack(embs).astype(np.float32), (np.stack(probs) if with_logits else None)


def _load(model_class, path):
    import torch

    model = model_class.from_pretrained(path, output_hidden_states=True, output_attentions=False)
    return model.to(_device()).to(torch.float32)


def _pad_id(version):
    token_dict = load_dictionaries(version)[0]
    return token_dict.get("<pad>", 0)


def _gpu_peak():
    """Peak memory of this process so far: host RSS, and on a GPU what tensors held and the allocator reserved."""
    import resource

    import torch

    peak = {"max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 2)}
    if torch.cuda.is_available():
        peak["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        peak["gpu_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
    return peak


def split_labels(labels, validation_fraction, max_cells, seed=SEED):
    """(train, validation) index arrays over the cells with a label; caps training at max_cells.

    Split per cell type, so every type is in both parts: round(share x cells) of each type, at
    least one and never all of them, go to validation. (A whole-set stratified split can leave a
    rare type out of validation, which then scores an artificial zero F1 for it.)
    """
    rng = np.random.default_rng(seed)
    labelled = np.flatnonzero(labels.notna().values & (labels.astype(str).str.strip() != "").values)
    y = labels.iloc[labelled].astype(str).values
    classes = np.unique(y)
    train, valid = [], []
    for c in classes:
        members = rng.permutation(labelled[y == c])
        held = min(len(members) - 1, max(1, int(round(len(members) * validation_fraction))))
        valid.append(members[:held])
        train.append(members[held:])
    train, valid = np.concatenate(train), np.concatenate(valid)
    if len(train) < MIN_TRAIN_CELLS:
        raise scio.InputError(
            f"Only {len(train)} labelled cells are left for training after the validation split; "
            f"label at least {MIN_TRAIN_CELLS} or lower the validation share."
        )
    if len(train) > max_cells:
        if max_cells < len(classes):
            raise scio.InputError(f"Allow at least {len(classes)} training cells, one per cell type.")
        train = cap_per_class(train, labels.iloc[train].astype(str).values, max_cells, seed)
    return np.sort(train), np.sort(valid)


def cap_per_class(idx, y, max_cells, seed=SEED):
    """max_cells of idx, in proportion to each class's share but never dropping a class: every class
    keeps at least one cell (a proportional draw gives a rare class none)."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    quota = np.maximum(1, np.floor(counts * max_cells / len(y))).astype(int)
    quota = np.minimum(quota, counts)
    while quota.sum() > max_cells:  # the floor of 1 can overshoot; trim the largest classes
        quota[np.argmax(quota)] -= 1
    picked = [rng.choice(idx[y == c], size=q, replace=False) for c, q in zip(classes, quota)]
    chosen = np.concatenate(picked)
    spare = max_cells - len(chosen)
    if spare:
        rest = np.setdiff1d(idx, chosen)
        chosen = np.concatenate([chosen, rng.choice(rest, size=spare, replace=False)])
    return chosen


def frozen_layers(num_layers, share):
    """Whole layers kept frozen for a share of the model (0.33 of V1's 6 is 2, as upstream's example)."""
    return min(num_layers - 1, int(round(num_layers * float(share))))


def estimated_hours(train_cells, valid_cells, epochs):
    """Hours at the measured V2-316M rates: every epoch trains on the training cells and scores the validation cells."""
    return epochs * (train_cells / TRAIN_CELLS_PER_SECOND + valid_cells / EVAL_CELLS_PER_SECOND) / 3600


def check_runtime_budget(train_cells, valid_cells, epochs):
    """Refuse, before any model loads, a run that cannot finish inside the trainer's timeout (run_finetune lines 431-435 for
    the first check; the second one is new). 1. training cells x epochs, the built-in's own cap (~20 h of training).
    2. Training plus the per-epoch validation passes, which that cap leaves out: refused only above the 24 h timeout."""
    if train_cells * epochs > MAX_CELL_EPOCHS:
        raise scio.InputError(
            f"{train_cells:,} training cells x {epochs} epochs is more than {MAX_CELL_EPOCHS:,} "
            "(about 20 hours of training); lower the epochs or the maximum training cells."
        )
    hours = estimated_hours(train_cells, valid_cells, epochs)
    if hours > TRAINER_TIMEOUT_HOURS:
        raise scio.InputError(
            f"Training on {train_cells:,} cells and scoring {valid_cells:,} validation cells in each of {epochs} epochs "
            f"would take about {hours:.0f} hours, more than the {TRAINER_TIMEOUT_HOURS}-hour limit; lower the epochs, "
            "the maximum training cells or the validation share."
        )


def training_batch_size(requested, train_cells):
    """The requested batch size, shrunk for a small training set. Upstream's train_classifier sets
    logging_steps = round(cells / batch / 10), and Hugging Face refuses 0, so a set needs more
    than five batches."""
    return max(1, min(int(requested), train_cells // 6))


def check_labels(labels, column):
    present = labels.dropna().astype(str)
    present = present[present.str.strip() != ""]
    counts = present.value_counts()
    if len(counts) < 2:
        raise scio.InputError(f"The label column '{column}' needs at least 2 cell types; it has {len(counts)}.")
    if len(counts) > MAX_CLASSES:
        raise scio.InputError(f"The label column '{column}' has {len(counts)} cell types; the limit is {MAX_CLASSES}.")
    small = counts[counts < MIN_CELLS_PER_CLASS]
    if len(small):
        listed = ", ".join(f"{k} ({v})" for k, v in small.head(10).items())
        raise scio.InputError(
            f"Every cell type needs at least {MIN_CELLS_PER_CLASS} labelled cells to train and validate. "
            f"Too few: {listed}. Merge or remove those cell types."
        )
    return sorted(counts.index)


def _dataset(cells, idx, label_ids=None):
    from datasets import Dataset

    data = {"input_ids": [cells[i].tolist() for i in idx], "length": [len(cells[i]) for i in idx]}
    if label_ids is not None:
        data["label"] = [int(label_ids[i]) for i in idx]
    return Dataset.from_dict(data)


def classification_metrics(y_true, y_pred, classes):
    from sklearn.metrics import accuracy_score, f1_score

    labels = list(range(len(classes)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
    }


def read_classifier(model_dir):
    path = os.path.join(model_dir, CLASSIFIER_META)
    if not os.path.isfile(path) or not os.path.isfile(os.path.join(model_dir, "config.json")):
        raise scio.InputError("The selected model is not a Geneformer classifier; pick one trained with Geneformer fine-tuning.")
    with open(path) as fh:
        meta = json.load(fh)
    if meta.get("base_model") not in MODELS or not meta.get("classes"):
        raise scio.InputError("The selected Geneformer classifier is incomplete; train it again.")
    return meta



# ---------------------------------------------------------------------------------------------
# Rebuilt around the vendored pieces
# ---------------------------------------------------------------------------------------------

MAX_INPUT_BYTES_UPLOAD = 5 * 1024**3  # singlecell_inputs.SINGLECELL_MAX_INPUT_BYTES


# Formats that carry a cell table (obs) the cell types can be read from. A 10x .h5 matrix and a zipped MTX folder load with
# an obs of barcodes only (gf_io.load), so a training run on one always stops at "label column ... is not in obs".
TRAIN_EXTENSIONS = (".h5ad",)


def make_job(counts_path, gene_column=None, counts_layer=None, label_column=None, training=False):
    """The job record singlecell_io reads (sc_input/job.json in the built-in tool), from the file input and the shared
    column settings, with the checks singlecell_inputs.stage_singlecell_input made before the runner started.
    `training=True` (the training run; the predictor labels any format) also refuses the formats that cannot hold labels."""
    ext = os.path.splitext(str(counts_path).split("?", 1)[0])[1].lower()
    if ext not in scio.EXTENSION_FORMATS:
        raise scio.InputError(
            f"Unsupported file type {ext or '(none)'} for the count matrix. Upload an .h5ad file, "
            "a 10x .h5 matrix, or a zipped 10x MTX folder (.zip)."
        )
    if training and ext not in TRAIN_EXTENSIONS:
        raise scio.InputError(
            f"Training needs an .h5ad file: a {ext} count matrix has no cell table (obs), so there is no column of cell "
            "types to learn from. Put the cell types in the obs of an .h5ad file and upload that. "
            "(The trained model can still label a 10x .h5 or zipped MTX matrix.)"
        )
    if not os.path.exists(counts_path):
        raise scio.InputError("The count-matrix file could not be found; upload it again.")
    size = os.path.getsize(counts_path)
    if size == 0:
        raise scio.InputError("The count-matrix file is empty.")
    if size > MAX_INPUT_BYTES_UPLOAD:
        raise scio.InputError("The count-matrix file is larger than 5 GB.")

    def column(value, label):
        if value is None or not str(value).strip():
            return None
        value = str(value).strip()
        if len(value) > 128 or any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise scio.InputError(f"The {label} must be a plain column name of at most 128 characters.")
        return value

    return {
        "input_format": scio.EXTENSION_FORMATS[ext],
        "input_name": os.path.basename(str(counts_path)),
        "input_path": str(counts_path),
        "input_bytes": size,
        "gene_column": column(gene_column, "gene column"),
        "counts_layer": column(counts_layer, "counts layer"),
        "label_column": column(label_column, "label column"),
        "settings": {},
    }


@dataclass
class FinetuneData:
    """Everything run_finetune computed before it built the Classifier."""

    spec: dict
    cells: list
    stats: dict
    obs: Any
    label_column: str
    classes: list
    label_ids: np.ndarray
    train_idx: np.ndarray
    valid_idx: np.ndarray
    freeze: int
    batch_size: int
    training_args: dict = field(default_factory=dict)


def prepare_finetune(job, model_name, hp):
    """run_finetune lines 413-455: tokenise, check and split the labels, size the batch and freeze count, build the Trainer
    arguments. `hp` carries epochs, learningRate, batchSize, validationFraction, maxTrainingCells, frozenShare."""
    import torch

    spec = model_spec(model_name or DEFAULT_MODEL)
    label_column = job.get("label_column")
    if not label_column:
        raise scio.InputError("Choose the cell metadata column that holds the cell types to learn.")
    _original, cells, stats, obs = prepare(job, spec)
    labels = obs[label_column] if label_column in obs.columns else None
    if labels is None:
        raise scio.InputError(f"The label column '{label_column}' is not in the cell metadata (obs).")
    classes = check_labels(labels, label_column)
    class_index = {c: i for i, c in enumerate(classes)}
    label_ids = np.array([class_index.get(str(v), -1) if pd.notna(v) else -1 for v in labels.values])
    train_idx, valid_idx = split_labels(labels, hp["validationFraction"], hp["maxTrainingCells"])
    check_runtime_budget(len(train_idx), len(valid_idx), hp["epochs"])
    print(f"Training on {len(train_idx):,} cells, validating on {len(valid_idx):,}; {len(classes)} cell types", flush=True)

    with open(os.path.join(spec["path"], "config.json")) as fh:
        num_layers = json.load(fh)["num_hidden_layers"]
    freeze = frozen_layers(num_layers, hp.get("frozenShare", DEFAULT_FROZEN_SHARE))
    batch_size = training_batch_size(hp["batchSize"], len(train_idx))
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = {
        "num_train_epochs": hp["epochs"],
        "learning_rate": hp["learningRate"],
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "lr_scheduler_type": "linear",
        "warmup_ratio": 0.05,
        # Upstream's six-layer (V1) defaults add warmup_steps=500, which Hugging Face prefers over warmup_ratio; a short
        # V1 run would never leave warmup.
        "warmup_steps": 0,
        "seed": SEED,
        "group_by_length": True,
        "save_total_limit": 1,
        "report_to": "none",
        "bf16": use_bf16,
        "dataloader_num_workers": 2,
    }
    return FinetuneData(spec, cells, stats, obs, label_column, classes, label_ids, train_idx, valid_idx, freeze,
                        batch_size, training_args)


def classifier_meta(data):
    """tamarind_classifier.json: what geneformer-inference read to rebuild the classifier."""
    return {"classes": data.classes, "base_model": data.spec["name"], "model_version": data.spec["version"],
            "label_column": data.label_column, "freeze_layers": data.freeze}


def save_classifier(model, path, data):
    """One complete checkpoint: save_pretrained safetensors + tamarind_classifier.json (run_finetune lines 466-474)."""
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(str(path), safe_serialization=True)
    with open(os.path.join(path, CLASSIFIER_META), "w") as fh:
        json.dump(classifier_meta(data), fh, indent=2)


def train(data, work_dir, callbacks=None):
    """run_finetune lines 456-465: upstream's Classifier.train_classifier on the prepared tokens. `callbacks` is passed to
    the Trainer through the patched classifier (docker/classifier_callbacks.patch)."""
    from geneformer import Classifier

    cc = Classifier(classifier="cell", cell_state_dict={"state_key": "label", "states": "all"},
                    training_args=data.training_args, freeze_layers=data.freeze, num_crossval_splits=1,
                    forward_batch_size=FORWARD_BATCH[data.spec["name"]], model_version=data.spec["version"], nproc=4)
    train_dir = os.path.join(work_dir, "geneformer_training")
    shutil.rmtree(train_dir, ignore_errors=True)
    trainer = cc.train_classifier(data.spec["path"], len(data.classes),
                                  _dataset(data.cells, data.train_idx, data.label_ids),
                                  _dataset(data.cells, data.valid_idx, data.label_ids), train_dir, predict=False,
                                  callbacks=callbacks)
    return trainer, train_dir


def load_classifier(model_dir):
    """run_inference lines 518-528: the saved classifier, its meta and the base-model spec."""
    from transformers import BertForSequenceClassification

    meta = read_classifier(model_dir)
    spec = model_spec(meta["base_model"])
    model = _load(BertForSequenceClassification, model_dir)
    if model.config.num_labels != len(meta["classes"]):
        raise scio.InputError("The selected Geneformer classifier is incomplete; train it again.")
    return model, meta, spec


def classify(job, model, meta, spec, out_dir):
    """run_inference lines 529-535: tokenise the cells, score them, write the shared output files. Returns the summary."""
    original, cells, stats, _ = prepare(job, spec)
    t1 = time.time()
    embedding, probs = forward_cells(model, cells, _pad_id(spec["version"]), FORWARD_BATCH[spec["name"]],
                                     spec["special_tokens"], with_logits=True)
    stats.update({"checkpoint": spec["dir"], "precision": precision(), "classes": meta["classes"],
                  "trained_on": meta.get("label_column"),
                  "inference_seconds": round(time.time() - t1, 1), **_gpu_peak()})
    return scio.write_outputs(original, out_dir, TOOL, OUTPUT_KEY, embedding=embedding,
                              labels=np.array(meta["classes"], dtype=object)[probs.argmax(1)],
                              label_scores=probs.max(1), extra_summary=stats)
