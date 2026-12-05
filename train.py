"""Geneformer cell-type classifier finetuning on Tamarind.

Port of the built-in geneformer-finetune and the model-serving half of geneformer-inference (tamarind-utils @
902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/run_geneformer.py, run_scripts/singlecell_io.py,
singlecell_inputs.py, get_inputs.py), reporting through tm_track. Tokenisation, the split and the forward passes live in
gf_run.py and gf_io.py (vendored); training is upstream's `Classifier.train_classifier`, patched to accept Trainer
callbacks (docker/classifier_callbacks.patch). This file holds the decorators (the platform reads them without importing the
file, so every argument is a literal) and the hooks.

`python train.py` trains; with TAMARIND_MODE=predict the SDK serves the @tm.predictor class below instead.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import tamarind as tm

import tm_track


@tm.training_run(
    gpu="L40S",
    memory="48Gi",
    cpu=4,
    timeout_hours=24,
    hyperparameters={
        "epochs": tm.Int(3, 1, 20),
        "learningRate": tm.Float(5e-5, 1e-6, 1e-3),
        "batchSize": tm.Int(12, 1, 64),
        "validationFraction": tm.Float(0.2, 0.05, 0.5),
        "maxTrainingCells": tm.Int(100000, 1000, 200000),
        "frozenShare": tm.Float(0.33, 0.0, 0.9),
    },
    objective=("val/macro_f1", "max"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/macro_f1"},
        {"type": "curve", "metric": "val/accuracy"},
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "distribution", "metric": "val/macro_f1"},
        {"type": "scatter", "metric": "val/macro_f1", "x": "learningRate"},
    ],
)
def main():
    import numpy as np
    import pandas as pd

    import gf_io
    import gf_run

    hp = dict(tm.hyperparameters())
    try:
        job = gf_run.make_job(
            _input_path("countsFile"), _setting("geneColumn"), _setting("countsLayer"), _setting("labelColumn"),
            training=True,
        )
        work = Path(os.environ.get("TMPDIR") or "/tmp") / "gf_work"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        data = gf_run.prepare_finetune(job, _setting("geneformerModel", gf_run.DEFAULT_MODEL), hp)
    except gf_io.InputError as exc:
        # An input the customer can fix: the message alone (the built-in printed an internal marker and exited 2).
        raise SystemExit(str(exc)) from exc

    # The checkpoint this run finetuned, spelled as the public Hugging Face repository the image bakes it from does
    # (docker/fetch_geneformer.py), not as the form labels it.
    tm.base_model(f"ctheodoris/Geneformer/{data.spec['dir']}")

    # `validationFraction` decides WHICH cells are validated (the split is seeded with a constant), so runs that differ in it
    # report different validation sets; `maxTrainingCells` only thins the training cells, after the validation cells are
    # drawn. The cell ids make the fingerprints identify cells: a DataFrame's index is not part of the fingerprint.
    def rows(idx):
        return pd.DataFrame({"cell_id": data.obs.index.astype(str)[idx], "label": np.array(data.classes)[data.label_ids[idx]]})

    tm_track.log_dataset_safe(rows(data.train_idx), role="train", key=["cell_id", "label"])
    tm_track.log_dataset_safe(rows(data.valid_idx), role="validation", key=["cell_id", "label"])

    def save_fn(model, tokenizer, path: Path) -> None:
        gf_run.save_classifier(model, path, data)

    sidecar = {"tool": "geneformer-finetune", "format": 1, **gf_run.classifier_meta(data), "hyperparameters": hp}
    callback = tm_track.hf_callback(objective=("val/macro_f1", "max"), save_fn=save_fn, sidecar=sidecar)
    trainer, train_dir = gf_run.train(data, str(work), callbacks=[callback])

    # No test split exists: the validation split reports the score and (through the platform's best-epoch rule) picks the
    # model. The best epoch's validation metrics are logged again at its step so the registered model carries them, and as a
    # step-less summary. The built-in also scored every cell and wrote the per-cell output files; run the predictor on the
    # data for that.
    best_step, best_metrics = _best_evaluation(trainer.state.log_history)
    tm_track.log_final(best_metrics, best_step=best_step)
    shutil.rmtree(train_dir, ignore_errors=True)


@tm.predictor(
    gpu="L40S",
    memory="48Gi",
    inputs=[
        {
            "name": "countsFile",
            "type": "file",
            "extension": ["h5ad", "h5", "zip"],
            "required": True,
            "displayName": "Count Matrix",
            "descr": "Single-cell RNA-seq counts from human cells: an .h5ad file, a 10x .h5 file, or a zipped 10x folder (matrix, barcodes and features files). Up to 5 GB and 200,000 cells.",
        },
        {
            "name": "geneColumn",
            "type": "text",
            "displayName": "Gene ID Column",
            "descr": "Name of the column in the gene table (var) that holds Ensembl IDs or gene symbols. Leave blank to use the gene names.",
        },
        {
            "name": "countsLayer",
            "type": "text",
            "displayName": "Counts Layer",
            "descr": "Name of the layer that holds raw counts. Leave blank to look in X, then in a layer named counts, then in .raw.",
        },
    ],
    outputs={
        "cell_id": "string",
        "umap_1": "number",
        "umap_2": "number",
        "geneformer_label": "string",
        "geneformer_label_score": "number",
    },
)
class GeneformerClassifier:
    """Labels every cell of a count matrix with the cell type the model trained by this tool predicts, and its confidence.
    `predictions.csv` is the per-cell table; results.h5ad (cells, embedding, UMAP, labels), embeddings.npy and summary.json
    are written beside it."""

    def load(self, artifact_dir):
        import gf_run

        self._gf = gf_run
        self._model, self._meta, self._spec = gf_run.load_classifier(artifact_dir)

    def predict(self, inputs):
        import pandas as pd

        import gf_io

        def value(name):
            raw = inputs.get(name)
            if raw is None or raw == "":
                raw = os.environ.get(name)
            return None if raw is None or raw == "" else raw

        out_dir = Path(tm.run_dir())
        try:
            job = self._gf.make_job(_resolve_path(value("countsFile") or ""), value("geneColumn"), value("countsLayer"))
            self._gf.classify(job, self._model, self._meta, self._spec, str(out_dir))
        except gf_io.InputError as exc:
            raise ValueError(str(exc)) from exc
        table = pd.read_csv(out_dir / "cells.csv", dtype={"cell_id": str})
        # umap_1 / umap_2 are absent for a file of 15 cells or fewer (the built-in wrote no UMAP then); the declared
        # columns are still present, empty.
        for column in ("umap_1", "umap_2"):
            if column not in table.columns:
                table[column] = None
        table = table.astype(object).where(table.notna(), None)
        return table.to_dict("records")


def _best_evaluation(log_history):
    """(step, val/* metrics) of the evaluation with the highest finite `eval_macro_f1`, as the tracker picked it (the first
    one wins a tie); (None, {}) when no evaluation had one."""
    import math

    best_step, best, best_value = None, {}, None
    for entry in log_history:
        value = entry.get("eval_macro_f1")
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        if best_value is None or value > best_value:
            best_value, best_step = value, int(entry.get("step", 0))
            best = {f"val/{k[5:]}": v for k, v in entry.items() if k.startswith("eval_") and k[5:] not in _HF_EVAL_SKIP}
    return best_step, best


_HF_EVAL_SKIP = {"runtime", "samples_per_second", "steps_per_second", "model_preparation_time"}


def _setting(name: str, default: str | None = None) -> str | None:
    """A scalar input: an environment variable of the same name (unset or empty -> default)."""
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _resolve_path(value: str) -> str:
    """A file input arrives as a path; if it is relative and missing, look for it under /app/inputs."""
    if not value:
        raise ValueError("no input file was provided")
    path = Path(value)
    if not path.exists() and not path.is_absolute() and (Path("/app/inputs") / value).exists():
        return str(Path("/app/inputs") / value)
    return str(path)


def _input_path(name: str) -> str:
    return _resolve_path(os.environ.get(name, ""))


if __name__ == "__main__":
    main()
