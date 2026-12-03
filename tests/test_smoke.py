"""CPU smoke: the REAL training path (h5ad read, gene mapping, rank-value tokenisation, the per-cell-type split, upstream's
Classifier.train_classifier with the Tamarind callbacks patch, tm_track hooks, save) and the REAL predictor (labels, scores,
UMAP, results.h5ad) on a synthetic count matrix, then the conformance checker.

What is real: the Geneformer code and the dictionaries (public Hugging Face revision 1f7fbae4, patched with
docker/classifier_callbacks.patch) and the smallest model, Geneformer-V1-10M (41 MB, 6 layers). What is synthetic: the count
matrix (built in code from the real gene vocabulary). The 104M / 316M models are not exercised.

Set GENEFORMER_HF_DIR to a directory that already holds the patched upstream snapshot; otherwise the test downloads about
50 MB from Hugging Face (and is skipped when that is unreachable).
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REVISION = "1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5"

pytest.importorskip("torch")
pytest.importorskip("anndata")
pytest.importorskip("scanpy")
pytest.importorskip("tamarind.finetune")


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_conformance", ROOT / "dev" / "check_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def gf_dir(tmp_path_factory) -> Path:
    existing = os.environ.get("GENEFORMER_HF_DIR")
    if existing and (Path(existing) / "geneformer" / "classifier.py").exists():
        return Path(existing)
    try:
        from huggingface_hub import snapshot_download

        target = tmp_path_factory.mktemp("geneformer_hf")
        snapshot_download(
            "ctheodoris/Geneformer", revision=REVISION, local_dir=str(target),
            allow_patterns=["geneformer/*", "geneformer/gene_dictionaries_30m/*", "geneformer/mtl/*",
                            "Geneformer-V1-10M/config.json", "Geneformer-V1-10M/model.safetensors"],
        )
    except Exception as exc:  # noqa: BLE001 - offline or blocked: the real snapshot is needed
        pytest.skip(f"no GENEFORMER_HF_DIR and the Hugging Face snapshot is unreachable: {exc}")
    done = subprocess.run(
        ["patch", "-p1", "--fuzz=0", "-i", str(ROOT / "docker" / "classifier_callbacks.patch")],
        cwd=target, capture_output=True, text=True, check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return target


@pytest.fixture(scope="session")
def counts_file(gf_dir, tmp_path_factory) -> Path:
    """Three synthetic cell types over 900 real Geneformer-V1 genes: each type over-expresses its own third of the genes."""
    import anndata
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp

    with open(gf_dir / "geneformer" / "gene_dictionaries_30m" / "token_dictionary_gc30M.pkl", "rb") as fh:
        genes = [g for g in pickle.load(fh) if str(g).startswith("ENS")][:900]
    rng = np.random.default_rng(0)
    n_per, kinds = 24, ["T_cell", "B_cell", "NK_cell"]
    rows = []
    for k in range(3):
        rate = np.full(len(genes), 0.4)
        rate[k * 300:(k + 1) * 300] = 6.0
        rows.append(rng.poisson(rate, size=(n_per, len(genes))))
    matrix = np.vstack(rows).astype(np.float32)
    obs = pd.DataFrame({"cell_type": np.repeat(kinds, n_per)}, index=[f"cell{i}" for i in range(3 * n_per)])
    adata = anndata.AnnData(X=sp.csr_matrix(matrix), obs=obs, var=pd.DataFrame(index=genes))
    path = tmp_path_factory.mktemp("counts") / "cells.h5ad"
    adata.write_h5ad(path)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch, gf_dir, counts_file):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", "")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("GENEFORMER_WEIGHTS", str(gf_dir))
    monkeypatch.setenv("geneformerModel", "V1-10M")
    monkeypatch.setenv("countsFile", str(counts_file))
    monkeypatch.setenv("labelColumn", "cell_type")
    monkeypatch.setenv("epochs", "2")
    monkeypatch.setenv("batchSize", "8")
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(gf_dir))
    import gf_run

    monkeypatch.setattr(gf_run, "WEIGHTS_DIR", str(gf_dir))

    # The only stub: the built-in tool trains with two DataLoader worker processes. On a sandboxed laptop torch's shared-memory
    # manager does not answer and the Trainer hangs, so the smoke trains in-process. Everything else is the real arguments.
    real_prepare = gf_run.prepare_finetune

    def prepare_without_workers(job, model_name, hp):
        data = real_prepare(job, model_name, hp)
        assert data.training_args["dataloader_num_workers"] == 2
        data.training_args["dataloader_num_workers"] = 0
        return data

    monkeypatch.setattr(gf_run, "prepare_finetune", prepare_without_workers)
    return tmp_path


def _registered(run_dir: Path) -> Path:
    checker = _load_checker()
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    pick = checker.chosen_checkpoint(records, ("val/macro_f1", "max"), run_dir)
    assert pick is not None, "no checkpoint would register"
    return Path(pick[0])


def test_training_and_serving_end_to_end(env, monkeypatch):
    import train

    train.main()
    run_dir = env / "run"

    out = subprocess.run(
        [sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "val/macro_f1:max",
         "--require-file", "tamarind_sidecar.json", "--require-file", "tamarind_classifier.json",
         "--require-file", "model.safetensors", "--require-file", "config.json", "--source", "train.py"],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {k for m in metrics for k in m}
    assert {"train/loss", "val/loss", "val/accuracy", "val/macro_f1"} <= names, sorted(names)
    assert any("final/val/macro_f1" in m for m in metrics), "no step-less final summary"
    assert not any(math.isnan(v) for m in metrics for v in m.values() if isinstance(v, float))
    datasets = [json.loads(line) for line in (run_dir / "datasets.jsonl").read_text().splitlines() if line.strip()]
    assert {d["role"] for d in datasets} == {"train", "validation"}

    registered = _registered(run_dir)
    meta = json.loads((registered / "tamarind_classifier.json").read_text())
    assert meta["classes"] == ["B_cell", "NK_cell", "T_cell"] and meta["base_model"] == "V1-10M"

    # serve it: the SDK's own prediction entry (what `python -m tamarind.finetune predict` calls)
    from tamarind.finetune import predict as sdk_predict

    shutil.rmtree(run_dir / "serve", ignore_errors=True)
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(env / "serve"))
    predictions = env / "serve" / "predictions.csv"
    sdk_predict.run(train.GeneformerClassifier, weights_dir=registered,
                    inputs={"countsFile": os.environ["countsFile"], "geneColumn": "", "countsLayer": ""}, out=predictions)
    with predictions.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 72
    assert {"cell_id", "umap_1", "umap_2", "geneformer_label", "geneformer_label_score"} <= set(rows[0])
    assert {r["geneformer_label"] for r in rows} <= {"B_cell", "NK_cell", "T_cell"}
    assert all(0.0 <= float(r["geneformer_label_score"]) <= 1.0 for r in rows)
    for name in ("results.h5ad", "embeddings.npy", "summary.json", "cells.csv"):
        assert (env / "serve" / name).exists(), name

    import anndata

    result = anndata.read_h5ad(env / "serve" / "results.h5ad")
    assert "X_geneformer" in result.obsm and "geneformer_label" in result.obs.columns


def test_training_inputs_are_checked_like_the_built_in(env):
    import gf_io
    import gf_run

    with pytest.raises(gf_io.InputError, match="Unsupported file type"):
        gf_run.make_job(str(env / "x.csv"))
    empty = env / "empty.h5ad"
    empty.write_bytes(b"")
    with pytest.raises(gf_io.InputError, match="empty"):
        gf_run.make_job(str(empty))
    import pandas as pd

    with pytest.raises(gf_io.InputError, match="at least 2 cell types"):
        gf_run.check_labels(pd.Series(["a"] * 10), "cell_type")
    with pytest.raises(gf_io.InputError, match="at least 5 labelled cells"):
        gf_run.check_labels(pd.Series(["a"] * 10 + ["b"] * 3), "cell_type")


def _tiny_10x_files(folder: Path) -> dict:
    """A 10x v3 feature-barcode .h5 and a zipped MTX folder of the same 4 genes x 3 cells, built in code."""
    import zipfile

    import h5py
    import numpy as np
    import scipy.io
    import scipy.sparse as sp

    genes = [b"ENSG00000000003", b"ENSG00000000005", b"ENSG00000000419", b"ENSG00000000457"]
    barcodes = ["AAAC-1", "AAAG-1", "AAAT-1"]
    counts = sp.csc_matrix(np.array([[1, 0, 2], [0, 3, 0], [4, 0, 5], [0, 6, 0]], dtype=np.int32))  # genes x cells, as 10x stores it
    h5_path = folder / "tenx.h5"
    with h5py.File(h5_path, "w") as fh:
        group = fh.create_group("matrix")
        group["barcodes"] = np.array([b.encode() for b in barcodes])
        group["data"], group["indices"], group["indptr"] = counts.data, counts.indices, counts.indptr
        group["shape"] = np.array(counts.shape)
        features = group.create_group("features")
        features["id"], features["name"] = np.array(genes), np.array(genes)
        features["feature_type"] = np.array([b"Gene Expression"] * 4)
        features["genome"] = np.array([b"GRCh38"] * 4)
    zip_path = folder / "tenx.zip"
    scipy.io.mmwrite(str(folder / "matrix.mtx"), counts)
    (folder / "barcodes.tsv").write_text("\n".join(barcodes) + "\n")
    (folder / "features.tsv").write_text("".join(f"{g.decode()}\t{g.decode()}\tGene Expression\n" for g in genes))
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name in ("matrix.mtx", "barcodes.tsv", "features.tsv"):
            zf.write(folder / name, name)
    return {"10x_h5": h5_path, "mtx_zip": zip_path}


def test_training_refuses_count_formats_that_cannot_hold_cell_types(env, monkeypatch):
    """A 10x .h5 and a zipped MTX folder load with an obs of barcodes only, so a training run on one can never find its label
    column. The form (config.json) and make_job(training=True) share one rule; the predictor still labels either format."""
    import gf_io
    import gf_run
    import train

    counts_h5ad = os.environ["countsFile"]
    files = _tiny_10x_files(env)
    for fmt, path in files.items():
        loaded = gf_io.load(str(path))  # the premise: these readers give no cell metadata at all
        assert loaded.n_obs == 3 and list(loaded.obs.columns) == [], fmt
        with pytest.raises(gf_io.InputError, match="Training needs an .h5ad file"):
            gf_run.make_job(str(path), label_column="cell_type", training=True)
        assert gf_run.make_job(str(path), label_column=None)["input_format"] == fmt  # the predictor's call
        monkeypatch.setenv("countsFile", str(path))
        with pytest.raises(SystemExit, match="Training needs an .h5ad file"):  # train.py passes training=True
            train.main()
    counts_input = next(i for i in json.loads((ROOT / "config.json").read_text())["inputs"] if i["name"] == "countsFile")
    assert {f".{e}" for e in counts_input["extension"]} <= set(gf_run.TRAIN_EXTENSIONS) == {".h5ad"}
    assert gf_run.make_job(counts_h5ad, label_column="cell_type", training=True)["input_format"] == "h5ad"


def test_split_is_per_cell_type_and_seeded():
    import numpy as np
    import pandas as pd

    import gf_run

    labels = pd.Series(["a"] * 30 + ["b"] * 10 + ["c"] * 6)
    train, valid = gf_run.split_labels(labels, 0.2, 100000)
    again = gf_run.split_labels(labels, 0.2, 100000)
    assert np.array_equal(train, again[0]) and np.array_equal(valid, again[1])
    assert set(labels.iloc[valid]) == {"a", "b", "c"} and set(labels.iloc[train]) == {"a", "b", "c"}
    assert len(set(train) & set(valid)) == 0 and len(train) + len(valid) == len(labels)
    capped, capped_valid = gf_run.split_labels(labels, 0.2, 20)
    assert len(capped) == 20 and set(labels.iloc[capped]) == {"a", "b", "c"}  # never drops a class
    # The README says `maxTrainingCells` does not change which cells are validated (only validationFraction does).
    assert np.array_equal(capped_valid, valid)


@pytest.mark.parametrize(
    "train, valid, epochs, accepted",
    [
        (100_000, 20_000, 3, True),  # the defaults at a large file
        (50_000, 12_500, 20, True),  # the built-in's cap exactly (1,000,000 cell-epochs), 0.2 validation: about 21 h
        (50_001, 12_500, 20, False),  # one cell over the built-in's training cap
        (1_000, 100, 20, True),  # a small run
        (50_000, 100_000, 20, False),  # 1,000,000 cell-epochs passed the old check; 2,000,000 validation passes need ~12 h more
        (100_000, 100_000, 10, False),  # training alone is ~20 h; scoring 100,000 cells x 10 epochs adds ~6 h
        (100_000, 60_000, 10, True),  # ~19.8 h + ~3.7 h = 23.5 h
    ],
)
def test_runtime_budget_counts_validation_passes(train, valid, epochs, accepted):
    """The Trainer scores every validation cell each epoch (forward only), so the pre-check counts those passes as well as the
    training cell-epochs; a run is refused only when the estimate passes the trainer's 24 h timeout (or, as in the built-in,
    the training cell-epochs pass 1,000,000)."""
    import gf_io
    import gf_run

    if accepted:
        gf_run.check_runtime_budget(train, valid, epochs)
        return
    with pytest.raises(gf_io.InputError, match="hours"):
        gf_run.check_runtime_budget(train, valid, epochs)


def test_prepare_finetune_applies_the_runtime_budget(env, monkeypatch):
    """The training path itself goes through check_runtime_budget: with the timeout shrunk below any real run, the tiny fixture
    is refused before a model loads (and with the real constants it is accepted)."""
    import gf_io
    import gf_run

    job = gf_run.make_job(os.environ["countsFile"], label_column="cell_type", training=True)
    hp = {"epochs": 2, "learningRate": 5e-5, "batchSize": 8, "validationFraction": 0.2, "maxTrainingCells": 100000,
          "frozenShare": 0.33}
    assert gf_run.prepare_finetune(job, "V1-10M", hp).train_idx.size > 0
    monkeypatch.setattr(gf_run, "TRAINER_TIMEOUT_HOURS", 1e-6)
    with pytest.raises(gf_io.InputError, match="hours"):
        gf_run.prepare_finetune(job, "V1-10M", hp)
