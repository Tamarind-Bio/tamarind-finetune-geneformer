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
