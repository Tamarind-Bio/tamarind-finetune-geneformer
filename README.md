# Geneformer Cell Type Classifier (finetune)

Finetune Geneformer on your own labelled human single-cell RNA-seq data on Tamarind, watch the loss and F1 curves live,
compare runs in Experiments, and use the trained model to label the cells of a new count matrix. Open source; fork it to
change the training.

## What it trains

A cell-type classifier on top of a pretrained Geneformer (a BERT-style model over rank-value-encoded cells), using
upstream's `Classifier.train_classifier`. Choose the base model: `V2-316M` (default, largest), `V2-104M`, `V2-104M_CLcancer`
(further trained on tumour cells) or `V1-10M` (the original small model).

**Input.** `countsFile`: human single-cell counts as an `.h5ad` file whose cell table holds the cell types; up to 5 GB and
200,000 cells. (A 10x `.h5` matrix or a zipped 10x folder has no cell table, so training cannot use one; the predictor below
still labels either.) `labelColumn`: the column of the cell table (`obs`) that holds each
cell's type; cells without a value are left out, and every cell type needs at least 5 cells (at most 500 types).
`geneColumn` (optional): the gene-table (`var`) column of Ensembl IDs or symbols, else the gene names are used.
`countsLayer` (optional): the layer with raw counts, else `X`, then `layers["counts"]`, then `.raw`. At least 500 genes must map
onto the model's vocabulary.

## Settings

Hyperparameters (also sweep axes):

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `epochs` | int, 1 to 20 | 3 | passes over the training cells; training cells x epochs must be at most 1,000,000 (about 20 h), and training plus scoring the validation cells every epoch must fit 24 h at the measured rates (see Differences) |
| `learningRate` | float, 1e-6 to 1e-3 | 5e-5 | learning rate (linear decay, 5% warmup) |
| `batchSize` | int, 1 to 64 | 12 | cells per step (shrunk for a very small training set) |
| `validationFraction` | float, 0.05 to 0.5 | 0.2 | share of each cell type held out for validation |
| `maxTrainingCells` | int, 1,000 to 200,000 | 100,000 | when more training cells remain after the validation split, they are sampled down to this, in proportion to each type's share (at least one cell of every type) |
| `frozenShare` | float, 0 to 0.9 | 0.33 | share of the lowest layers kept frozen |

**`validationFraction` chooses which cells are validated** (the split uses a fixed seed), so runs that differ in it are
scored on different cells and their scores are not comparable. Do not use it as a sweep axis. `maxTrainingCells` only thins
the training cells: the validation cells are drawn first and do not change with it, so it can be swept.

**The `maxTrainingCells` sample keeps the data's imbalance.** The cap keeps each type's share, so a 9,000 / 1,000 split capped
at 5,000 trains on 4,500 / 500 cells, not on all 1,000 of the rarer type. The built-in tool does exactly this (its form
text says "evenly across cell types", which its code does not do); this port keeps it.

Inputs (not hyperparameters): `geneformerModel`, `countsFile`, `labelColumn`, `geneColumn`, `countsLayer`. Fixed as in the built-in tool:
seed 42, weight decay 0.001, bf16 when the GPU has it, warmup 5%.

## What it reports

* Live, about 10 times per epoch: `train/loss`, `train/lr`, `train/grad_norm`, `epoch`.
* Every epoch, on the validation split: `val/loss`, `val/accuracy`, `val/macro_f1` (**the objective, max**).
* Checkpoints: the best epoch by `val/macro_f1`, registered as the model (complete: weights, `config.json`,
  `tamarind_classifier.json` with the class order and base model, `tamarind_sidecar.json`).
* Final: the best epoch's validation metrics, logged again at its step and as `final/*`.
* Datasets: train and validation fingerprints keyed on `cell_id` and the label.

**No test split.** The validation split picks the epoch and also reports the score, so the numbers are optimistic.

## Serving the model

`@tm.predictor` (L40S, 48Gi), models trained by this tool only. Inputs: `countsFile`, `geneColumn`, `countsLayer`. One row per
cell in `predictions.csv`: `cell_id`, `umap_1`, `umap_2`, `geneformer_label`, `geneformer_label_score` (the model's
softmax confidence). A cell with no gene the model knows is dropped (as in the built-in tool), so rows can be fewer than the
file's cells; `umap_*` are empty for files of 15 cells or fewer. Written beside it in the run's output directory:
`results.h5ad` (your cells with every gene, the Geneformer embedding in `obsm["X_geneformer"]`, `X_umap`, the label and its
score), `embeddings.npy`, `cells.csv` and `summary.json`. These extra files are written but **not declared as typed outputs**
(see below).

## Differences from the built-in Tamarind tool

* **Renamed input.** `model` is `geneformerModel` here: the platform reads a submit that sets `model` (or `modelId`,
  `baseModel`, `trainingJob`, `task`) as attaching a finetuned model, so a tool with a predictor cannot use those names.
* **Training takes `.h5ad` only.** The built-in form also offered a 10x `.h5` and a zipped 10x folder, but those load with a
  cell table of barcodes only, so a training run on one always stopped at "label column ... is not in obs" after the upload.
  The form here takes `.h5ad` and the run refuses anything else up front, with a message saying why. The predictor still
  takes all three.
* **A stricter run-length check.** The built-in refuses a run when training cells x epochs passes 1,000,000 (about 20 h at
  its measured 14 cells/s for V2-316M); that check is kept as it was. It does not count the validation cells, which the
  Trainer also scores every epoch (about 45 cells/s forward on the same GPU), so a run could pass it and still time out.
  Here a run is also refused when `epochs x (training cells / 14 + validation cells / 45)` passes 24 h, with a message naming
  the hours. The rates are V2-316M's, the slowest model, so for a smaller model the check can refuse a run that would have
  finished in time.
* **Best epoch by macro-F1 ships.** The built-in kept the epoch with the lowest validation loss (`load_best_model_at_end`);
  the platform registers the best checkpoint by the objective, which is `val/macro_f1` here. The two epochs can differ.
* **The training job no longer scores every cell.** The built-in finished by labelling the whole file and writing
  `results.h5ad`, `cells.csv`, `embeddings.npy`, `summary.json` and the viewer store; run the predictor for those. The final
  `metrics.json` (accuracy, macro and weighted F1 of the saved model) is replaced by the per-epoch validation metrics (no
  weighted F1).
* **No job-page viewer.** The viewer store (`results.zarr.zip`) is not written, and the viewer is keyed on the built-in job type.
* **Trainer callbacks.** Upstream's `train_classifier` builds its own `Trainer` and takes no callbacks;
  `docker/classifier_callbacks.patch` adds a `callbacks=None` argument (4 lines). Applied at image build to the pinned upstream
  revision.
* **Public sources.** The built-in image baked weights from a private mirror of the same Hugging Face revision; here they come
  from the public repository at that revision with sha256 checks. Base image `python:3.11-slim` with the built-in image's
  pins (torch 2.5.1 cu124, transformers 4.46.0, datasets 3.1.0, accelerate 1.1.1, peft 0.13.2).
* **Predictor output files are undeclared.** The SDK's decorator declares `predictions.csv` only, and a hand-written
  `producedOutputs` block cannot coexist with decorators (the build refuses a block that differs from them), so
  `results.h5ad` and the other files are written to the output directory without being declared.
* Not carried over: the `embed` mode (embeddings with no classifier) stays on the built-in tool.

## Upstream and licences

* Code and weights: [ctheodoris/Geneformer](https://huggingface.co/ctheodoris/Geneformer) on Hugging Face, revision
  `1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5`. Its model card declares `license: apache-2.0` (the card front matter; the
  repository has no LICENSE file and the GitHub licence API has no repository to ask). Tamarind's own tool records say
  Apache-2.0 for the code and the weights. The card is the only primary source found.
* `gf_io.py` and `gf_run.py` are vendored from Tamarind's single-cell runner; `docker/classifier_callbacks.patch` modifies
  upstream's `classifier.py` (Apache-2.0 per the card).
* `transformers`, `peft`, `anndata`, `scanpy`, `torch`: Apache-2.0 / BSD.

## Develop locally (CPU, no Docker)

The smoke test uses the real Geneformer code, dictionaries and the Geneformer-V1-10M model (41 MB) from the public
revision on a synthetic count matrix built in code. Set `GENEFORMER_HF_DIR` to an already patched snapshot to avoid the
download.

```bash
python -m pytest tests -q
python dev/check_conformance.py tamarind_run --objective val/macro_f1:max --require-file tamarind_sidecar.json --source train.py
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
