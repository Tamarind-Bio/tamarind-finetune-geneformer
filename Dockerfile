# Geneformer finetuning image. PUBLIC base only; every dependency and weight is fetched at build time (the runtime has no
# network) from a public URL at a pinned revision. Not built from this repo by hand: the platform builds it.
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive

# patch: applies the classifier patch. build-essential: tdigest (an upstream requirement) builds from source.
RUN apt-get update \
    && apt-get install -y --no-install-recommends patch build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# torch 2.5.1 with CUDA 12.4 wheels, as the built-in Geneformer image.
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Upstream's requirements.txt (transformers==4.46, ray, optuna, loompy, ...) with the built-in image's version bounds, which
# pin a stack contemporary with transformers 4.46 (newer accelerate/datasets are untested against this Trainer; pandas 3's
# Arrow strings are unwritable by this anndata). The unbounded packages are pinned to the versions the smoke test in tests/
# resolved. pyarrow 18.1.0: the latest pyarrow wants NumPy 2 on some pins and breaks `import datasets` on others.
RUN pip install \
      transformers==4.46.0 datasets==3.1.0 accelerate==1.1.1 peft==0.13.2 \
      "anndata>=0.10,<0.12" "scanpy>=1.10,<1.12" "numpy<2.2" "pandas<3" "scipy<1.15" "scikit-learn<1.7" \
      pynndescent==0.6.0 pyarrow==18.1.0 \
      "bitsandbytes>=0.45.5" hyperopt==0.3.0 loompy==3.0.8 matplotlib==3.11.2 optuna==5.1.0 optuna-integration==5.1.0 \
      packaging pytz ray==2.60.1 seaborn==0.13.2 "setuptools>=65.6" statsmodels==0.15.0 tdigest==0.5.2.2 \
      tensorboard==2.21.0 tqdm

# The SDK from a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
RUN pip install https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz

# The upstream `geneformer` package, the gene dictionaries and the four checkpoints, all from the public Hugging Face repository
# ctheodoris/Geneformer at revision 1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5 (sha256-checked), outside /app. The classifier is
# patched to accept Trainer callbacks. About 2.2 GB.
ENV GENEFORMER_WEIGHTS=/opt/geneformer-hf
COPY docker/fetch_geneformer.py docker/classifier_callbacks.patch /tmp/gf/
RUN python /tmp/gf/fetch_geneformer.py /tmp/gf/classifier_callbacks.patch && rm -rf /tmp/gf

# Build-time gate (no GPU needed): the package imports and the classifier takes callbacks.
ENV PYTHONPATH=/opt/geneformer-hf
RUN python -c "\
import inspect; \
from geneformer import Classifier; \
assert 'callbacks' in inspect.signature(Classifier.train_classifier).parameters; \
import anndata, scanpy, transformers; \
print('geneformer image gate OK', transformers.__version__)"

# Nothing is fetched from the Hub at run time.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba

WORKDIR /app
COPY . /app
