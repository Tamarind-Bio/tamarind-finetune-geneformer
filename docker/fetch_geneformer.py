"""Build-time: fetch the Geneformer package, gene dictionaries and the four checkpoints from the public Hugging Face repository
at a pinned revision, verify their sha256, and apply the Tamarind patch to the classifier.

The built-in image mirrors the same revision (1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5) from a private bucket and checks it
against a checksum list; here the download is the public repository itself and the checksums are the ones the Hub reports for
its LFS objects (checked against the files after download).
"""

import hashlib
import os
import subprocess
import sys

from huggingface_hub import snapshot_download

REPO = "ctheodoris/Geneformer"
REVISION = "1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5"
TARGET = os.environ.get("GENEFORMER_WEIGHTS", "/opt/geneformer-hf")
PATCH = sys.argv[1]

SHA256 = {
    "Geneformer-V1-10M/model.safetensors": "a5e33a757431643b3697de7ef6127950cdc49e06e58d4266b3a3ab191b683f14",
    "Geneformer-V2-104M/model.safetensors": "fff5cba29ddd8792991fa77b4872246fbe548a178cebda3775cdc72b67780e7f",
    "Geneformer-V2-104M_CLcancer/model.safetensors": "827738139bfed4bafa9d1f3df7c6146da2e3b85f7225076adc32c6eda0ba4357",
    "Geneformer-V2-316M/model.safetensors": "965ceccea81953d362081ef3843560a0e4fef88d396c28017881f1e94b1246f3",
    "geneformer/ensembl_mapping_dict_gc104M.pkl": "0819bcbd869cfa14279449b037eb9ed1d09a91310e77bd1a19d927465030e95c",
    "geneformer/gene_median_dictionary_gc104M.pkl": "a51c53f6a771d64508dfaf61529df70e394c53bd20856926117ae5d641a24bf5",
    "geneformer/gene_name_id_dict_gc104M.pkl": "fabfa0c2f49c598c59ae432a32c3499a5908c033756c663b5e0cddf58deea8e1",
    "geneformer/token_dictionary_gc104M.pkl": "67c445f4385127adfc48dcc072320cd65d6822829bf27dd38070e6e787bc597f",
    "geneformer/gene_dictionaries_30m/ensembl_mapping_dict_gc30M.pkl": "eac0fb0b3007267871b6305ac0003ceba19d4f28d85686cb9067ecf142787869",
    "geneformer/gene_dictionaries_30m/gene_median_dictionary_gc30M.pkl": "b3b589bb5ec75040d05fc44dd6bf0184cf87f3c362cf158d196a6ed3b7fe5f39",
    "geneformer/gene_dictionaries_30m/gene_name_id_dict_gc30M.pkl": "55e67962e79c0039a6c32d43c5c99f38e51964bbcfa32f736150ee1e285c438c",
    "geneformer/gene_dictionaries_30m/token_dictionary_gc30M.pkl": "ab9dc40973fa5224d77b793e2fd114cacf3d08423ed9c4c49caf0ba9c7f218f1",
}
MODELS = ("Geneformer-V1-10M", "Geneformer-V2-104M", "Geneformer-V2-104M_CLcancer", "Geneformer-V2-316M")

patterns = ["geneformer/*", "geneformer/gene_dictionaries_30m/*"]
for model in MODELS:
    patterns += [f"{model}/config.json", f"{model}/generation_config.json", f"{model}/model.safetensors"]
snapshot_download(REPO, revision=REVISION, local_dir=TARGET, allow_patterns=patterns)

for name, expected in SHA256.items():
    digest = hashlib.sha256()
    with open(os.path.join(TARGET, name), "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == expected, f"{name}: sha256 {digest.hexdigest()} != {expected}"
    print("sha256 ok", name)

# Trainer callbacks: upstream's train_classifier builds its own Trainer and takes no callbacks argument.
subprocess.run(["patch", "-p1", "--fuzz=0", "-i", PATCH], cwd=TARGET, check=True)
print("classifier patched")
