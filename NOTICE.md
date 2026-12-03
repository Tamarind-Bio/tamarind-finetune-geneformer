# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository (`gf_io.py`, `gf_run.py` and the rest of the glue) are under the Apache License 2.0 (root `LICENSE`, the standard text with the appendix notice filled in for Tamarind Bio, Inc., 2026), chosen to match the licence Geneformer declares on its Hugging Face model card. That card has no licence file and there is no GitHub repository to copy a text from. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| Geneformer (ctheodoris/Geneformer on Hugging Face, rev 1f7fbae4) | Apache-2.0 (model card front matter) | https://huggingface.co/ctheodoris/Geneformer | the Hugging Face repository has no LICENSE file and there is no GitHub repository; Tamarind's records also say Apache-2.0 for code and weights |
| `gf_io.py`, `gf_run.py` | written by Tamarind | tamarind-utils |  |
