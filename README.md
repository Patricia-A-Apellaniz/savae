<div align="center">

# SAVAE

**Probabilistic deep survival analysis**

[![Paper](https://img.shields.io/badge/Paper-2024-24476e)](https://doi.org/10.1038/s41598-024-76047-z) [![Python](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="docs/overview.svg" alt="SAVAE: conceptual workflow of the published method" width="100%">

[Paper](https://doi.org/10.1038/s41598-024-76047-z) - [Getting started](#getting-started) - [Data and reproducibility](#data-and-reproducibility) - [Citation](#citation)

</div>

## Overview

A variational autoencoder for right-censored time-to-event data, with a survival-specific evidence lower bound and probabilistic modeling of covariates and event times. SAVAE is evaluated against CoxPH, DeepSurv and DeepHit using concordance and integrated Brier score.

### What's included

- SAVAE and baseline training scripts using PyCox.
- Preprocessed benchmark datasets, pretrained models and saved results as documented in the project.
- Scripts to evaluate concordance, integrated Brier score and comparison tables.

## Getting started

The original/current documented Python environment is **3.8**. The original documentation targets Ubuntu/Linux.

```bash
git clone https://github.com/Patricia-A-Apellaniz/savae.git
cd savae
python -m venv .venv
source .venv/bin/activate  # Linux/macOS; on Windows use .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

The supplied requirements specify versions or compatible version ranges for the main packages, rather than a fully locked environment. The original documentation specifies Python 3.8; check compatibility before selecting a newer interpreter. The complete experiment workflow has not been rerun in the audit.

## Running the experiments

Review the experiment configuration in `utils.py`. Prepared data are included according to the original repository documentation; preprocessing can be run with:

```bash
python data_preprocessing/main_data_preprocessing.py
```

Train/evaluate and display the comparison:

```bash
python survival_analysis/main_savae.py
python survival_analysis/main_sota.py
python survival_analysis/results_display.py
```

The comparison script expects saved results for SAVAE and the selected baselines. Existing model artifacts and results are documented in the repository.

## Data and reproducibility

Nine benchmarks: WHAS, SUPPORT, GBSG, FLCHAIN, NWTCO, METABRIC, PBC, STD and PNEUMON. The dataset sources and processing are described in the published article and `data_preprocessing/`. Some survival datasets are available via [PyCox](https://github.com/havakv/pycox); refer to the original dataset references for the others.

- Cite the original data providers as well as the publication. Public availability is not a blanket right to redistribute data or pretrained artifacts.
- Dataset-specific licenses, consent conditions and access restrictions remain applicable. The repository software license does not override them.
- Keep experiment configurations, random seeds, package versions and the Git commit used for a run (e.g. `git rev-parse HEAD`). Save the installed environment with `python -m pip freeze` after confirming the scripts work.
- No paper-specific Git tag or archival software DOI has been established by this documentation update; cite the publication DOI and record the precise Git commit used. Existing saved models and results are provided where available. Treat regeneration and comparison against the published results as separate verification steps.

Read the [open-access full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11490530/) or the [preprint](https://arxiv.org/abs/2312.14651).

## Citation

Patricia A. Apellániz, Juan Parras, Santiago Zazo (2024). *Leveraging the variational Bayes autoencoder for survival analysis.* Scientific Reports, 14(1), 24567. [DOI: 10.1038/s41598-024-76047-z](https://doi.org/10.1038/s41598-024-76047-z).

```bibtex
@article{apellaniz2024savae,
  title = {Leveraging the variational Bayes autoencoder for survival analysis},
  author = {Apellániz, Patricia A. and Parras, Juan and Zazo, Santiago},
  journal = {Scientific Reports},
  year = {2024},
  volume = {14},
  number = {1},
  pages = {24567},
  doi = {10.1038/s41598-024-76047-z}
}
```

Machine-readable citation metadata: [CITATION.cff](CITATION.cff).

## License

The original software is distributed under the [MIT License](LICENSE). Third-party code, datasets and model artifacts remain subject to their own terms; see the data and reproducibility section.

## Contact

Patricia A. Apellániz - [Research website](https://patricia-a-apellaniz.github.io/) - [patricia.alonsod@upm.es](mailto:patricia.alonsod@upm.es)


## Technical checks

A CPU smoke test passed during the 23 December 2026 audit in a shared Python 3.8 environment (forward, censored survival loss and backpropagation). It uses generated fixtures, not the paper's datasets, and does not reproduce the published tables or verify the complete experiment protocol. The constraints file records observed package versions, not the original experimental environment or a complete dependency lock. To attempt the same check in a clean environment (Linux, with [uv](https://docs.astral.sh/uv/)):

```bash
uv venv --python 3.8 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -r requirements.txt -c constraints-audit.txt
.venv/bin/python scripts/smoke_test.py
```

The standalone clean-environment installation has not yet been verified for this repository. Historical configurations, data and results remain unchanged.
