# VirtualPNN

Code and trained weights for:

> Natarajan V, Shukla T, Palisoul S, Sadanandappa M, Lin C-C, Zanazzi G, Hong J, Hassanpour S.
> Inferring perineuronal nets from H&E-stained human brain: same-section evaluation of unpaired
> virtual staining and a supervised classifier. *Acta Neuropathologica Communications* (in revision).

## Overview

VirtualPNN is an unpaired image-translation model that generates aggrecan-like perineuronal net
(PNN) staining from hematoxylin and eosin (H&E)-stained sections of human brain. It is built on
[AI-FFPE](https://github.com/DeepMIALab/AI-FFPE), a variant of
[Contrastive Unpaired Translation](https://github.com/taesungp/contrastive-unpaired-translation)
(CUT), and adds a VGG16 perceptual loss and an anti-vessel loss. The paper calls the full model
VirtualPNN-P+AV.

**Intended use.** The weights are for virtual-staining research, not PNN detection or
quantification. In the paper, VirtualPNN was closer in distribution to real aggrecan staining and
stained blood vessels less than the comparators, but no unpaired model reliably placed staining at
the neurons that carried PNNs. The models were trained on tissue from one institution.

## Contents

| Path | Content |
|---|---|
| `infer.py` | Applies the released generators to H&E image files |
| `train.py`, `test.py` | Training, and inference on the cross-validation splits |
| `models/`, `data/`, `options/`, `util/` | Model and losses, data loaders, option parsers, utilities |
| `scripts/` | Training and test commands of the 25 core-split runs of the paper (five models, five folds), and the options each run recorded at launch (`scripts/train_opt/`) |
| `reference_classifier/` | Supervised per-cell classifier of the paper: code, fitted weights, folds and out-of-fold scores ([details](reference_classifier/README.md)) |
| `WEIGHTS_MANIFEST.csv`, `fetch_weights.sh` | SHA-256 checksums of the released weights, and the download script |
| `docs/` | [Training](docs/TRAINING.md) and [inference](docs/INFERENCE.md) details |
| `tests/` | Unit tests, and a check against the released weights |

The trained generators of the 25 runs are in release
[v1.0](https://github.com/hong-lab-dartmouth/VirtualPNN/releases/tag/v1.0), and the classifier is
in release [v1.1](https://github.com/hong-lab-dartmouth/VirtualPNN/releases/tag/v1.1).

## Requirements and installation

Linux, Python 3.8 or newer and PyTorch 1.7 or newer. Training needs a CUDA GPU, and inference also
runs on a CPU. Tested with Python 3.10 and 3.12 and PyTorch 2.1.

```bash
git clone https://github.com/hong-lab-dartmouth/VirtualPNN.git
cd VirtualPNN
conda env create -f environment.yml && conda activate virtualpnn
```

Alternatively, install a PyTorch build that matches your CUDA driver and run
`pip install -r requirements.txt`.

## Trained weights

```bash
./fetch_weights.sh
```

The script downloads `VirtualPNN_weights_v1.0.zip` (1.4 GB), verifies the archive and every file in
it against `WEIGHTS_MANIFEST.csv`, and writes `weights/<run name>/latest_net_G.pth`.

| Model in the paper | Run name |
|---|---|
| VirtualPNN-P+AV | `VirtualPNN_AV6_Fold{k}` |
| VirtualPNN-P | `VirtualPNN_noAV_Fold{k}` |
| CUT, CycleGAN, AI-FFPE | `CUT_Fold{k}`, `CycleGAN_Fold{k}`, `AIFFPE_Fold{k}` |

The archive also holds the pretrained AI-FFPE base weights, which are needed only for retraining.

## Usage

```bash
python infer.py --input my_images/ --output predictions/
```

`--input` is an image file or a directory. By default the five folds of VirtualPNN-P+AV are
averaged, and one PNG is written per input at the size of the input. `--run-name` selects another
released model, `--folds` a subset of folds, and `--device` the GPU or CPU. Output intensities are
not calibrated to stain concentration.

## Reproducing the paper

[docs/TRAINING.md](docs/TRAINING.md) gives the settings of each model and
[docs/INFERENCE.md](docs/INFERENCE.md) the test commands. Training is
stochastic, so retraining reproduces the method and not the released weights.
`reference_classifier/scores.csv` reproduces the classifier's AUROC.

```bash
python -m pytest tests/                                                   # no weights, data or GPU needed
VPNN_TEST_WEIGHTS=weights python -m pytest tests/test_weights_smoke.py    # with the fetched weights
```

## Data and materials availability

- De-identified tissue images, labels, registrations and model outputs are available from the
  corresponding authors on reasonable request, subject to institutional approval.
- The checkpoints, training options and fold assignments of the 50 patient-grouped runs of the
  paper, and the analysis scripts, are available from the corresponding authors on request.
- Ivy Glioblastoma Atlas Project data are available from the Allen Institute.

## License and citation

Code is released under the BSD 3-Clause license ([LICENSE](LICENSE)) and the trained weights under
CC BY 4.0. The code is derived from AI-FFPE and CUT, whose licenses are in [LICENSES/](LICENSES/),
and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the origin of each part. The classifier
requires the Phikon-v2 encoder, which its authors distribute under a non-commercial license.

Please cite the paper above ([CITATION.cff](CITATION.cff)).
