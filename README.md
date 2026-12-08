# FgTV: Frequency-Guided Time-Varying Optimizer

Official implementation of **Frequency-Guided Time-Varying Optimizer for Training Vision
Transformers** ([OpenReview](https://openreview.net/forum?id=GBRtCuZs65)).

FgTV is a drop-in PyTorch optimizer for training Vision Transformers from scratch. It fuses
two complementary update geometries and shifts the emphasis between them over training:

- **Orthogonal branch (Muon-style).** Newton–Schulz orthogonalization of the momentum matrix
  distributes update energy evenly across directions, which gives broad, isotropic exploration
  early in training.
- **Adaptive branch (AdamW-style).** Bias-corrected element-wise second-moment rescaling
  provides anisotropic refinement when the remaining error is concentrated in high-frequency
  directions.

The two branches are combined with a cosine interpolation coefficient that follows the
low-to-high frequency principle of deep networks:

```
alpha_t = alpha_min + (alpha_0 - alpha_min) * (1 + cos(pi * (t / T) ** k)) / 2

update_t = alpha_t * lr_m * O_t * scale + (1 - alpha_t) * lr_a * A_t
scale    = s * sqrt(max(out_features, in_features))
```

where `O_t` is the orthogonalized momentum, `A_t` the AdamW direction, `T` the total number
of iterations, and `s` the RMS alignment constant. Weight decay is decoupled and uses the mean
of the two branch learning rates. The implementation follows Algorithm 1 of the paper and
keeps the memory footprint of AdamW (first moment + second moment per parameter).

## Results

Top-1 accuracy (%) from the paper, all models trained from scratch:

| Optimizer | ViT-Tiny / Tiny-ImageNet | ViT-Tiny / ImageNet | ViT-Base / Tiny-ImageNet | ViT-Base / ImageNet |
|-----------|:------------------------:|:-------------------:|:------------------------:|:-------------------:|
| AdamW     | 61.76 | 73.28 | 57.60 | 79.80 |
| Muon      | 67.14 | 74.09 | 67.15 | 80.46 |
| AdaMuon   | 66.63 | 74.10 | 65.00 | 80.10 |
| **FgTV**  | **67.37** | **74.11** | **67.18** | **80.69** |

## Installation

Python 3.9+ and PyTorch 2.1+ are required.

```bash
conda create -n fgtv python=3.10 -y
conda activate fgtv

# Install the PyTorch build matching your CUDA toolkit, e.g.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

git clone <this-repo> fgtv_optimizer
cd fgtv_optimizer
pip install -e .
```

Verify that the optimizer is registered:

```bash
python -c "import timm; from timm.optim import list_optimizers; print('fgtv' in list_optimizers())"
# True
```

Run the optimizer tests with:

```bash
pip install -e ".[test]"
pytest tests/
```

The repository vendors a modified copy of [timm](https://github.com/huggingface/pytorch-image-models)
(`timm/`, version `1.0.21.dev0`) that contains the FgTV optimizer and the training entry point.
No separate timm installation is needed.

## Data preparation

### TinyImageNet-200

```bash
bash scripts/prepare_tiny_imagenet.sh ./data
```

This downloads `tiny-imagenet-200.zip`, unpacks it, and reorganizes the validation split into
class folders so that it can be loaded with `torchvision.datasets.ImageFolder`:

```
data/tiny-imagenet-200/
├── train/<class>/<image>.JPEG   # 100,000 images, 200 classes
└── val/<class>/<image>.JPEG     # 10,000 images, 200 classes
```

### ImageNet-1k

Arrange ImageNet in the standard ImageFolder layout (for example with
`timm/data/` helpers or `scripts/` from the original timm repository):

```
data/imagenet/
├── train/<class>/<image>.JPEG   # 1,281,167 images, 1000 classes
└── val/<class>/<image>.JPEG     # 50,000 images
```

## Training

The training scripts reproduce the paper settings. `NPROC` controls the number of GPUs and
`GLOBAL_BATCH_SIZE` the total batch size; each process receives `GLOBAL_BATCH_SIZE / NPROC`.

### TinyImageNet-200

```bash
# ViT-Tiny/16: 300 epochs, batch size 128, lr 2e-3
bash scripts/train_tinyimagenet_vit_tiny.sh

# ViT-Base/16 (same recipe)
bash scripts/train_tinyimagenet_vit_base.sh

# 4 GPUs, batch size 32 per GPU
NPROC=4 DATA_DIR=/path/to/tiny-imagenet-200 bash scripts/train_tinyimagenet_vit_tiny.sh
```

### ImageNet-1k

```bash
# ViT-Tiny/16: 300 epochs, global batch size 1024, lr 1e-3
DATA_DIR=/path/to/imagenet NPROC=8 bash scripts/train_imagenet_vit_tiny.sh

# ViT-Base/16 (same recipe)
DATA_DIR=/path/to/imagenet NPROC=8 bash scripts/train_imagenet_vit_base.sh
```

Useful environment variables for every script:

| Variable | Meaning | Default |
|----------|---------|---------|
| `DATA_DIR` | dataset root | `./data/tiny-imagenet-200` or `./data/imagenet` |
| `OUTPUT` | output/checkpoint directory | `./output/<run-name>` |
| `NPROC` | number of GPUs | `1` (TinyImageNet), `8` (ImageNet) |
| `GLOBAL_BATCH_SIZE` | total batch size across GPUs | `128` (TinyImageNet), `1024` (ImageNet) |
| `BATCH_SIZE` | per-process batch size (overrides the computed value) | `GLOBAL_BATCH_SIZE / NPROC` |
| `LR` | peak learning rate for the orthogonal branch | `2e-3` (TinyImageNet), `1e-3` (ImageNet) |
| `EXTRA_ARGS` | extra command-line flags, e.g. `--amp --amp-dtype bfloat16` | empty |

The paper reports results in full precision. Mixed precision can be enabled with
`EXTRA_ARGS="--amp --amp-dtype bfloat16"` for faster training.

### Training hyperparameters

| Hyperparameter | Value |
|----------------|-------|
| Momentum `beta_1` (Nesterov, fused branch) | 0.95 (`--momentum`) |
| Second-moment decay `beta_2` | 0.999 (`--opt-betas 0.9 0.999`, second value) |
| AdamW fallback `beta_1` | 0.9 (first value of `--opt-betas`, only used for 1D parameters) |
| Initial orthogonal weight `alpha_0` | 1.0 (fixed in the code) |
| Final orthogonal weight `alpha_min` | 0.1 |
| Cosine curvature `k` | 3.0 (from scratch), 0.5 (fine-tuning) |
| RMS alignment `s` | 0.2 (fixed in the code) |
| Adaptive-branch LR ratio `eta_a / eta_m` | 1.0 (`adamw_lr_ratio`) |
| Newton–Schulz steps / coefficients | 5 / `quintic` |
| Weight decay | 0.05 (classification, detection), 0.01 (segmentation) |

> **Note on momentum and betas.** timm's command-line parser defaults `--momentum` to `0.9`,
> and the optimizer's built-in default is `betas=(0.9, 0.95)`. The scripts pass the values
> reported in the paper (`--momentum 0.95 --opt-betas 0.9 0.999`) explicitly; keep these flags
> when writing your own commands. The earlier experimental run scripts relied on the defaults
> (`0.9` / `(0.9, 0.95)`), so drop the two flags if you need to match those logs exactly.
>
> **Implementation note.** `FgTV` is the behavior-preserving rename of the research
> implementation that was called `AdaMuonAdam` during experimentation. `timm.optim.fgtv` and
> `timm.optim.adamuonadam` are the same code with only identifier names changed;
> `adamuonadam` is kept for backwards compatibility.

## Using FgTV directly

```python
import torch
import timm
from timm.optim import FgTV

model = timm.create_model('vit_tiny_patch16_224', num_classes=200)
loader = ...  # your DataLoader
epochs = 300

optimizer = FgTV(
    model.parameters(),
    lr=2e-3,                  # eta_m (orthogonal branch)
    adamw_lr_ratio=1.0,       # eta_a = lr * adamw_lr_ratio
    weight_decay=0.05,
    momentum=0.95,            # beta_1 of the fused branches
    betas=(0.9, 0.999),       # beta_1 of the AdamW fallback, beta_2
    alpha_schedule='cosine',
    alpha_min=0.1,
    k_decay=3.0,
    total_steps=len(loader) * epochs,
)

for epoch in range(epochs):
    for images, targets in loader:
        loss = torch.nn.functional.cross_entropy(model(images), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

`FgTV` is also available through timm's factory, which automatically excludes 1D parameters
(biases and normalization weights) from the orthogonal branch and sends them to an
AdamW/NAdamW fallback:

```python
from timm.optim import create_optimizer_v2

optimizer = create_optimizer_v2(
    model,
    'fgtv',
    lr=2e-3,
    weight_decay=0.05,
    momentum=0.95,
    betas=(0.9, 0.999),
    total_steps=len(loader) * epochs,
)
```

When training with timm's `train.py`, the total number of iterations is injected
automatically, so `total_steps` does not need to be specified manually. For standalone use,
`total_steps` (or a per-group `total_steps` entry) must be provided; the cosine schedule needs
the horizon `T`.

Fine-tuning uses a slower transition (`k = 0.5`):

```bash
python train.py ... --opt fgtv --opt-kwargs k_decay=0.5
```

## Repository layout

```
fgtv_optimizer/
├── timm/                          # vendored timm with the FgTV optimizer
│   └── optim/
│       ├── fgtv.py                # FgTV (renamed AdaMuonAdam, same implementation)
│       ├── adamuonadam.py         # original research name, kept unchanged
│       ├── muon.py                # Newton–Schulz and parameter routing helpers
│       └── _optim_factory.py      # registers `--opt fgtv`
├── train.py                       # timm training entry point (+ total-step injection)
├── validate.py                    # evaluation entry point
├── scripts/
│   ├── prepare_tiny_imagenet.sh
│   ├── train_tinyimagenet_vit_tiny.sh
│   ├── train_tinyimagenet_vit_base.sh
│   ├── train_imagenet_vit_tiny.sh
│   └── train_imagenet_vit_base.sh
├── tests/
│   ├── test_fgtv.py
│   └── test_optim.py
├── requirements.txt
└── pyproject.toml
```

## Citation

```bibtex
@article{fgtv2026,
  title   = {Frequency-Guided Time-Varying Optimizer for Training Vision Transformers},
  author  = {Anonymous},
  journal = {Under review at Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=GBRtCuZs65}
}
```

The author list will be updated upon publication.

## Acknowledgements

The training code and model implementations are based on
[timm](https://github.com/huggingface/pytorch-image-models) by Ross Wightman. The orthogonal
branch builds on [Muon](https://github.com/KellerJordan/Muon) by Keller Jordan, and the
Newton–Schulz coefficients follow the
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) and
[PolarExpress](https://github.com/NoahAmsel/PolarExpress) recipes. We thank the authors for
releasing their code.

## License

This repository is released under the Apache-2.0 license, following the upstream timm
license. See [LICENSE](LICENSE).
