# Periodic Skill Discovery

<p><strong>🚀 Accepted at NeurIPS 2025</strong></p>

<strong>📄 [Paper](https://arxiv.org/abs/2511.03187) | 🌐 [Project Page](https://jonghaepark.github.io/psd)</strong>
 
**👥 :** [Jonghae Park<sup>1</sup>](https://jonghaepark.github.io/), [Daesol Cho<sup>2</sup>](https://dscho1234.github.io/), [Jusuk Lee<sup>1</sup>](https://ju-suk.github.io/), [Dongseok Shim<sup>1</sup>](https://www.linkedin.com/in/dongseok-shim/), [Inkyu Jang<sup>1</sup>](https://janginkyu.github.io/), [H. Jin Kim<sup>1</sup>](https://larr.snu.ac.kr/)

<sup>1</sup>Seoul National University, <sup>2</sup>Georgia Institute of Technology



## Overview
This repository provides the official implementation of **Periodic Skill Discovery (PSD)** and its variants:

- `psd/`: state-based PSD
- `psd_pixel/`: pixel-observation PSD
- `psd_metra/`: PSD combined with [METRA](https://arxiv.org/abs/2310.08887) (Park *et al*., 2023)-style intrinsic reward

The variants are kept in separate directories because their model inputs, replay buffers, and reward updates differ. The top-level `scripts/` directory provides runnable launchers for each setting.

Supported MuJoCo environments in this bundle are:

- `Ant-v3`
- `Hopper-v3`
- `Walker2d-v3`
- `Halfcheetah-v3`
- `Humanoid-v3`

## Setup

```bash
conda env create -f environment.yml
conda activate psd
```

The code uses legacy Gym with `mujoco_py`, so MuJoCo 2.1 and the corresponding `LD_LIBRARY_PATH` / `MUJOCO_PY_MUJOCO_PATH` setup need to be available in the active environment.

## Train

Run the training scripts from the repository root. Each PSD script (all five environments) and the PSD+METRA Ant script ships with the exact hyperparameters of a verified reference run, so running it as-is reproduces the reported setting; pixel-based scripts use the default configuration.

```bash
## PSD
./scripts/psd/train_ant.sh
./scripts/psd/train_hopper.sh
./scripts/psd/train_humanoid.sh
./scripts/psd/train_walker.sh
./scripts/psd/train_cheetah.sh

## PSD (pixel-based observation)
./scripts/psd_pixel/train_ant.sh
./scripts/psd_pixel/train_cheetah.sh

## PSD (with METRA)
./scripts/psd_metra/train_walker.sh
./scripts/psd_metra/train_ant.sh
```

Pass extra arguments to override defaults, for example:

```bash
CUDA_VISIBLE_DEVICES=1 ./scripts/psd/train_ant.sh --seed 1 --exp_name "psd-ant-seed1"
```


## Outputs

Training outputs are written under `results/`:

- `results/<exp_name>/`: copied source snapshot, TensorBoard logs, videos, checkpoints
- `results/buffers/`: replay buffer dumps when buffer saving is enabled

## Repo Map

- `scripts/`: launch scripts for PSD, PSD pixel, and PSD+METRA runs
- `psd/algo/`: state-based PSD training code
- `psd_pixel/algo/`: pixel-based PSD training code
- `psd_metra/algo/`: PSD + METRA training code
- `*/envs/`: custom Gym MuJoCo environments and XML assets
- `environment.yml`: conda environment specification


## Citation

```bibtex
@article{park2026periodic,
  title={Periodic skill discovery},
  author={Park, Jonghae and Cho, Daesol and Lee, Jusuk and Shim, Dongseok and Jang, Inkyu and Kim, H Jin},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  pages={105404--105438},
  year={2026}
}
```
