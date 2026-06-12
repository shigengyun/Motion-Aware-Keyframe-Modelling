# Motion-Aware Keyframe Modelling for Workflow-Level Industrial Video Anomaly Detection

Official implementation of:

> **Motion-Aware Keyframe Modelling for Workflow-Level Industrial Video Anomaly Detection**
>
> Submitted to *The Visual Computer (TVC)*.

## Overview

Industrial workflow anomaly detection often relies on long-duration videos, resulting in substantial storage, transmission, and computational costs.

This repository provides a compressed workflow anomaly detection framework that combines:

- **Motion-Aware Keyframe Extraction (OFTemplate)** — optical-flow-guided dynamic template matching
- **DINOv2 Visual Feature Learning**
- **Automatic Workflow Phase Generation**
- **Phase-Aware Transition Order Learning**
- **Workflow-Level Anomaly Detection**

## Framework

![Framework](framework.png)

## Highlights

1. Motion-Aware Keyframe Modelling
2. Workflow Phase Transition Preservation
3. Phase-Aware Transition Order Learning
4. Compressed Video Representation
5. Industrial Workflow Anomaly Detection
6. Up to **304×** Video Compression

## Installation

```bash
git clone https://github.com/shigengyun/Motion-Aware-Keyframe-Modelling.git
cd Motion-Aware-Keyframe-Modelling
pip install -r requirements.txt
```

Python ≥ 3.8 and PyTorch ≥ 2.0 are recommended. A GPU is optional but strongly recommended for DINOv2 / RAFT.

## Dataset

**UCF101.** Download the videos and the official train/test splits from the official website: <https://www.crcv.ucf.edu/data/UCF101.php>, then set `dataset.root` and `dataset.split_dir` in [`config/ucf101_keyframe_config.yaml`](config/ucf101_keyframe_config.yaml).

**Workflow anomaly protocol.** Four workflow-level anomaly types are synthesised on top of normal workflows (see [`dataset_protocol/anomaly_protocol.md`](dataset_protocol/anomaly_protocol.md)):

| Anomaly type | Description |
|---|---|
| Early Stop | Workflow terminates before completion |
| Missing Phase | One workflow phase is removed |
| Duration Anomaly | Abnormal duration of a workflow phase |
| Transition Corruption | Workflow phase order is modified |

## Usage

The full pipeline runs in four steps. All scripts read defaults from `config/ucf101_keyframe_config.yaml`; every option can be overridden on the command line.

### 1. Motion-aware keyframe extraction

```bash
python batch_extract.py --split 1 --N_kf 20 --input_mode oftemplate --no-features
```

`--input_mode` selects the keyframe strategy: `oftemplate` (motion-aware, ours), `template`, `uniform`, `random`, `tsn`.

### 2. Frame feature extraction (DINOv2 / VGG16)

```bash
python prepare_feature_cache.py --split 1 --n_kf 20 --feature_backbone dinov2
```

### 3. Full-video DINOv2 features (for automatic phase generation)

```bash
python extract_fullvideo_dinov2_split1.py --video_root <UCF101_videos> --allow_hf_download
```

### 4. Build the motion-phase anomaly dataset and train

```bash
python build_ucf101_motion_phase_dataset.py \
    --fullvideo_feature_dir <fullvideo_feature_root> \
    --feature_dir <keyframe_feature_cache> \
    --output_dir <dataset_out>

python train_transition_binary.py --dataset_dir <dataset_out>
```

## Repository Structure

```
.
├── config/
│   ├── load_config.py                       # YAML config loader
│   └── ucf101_keyframe_config.yaml          # shared pipeline configuration
├── dataset_protocol/
│   └── anomaly_protocol.md                  # workflow anomaly definitions
├── extract_keyframes_oftemplate.py          # motion-aware (optical-flow) keyframe extraction
├── ucf101_keyframe.py                       # keyframe extraction entry (template/uniform/random/tsn)
├── batch_extract.py                         # batch keyframe extraction over official splits
├── ucf101_splits.py                         # official UCF-101 split parsing
├── dinov2_feature_extract.py                # DINOv2 frame feature extractor
├── vgg_feature_extract.py                   # VGG16 frame feature extractor
├── prepare_feature_cache.py                 # offline feature cache from extracted keyframes
├── extract_fullvideo_dinov2_split1.py       # full-video DINOv2 features (UCF101 split1)
├── extract_fullvideo_dinov2_dismantling12.py# full-video DINOv2 features (industrial videos)
├── build_ucf101_motion_phase_dataset.py     # phase generation + workflow anomaly synthesis
├── train_transition_binary.py               # phase-aware transition order learning
├── train_transition_binary_old.py           # earlier training variant (reference)
└── experiment_logger.py                     # lightweight run logging
```

## License

This project is released under the [MIT License](LICENSE).

## Citation

If you find this work useful, please cite:

```bibtex
@article{chen2026motionaware,
  title   = {Motion-Aware Keyframe Modelling for Workflow-Level Industrial Video Anomaly Detection},
  author  = {Chen, Pan},
  journal = {The Visual Computer},
  year    = {2026}
}
```
