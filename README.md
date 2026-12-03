# Rescue-VLM: Multimodal Vision–Language Framework with Temporal Fusion for Disaster Assessment

This repository contains the code for a vision–language framework that generates **disaster captions** and **restoration advice** from bi-temporal satellite imagery. Each input pairs a pre-disaster optical image with a post-disaster image acquired by either an optical or a Synthetic Aperture Radar (SAR) sensor. There are two input configurations: Optical-to-Optical (OO) and Optical-to-SAR (OS).

The repository contains code only. Data, model weights, checkpoints and predictions are not included.

## Method overview

1. **Shared visual encoder.** OpenCLIP ViT-B/16 (OpenAI weights) extracts a 512-d feature from each image. Visual transformer blocks 8–11 and `visual.ln_post` are fine-tuned; the rest of the encoder stays frozen.
2. **Modality-specific adapters.** The pre-disaster feature passes through the optical adapter `A_opt`. The post-disaster feature passes through `A_opt` (OO) or the SAR adapter `A_sar` (OS). Each adapter is a learnable 512 × 512 linear layer initialised to the identity mapping. Both outputs are L2-normalised.
3. **Temporal feature fusion.** `[F_pre ; F_post ; F_post − F_pre]` gives a 1536-d fused representation.
4. **Multimodal projector.** LayerNorm → Linear 1536→2560 → GELU → LayerNorm → Dropout 0.1 → Linear 2560→98304, reshaped into 64 visual tokens of 1536 dimensions each.
5. **Language model.** Qwen2-1.5B-Instruct, adapted with LoRA (r = 64, α = 128, dropout 0.05) on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj`. The visual tokens are prepended to a prompt that consists of a sensor tag (`[SENSOR: OPTICAL→OPTICAL]` or `[SENSOR: OPTICAL→SAR]`), a task header and the instruction.

SAR images are preprocessed with grayscale conversion, a 3 × 3 median filter, `log(1 + x)`, and a 1st–99th percentile contrast stretch. The result is converted to three channels before the standard OpenCLIP transform is applied.

## Repository structure

```text
Rescue-VLM-Final-Version-VLM/
├── README.md
├── requirements.txt
├── dataset_loader.py
├── models/
│   └── projector_v3.py
└── scripts/
    └── multimodal_v3/
        ├── train_vlm_v3.5.py
        ├── evaluate_vlm_v3.5.py
        ├── test_pipeline_v3.5.py
        ├── domain_eval_v3.5.py
        └── test_qwen25vl.py
```

| File | Purpose |
|---|---|
| `dataset_loader.py` | `DisasterDataset`: loads the image pairs, applies SAR preprocessing, and returns `(pre, post, label, task, is_sar)` |
| `models/projector_v3.py` | `MultimodalProjectorV3`, the optical/SAR adapters (`CrossSensorAlignment`) and `fuse_features` |
| `scripts/multimodal_v3/train_vlm_v3.5.py` | Fine-tunes the framework and saves the best checkpoint by validation loss |
| `scripts/multimodal_v3/evaluate_vlm_v3.5.py` | Generates predictions for the whole test set |
| `scripts/multimodal_v3/test_pipeline_v3.5.py` | Runs inference on a single image pair |
| `scripts/multimodal_v3/domain_eval_v3.5.py` | Scores predictions against the references with Qwen2.5-7B-Instruct as a text evaluator |
| `scripts/multimodal_v3/test_qwen25vl.py` | Runs the zero-shot Qwen2.5-VL-7B-Instruct baseline |

## Environment setup

The code was developed on Linux with Python 3 and an NVIDIA GPU, using BF16.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version (see pytorch.org).

## Data preparation

The experiments use the **DisasterM3** benchmark. Download the dataset from the official repository (github.com/Junjue-Wang/DisasterM3) and follow its licence and terms of use. Neither the images nor the split files are redistributed here.

Create a `data/` directory in the repository root containing the split files and the extracted images:

```text
data/
├── train.json
├── validation.json
├── test.json
└── images/   (image folders referenced by the JSON files)
```

Each JSON record must contain:

| Field | Description |
|---|---|
| `pre_image_path` | Path of the pre-disaster optical image, relative to `data/` |
| `post_image_path` | Path of the post-disaster image, relative to `data/` |
| `post_image_type` | `Optical` or `SAR` |
| `task` | Disaster caption, or restoration/recovery advice |
| `training_answer` | Reference response (the test set may use `ground_truth` instead) |

The dataset is split at the disaster-event level in a 70:20:10 ratio: 26 event groups, with 16 for training and 5 each for validation and testing. All records from one event, including both tasks and both input configurations, belong to a single partition.

## Usage

The scripts have no command-line arguments. Paths and settings are constants at the top of each script. Run every command from the repository root.

### 1. Training

```bash
python scripts/multimodal_v3/train_vlm_v3.5.py
```

Training uses the following settings:

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 2 × 10⁻⁴ (LoRA, projector, adapters); 5 × 10⁻⁶ (OpenCLIP) |
| Weight decay | 0.01 (LoRA, projector, adapters); 0 (OpenCLIP) |
| Batch size | 16 per device × 4 gradient-accumulation steps = 64 |
| Precision | BF16 (LLM, projector); FP32 (OpenCLIP, adapters) |
| Gradient clipping | 1.0 |
| Scheduler | Cosine with warm-up (ratio 0.05) |
| Maximum sequence length | 768 tokens |
| Epochs | Up to 12, early stopping with patience 4 on validation loss |

The script writes to `outputs/multimodal_v3/`. The best checkpoint goes to `outputs/multimodal_v3/best_checkpoint/` and contains `lora/`, `projector_v3.pt`, `adapters.pt`, `clip_partial.pt`, `optimizer.pt`, `scheduler.pt` and `train_log.json`. If periodic checkpoints exist in `outputs/multimodal_v3/checkpoints/`, training resumes from the latest one.

### 2. Test-set predictions

```bash
python scripts/multimodal_v3/evaluate_vlm_v3.5.py
```

This loads `best_checkpoint/` and writes `outputs/multimodal_v3/test_predictions_v4.json`.

| Decoding setting | Value |
|---|---|
| Strategy | Greedy (`do_sample=False`) |
| Maximum new tokens | 512 (both tasks) |
| Repetition penalty | 1.1 |
| Termination | EOS token or maximum length |

### 3. Single-pair inference

Set `PRE_IMAGE`, `POST_IMAGE`, `IS_SAR_POST` and `TASK` (`"caption"` or `"recovery"`) at the top of the script, then run:

```bash
python scripts/multimodal_v3/test_pipeline_v3.5.py
```

### 4. Zero-shot baseline

Download the baseline model:

```bash
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir models/Qwen2.5-VL-7B-Instruct
```

Set `TEST_JSON`, `MODEL_DIR` and `OUTPUT_DIR` at the top of `test_qwen25vl.py` so that they point to your `data/test.json`, the downloaded model and an output folder. Then run:

```bash
python scripts/multimodal_v3/test_qwen25vl.py
```

### 5. Semantic evaluation

`domain_eval_v3.5.py` scores each prediction against its reference with **Qwen2.5-7B-Instruct** (greedy decoding, BF16). It uses the DisasterM3 rubric:

- Disaster caption: Damage Assessment Precision (DAP), Damage Detail Recall (DDR), Factual Correctness (FC).
- Restoration advice: Recovery Necessity Recognition (RN), Action Priority Precision (APP), Strategic Completeness (SC), Implementation Feasibility (IF).

Each criterion is scored from 0 to 5. Set `PRED_FILE` (the predictions to score) and `SCORES_FILE` (the output) at the top of the script, then run:

```bash
python scripts/multimodal_v3/domain_eval_v3.5.py
```

## Reproducibility

- The training and evaluation splits are fixed by the JSON files in `data/`.
- Inference and evaluation use greedy decoding.
- Report the GPU, CUDA driver, and PyTorch and Transformers versions with any results.

## Citation and licences

When you use the dataset, cite the DisasterM3 benchmark (Wang et al., 2026). Pretrained models, including OpenCLIP ViT-B/16, Qwen2-1.5B-Instruct, Qwen2.5-7B-Instruct and Qwen2.5-VL-7B-Instruct, are subject to their own licences.