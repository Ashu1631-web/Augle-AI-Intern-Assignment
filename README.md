# Industrial Robotic Arm Detection and Agentic Dataset Auditing

AI/ML Engineering Intern Assignment | Automated curation, custom vision training and LLM data auditing

## Overview

This project collects industrial robotic arm image candidates, generates zero-shot bounding boxes with Grounding DINO, trains a custom PyTorch residual CNN from random initialization, and uses a FAISS/Qwen retrieval-augmented auditor with executable Python tools. The pretrained Faster R-CNN MobileNetV3 experiment is an optional comparison, not the required from-scratch model.

## Repository structure

- `collect_and_annotate.py`: Playwright Openverse collection and Grounding DINO COCO annotation.
- `dataset.py`: COCO validation, split preparation, custom Dataset and OpenCV geometry.
- `train.py`: custom architecture, loss, manual training, scheduler, early stopping, evaluation and TensorBoard.
- `llm_auditor.py`: image-level COCO and training log ingestion, embeddings, FAISS and LLM tool routing.
- `requirements.txt`: proposed pinned direct dependency environment; original complete Colab lock was not captured.
- `capture_requirements.py`: optional capture of observed dependencies from an available runtime.
- `prepare_submission.py`: copies saved experiment artifacts and writes a staging report.
- `results/`: original notebook text logs (not rerun by the standalone scripts).
- `data/`, `models/`, `rag/`, `runs/`: populated from the original experiment using the staging helper.

## Setup

Use Python 3.11 for the proposed dependency set, preferably a CUDA GPU for training and LLM inference. Original notebook output reports Python 3.13.16 and PyTorch 2.14.1+cu130 at initial setup; the exact final runtime package versions are unavailable. The proposed environment is not a verified reconstruction of the original runtime. Install dependencies and Chromium:

```bash
python -m venv .venv
# Activate .venv using your operating system's usual command.
python -m pip install -r requirements.txt
python -m playwright install chromium
```

On Linux, Chromium may also require system libraries (`python -m playwright install --with-deps chromium`). Model weights download from Hugging Face when first used. No paid LLM API key is necessary. Model weights and raw backups are excluded from Git by default; provide the trained checkpoint through an authorized private artifact channel if needed.

## Reproduce the workflow

From the repository root, after staging the existing data, validate the saved splits:

```bash
python dataset.py
python llm_auditor.py
```

For a **new** experiment only, use a separate empty project directory and these steps. The collection code uses Playwright Chromium's API request context to query Openverse and retrieve images, rather than extracting image elements from rendered HTML. Respect rate limits and inspect source licensing. The notebook logs show 225 existing candidates; the saved notebook does not show a fresh 225-image scraping run. The final curated set includes manually acquired replacements.

```bash
python collect_and_annotate.py collect --project ./new_experiment --target 300
```

Manually curate relevant, distinct, high-resolution licensed images into `new_experiment/data/final`, with source and author metadata. The original notebook used CLIP screening, manual visual review, technical validation and replacements. The exported collection script does not automate all those human decisions. Then:

```bash
python collect_and_annotate.py annotate --project ./new_experiment
```

Review and correct the generated COCO labels in `data/annotated/generated_coco_annotations.json`, then save the reviewed version as `data/annotated/final_coco_annotations.json`. Verify at least 150 suitable images and source licensing before sharing. Run:

```bash
python dataset.py --project ./new_experiment --prepare
python train.py --project ./new_experiment
python llm_auditor.py --project ./new_experiment
python -m tensorboard.main --logdir ./new_experiment/runs
```

New collection, annotations and splits may differ from the original run. Use the staged original splits to reproduce the reported experiment rather than regenerating them. Training refuses to replace the saved best checkpoint unless `--overwrite` is explicitly supplied. The rebuilt RAG index is saved separately from the original index.

## Architecture and geometry

The single-class detector has 2,253,221 trainable parameters in the notebook's reported architecture. Four stride-2 3×3 convolution stages with 32, 64, 128 and 256 channels reduce 224×224 RGB input to a 14×14 spatial feature map. Residual blocks use two 3×3 convolutions, batch normalization and additive skip connections to improve gradient propagation. Small kernels preserve local structure while stacking stages grows the receptive field. The head uses a 3×3 convolution, dropout and a 1×1 output projection with five channels per cell: objectness, center offsets, normalized width and height. No pretrained backbone is used. One target per grid cell means collisions can discard smaller objects; evaluation retains the full test annotations.

OpenCV resizes inputs and scales boxes, rotates/scales/translates images using an affine matrix, transforms all four box corners and re-encloses/clips them, optionally flips horizontally, and normalizes RGB values to [0,1]. Direct square resizing distorts aspect ratios. Training uses binary cross entropy with positive/negative terms plus weighted Smooth L1 regression (weights 1, 0.5, 5). AdamW, ReduceLROnPlateau, patience-7 early stopping and TensorBoard loss curves and augmented-image figures are included. The standalone COCO validator checks required detection keys, IDs, references, dimensions, area and box boundaries; this is not a full formal schema certification or a visual annotation check.

## Original experiment: logged outputs

The following numbers are from the supplied Colab run, not a new execution of these scripts. The reported final dataset had 150 images and 183 automatically generated boxes. Train/validation/test split: 105/22/23 images. The custom CNN stopped after 21 epochs, with its best checkpoint at epoch 14 and validation loss 0.608460. The baseline was trained separately.

| Metric | Faster R-CNN baseline | Custom CNN |
|---|---:|---:|
| mAP@0.50:0.95 | 0.190307 | 0.056459 |
| mAP@0.50 | 0.432660 | 0.284866 |
| mAP@0.75 | 0.130576 | 0.000000 |
| Precision | 0.361111 | 0.113924 |
| Recall | 0.481481 | 0.666667 |
| F1 | 0.412698 | 0.194595 |
| True positives | 13 | 18 |
| False positives | 23 | 140 |
| False negatives | 14 | 9 |

Precision and recall use confidence >= 0.50 and IoU >= 0.50. AP uses the COCO evaluator. The custom CNN retrieves more positives but has many false positives and poor localization; it is an experimental detector, not production-ready. High false positives alone do not establish overfitting. Metrics are relative to automatically generated, incompletely reviewed labels, not independently validated human ground truth.

### End-to-end audit demonstration (original notebook)

```text
Existing collection: 225 candidates
Final dataset: 150 images / 183 annotations
Custom CNN: 21 epochs, best epoch 14
Final RAG: 185 document chunks / 185 FAISS vectors
LLM: Qwen/Qwen2.5-1.5B-Instruct
Tool calling: SUCCESS (two demonstrated scenarios)
```

1. Query: Identify suspiciously small bounding boxes below one percent of image area. LLM selected `audit_small_boxes`; Python examined 183 boxes and returned 0 below the chosen relative-area threshold. This is a heuristic, not proof of annotation accuracy.
2. Query: Analyze class distribution and check for class imbalance. LLM selected `audit_class_distribution`; Python returned `robotic_arm: 183`, 150 images and zero images without annotations. Between-class imbalance is not applicable to a single-class dataset.

The LLM selects a whitelisted tool through generated JSON; Python performs the actual computation. See `results/tool_calling_log.txt`, `results/custom_training_log.txt` and `results/final_rag_log.txt`. The original generated model comparison contains factual mistakes (manual versus automatic labeling and false-negative interpretation) and ends mid-sentence; use the verified metric table and actual tool outputs, not the narrative, as evidence. The standalone prompt reduces these risks but its outputs still require review.

## Limitations and submission checks

- The downloaded notebook omits the original COCO merge and split creation cells. The standalone implementation reconstructs those operations; existing saved annotations and splits should be retained for the reported results.
- Standalone scripts were statically checked but not rerun with the original dataset or model downloads. The actual data, logs and checkpoint must be staged from Google Drive.
- Final source and license metadata, all bounding boxes, minimum resolution, duplicate checks and split separation need verification against the post-replacement dataset. Preserve attribution, source links, license terms and modification notices for each image; do not redistribute unverified images. Private GitHub access does not remove licensing obligations.
- A proposed pinned direct dependency list is supplied, not an observed full transitive lock. Capture the actual environment when possible; review private URLs before sharing any full freeze.
- Push to a **private** repository and grant access to the evaluator identified by the assignment issuer. Do not publish the confidential assignment PDF or credentials.
