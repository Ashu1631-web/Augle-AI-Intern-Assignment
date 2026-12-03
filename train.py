"""Train and evaluate the notebook's custom residual grid detector."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from dataset import CustomRobotDataset, IMAGE_SIZE, GRID_SIZE, BATCH_SIZE, DataLoader
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import json
import random

from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchvision.ops import nms, box_iou
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm.auto import tqdm

class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                channels, channels, 3,
                padding=1, bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(),

            nn.Conv2d(
                channels, channels, 3,
                padding=1, bias=False
            ),
            nn.BatchNorm2d(channels)
        )

        self.activation = nn.ReLU()

    def forward(self, x):

        return self.activation(
            x + self.layers(x)
        )


# Custom CNN architecture
class CustomRobotCNN(nn.Module):

    def __init__(self):

        super().__init__()

        layers = []
        in_channels = 3

        for out_channels in [32, 64, 128, 256]:

            layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False
                ),

                nn.BatchNorm2d(out_channels),
                nn.ReLU(),

                ResidualBlock(out_channels)
            ])

            in_channels = out_channels

        self.backbone = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(128, 5, kernel_size=1)
        )

    def forward(self, x):

        features = self.backbone(x)

        return self.head(features)


class CustomDetectionLoss(nn.Module):

    def __init__(self):

        super().__init__()

    def forward(self, predictions, targets):

        object_logits = predictions[:, 0]
        object_targets = targets[:, 0]

        positive_mask = object_targets == 1
        negative_mask = object_targets == 0

        # Objectness classification
        object_loss = F.binary_cross_entropy_with_logits(
            object_logits,
            object_targets,
            reduction="none"
        )

        positive_loss = (
            object_loss[positive_mask].mean()
            if positive_mask.any()
            else object_logits.sum() * 0
        )

        negative_loss = (
            object_loss[negative_mask].mean()
            if negative_mask.any()
            else object_logits.sum() * 0
        )

        # Bounding box regression
        predicted_boxes = torch.sigmoid(
            predictions[:, 1:5]
        ).permute(0, 2, 3, 1)

        target_boxes = targets[:, 1:5].permute(
            0, 2, 3, 1
        )

        if positive_mask.any():

            box_loss = F.smooth_l1_loss(
                predicted_boxes[positive_mask],
                target_boxes[positive_mask]
            )

        else:

            box_loss = predicted_boxes.sum() * 0

        total_loss = (
            positive_loss
            + 0.5 * negative_loss
            + 5.0 * box_loss
        )

        return total_loss


def decode_grid(grid, threshold=0.5, is_target=False):

    grid = grid.detach().cpu()

    if not is_target:
        grid = torch.sigmoid(grid)

    scores = grid[0]

    locations = torch.nonzero(
        scores >= threshold
    )

    boxes = []
    confidences = []

    for gy, gx in locations.tolist():

        tx, ty, bw, bh = (
            grid[1:5, gy, gx].tolist()
        )

        cx = (
            (gx + tx) / GRID_SIZE
        ) * IMAGE_SIZE

        cy = (
            (gy + ty) / GRID_SIZE
        ) * IMAGE_SIZE

        bw *= IMAGE_SIZE
        bh *= IMAGE_SIZE

        boxes.append([
            max(0, cx - bw / 2),
            max(0, cy - bh / 2),
            min(IMAGE_SIZE, cx + bw / 2),
            min(IMAGE_SIZE, cy + bh / 2)
        ])

        confidences.append(
            float(scores[gy, gx])
        )

    boxes = torch.tensor(
        boxes, dtype=torch.float32
    ).reshape(-1, 4)

    confidences = torch.tensor(
        confidences, dtype=torch.float32
    )

    if len(boxes) and not is_target:

        keep = nms(
            boxes, confidences, 0.45
        )[:100]

        boxes = boxes[keep]
        confidences = confidences[keep]

    return boxes, confidences



def main(project, epochs=40, overwrite=False):
    PROJECT_DIR = Path(project)
    PROCESSED_DIR = PROJECT_DIR / 'data/processed'
    CUSTOM_MODEL_DIR = PROJECT_DIR / 'models/custom_cnn'
    CUSTOM_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if (CUSTOM_MODEL_DIR/'best_custom_cnn.pth').exists() and not overwrite:
        raise FileExistsError('Existing trained checkpoint; use --overwrite only for deliberate retraining.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    custom_train_dataset = CustomRobotDataset('train', augment=True, root=PROCESSED_DIR)
    custom_val_dataset = CustomRobotDataset('val', root=PROCESSED_DIR)
    custom_test_dataset = CustomRobotDataset('test', root=PROCESSED_DIR)
    custom_train_loader = DataLoader(custom_train_dataset,batch_size=BATCH_SIZE,shuffle=True)
    custom_val_loader = DataLoader(custom_val_dataset,batch_size=BATCH_SIZE,shuffle=False)
    custom_test_loader = DataLoader(custom_test_dataset,batch_size=BATCH_SIZE,shuffle=False)
    # Configuration
    SEED = 42
    EPOCHS = epochs
    PATIENCE = 7
    LEARNING_RATE = 0.001
    CONF_THRESHOLD = 0.50
    IOU_THRESHOLD = 0.50

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # Initialize custom CNN
    custom_model = CustomRobotCNN().to(device)

    CUSTOM_LOG_DIR = (
        PROJECT_DIR / "runs" / "custom_cnn"
    )

    CUSTOM_LOG_DIR.mkdir(
        parents=True, exist_ok=True
    )

    writer = SummaryWriter(str(CUSTOM_LOG_DIR))

    criterion = CustomDetectionLoss()

    optimizer = torch.optim.AdamW(
        custom_model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    # Log augmented images with bounding boxes
    def log_augmented_samples(epoch):

        fig, axes = plt.subplots(
            1, 3, figsize=(12, 4)
        )

        for i, ax in enumerate(axes):

            image, target = custom_train_dataset[i]

            boxes, _ = decode_grid(
                target,
                threshold=0.5,
                is_target=True
            )

            ax.imshow(
                image.permute(1, 2, 0).numpy()
            )

            for x1, y1, x2, y2 in boxes.tolist():

                ax.add_patch(
                    patches.Rectangle(
                        (x1, y1),
                        x2 - x1,
                        y2 - y1,
                        edgecolor="lime",
                        facecolor="none",
                        linewidth=2
                    )
                )

            ax.axis("off")

        fig.tight_layout()

        writer.add_figure(
            "Augmented_Samples",
            fig,
            epoch
        )

        plt.close(fig)


    # Manual training loop
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    custom_history = []

    for epoch in range(1, EPOCHS + 1):

        custom_model.train()
        train_loss = 0.0

        for images, targets in tqdm(
            custom_train_loader,
            desc=f"Epoch {epoch}/{EPOCHS}",
            leave=False
        ):

            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = custom_model(images)

            loss = criterion(
                predictions, targets
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                custom_model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = (
            train_loss / len(custom_train_loader)
        )

        # Validation
        custom_model.eval()
        val_loss = 0.0

        with torch.inference_mode():

            for images, targets in custom_val_loader:

                images = images.to(device)
                targets = targets.to(device)

                predictions = custom_model(images)

                val_loss += criterion(
                    predictions, targets
                ).item()

        avg_val_loss = (
            val_loss / len(custom_val_loader)
        )

        scheduler.step(avg_val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        custom_history.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "learning_rate": current_lr
        })

        writer.add_scalar(
            "Loss/Train", avg_train_loss, epoch
        )

        writer.add_scalar(
            "Loss/Validation", avg_val_loss, epoch
        )

        writer.add_scalar(
            "Learning_Rate", current_lr, epoch
        )

        log_augmented_samples(epoch)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train: {avg_train_loss:.4f} | "
            f"Val: {avg_val_loss:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        # Best checkpoint
        if avg_val_loss < best_val_loss:

            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                custom_model.state_dict(),
                CUSTOM_MODEL_DIR / "best_custom_cnn.pth"
            )

            print("Best Model Saved")

        else:

            patience_counter += 1

        # Save training progress
        pd.DataFrame(custom_history).to_csv(
            CUSTOM_MODEL_DIR / "training_history.csv",
            index=False
        )

        torch.save({
            "epoch": epoch,
            "model_state_dict": custom_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "history": custom_history
        }, CUSTOM_MODEL_DIR / "training_checkpoint.pth")

        writer.flush()

        # Early stopping
        if patience_counter >= PATIENCE:

            print(f"Early Stopping at Epoch {epoch}")
            break


    # ==========================================
    # TEST SET EVALUATION
    # ==========================================

    custom_model.load_state_dict(
        torch.load(
            CUSTOM_MODEL_DIR / "best_custom_cnn.pth",
            map_location=device
        )
    )

    custom_model.eval()

    coco_gt = COCO(
        str(PROCESSED_DIR / "test" / "annotations.json")
    )

    custom_predictions = []
    custom_visual_samples = []

    TP, FP, FN = 0, 0, 0
    sample_index = 0

    with torch.inference_mode():

        for images, targets in custom_test_loader:

            outputs = custom_model(
                images.to(device)
            ).cpu()

            for image, output in zip(images, outputs):

                info = custom_test_dataset.images[
                    sample_index
                ]

                image_id = info["id"]

                # Evaluate against full original test annotations
                gt = coco_gt.loadAnns(
                    coco_gt.getAnnIds(imgIds=[image_id])
                )

                gt_boxes = torch.tensor([
                    [x, y, x + w, y + h]
                    for x, y, w, h in [
                        ann["bbox"] for ann in gt
                    ]
                ], dtype=torch.float32).reshape(-1, 4)

                # Low threshold for COCO AP evaluation
                boxes, scores = decode_grid(
                    output, threshold=0.01
                )

                for box, score in zip(boxes, scores):

                    x1, y1, x2, y2 = box.tolist()

                    custom_predictions.append({
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [
                            x1, y1,
                            x2 - x1,
                            y2 - y1
                        ],
                        "score": float(score)
                    })

                # Threshold-based precision and recall
                keep = scores >= CONF_THRESHOLD

                pred_boxes = boxes[keep]
                pred_scores = scores[keep]

                matched = set()

                for box in pred_boxes:

                    if len(gt_boxes) == 0:

                        FP += 1
                        continue

                    ious = box_iou(
                        box.unsqueeze(0),
                        gt_boxes
                    )[0]

                    for idx in matched:
                        ious[idx] = -1

                    best_iou, best_idx = ious.max(0)

                    if best_iou.item() >= IOU_THRESHOLD:

                        TP += 1
                        matched.add(best_idx.item())

                    else:

                        FP += 1

                FN += len(gt_boxes) - len(matched)

                if len(custom_visual_samples) < 6:

                    custom_visual_samples.append({
                        "image": image,
                        "gt_boxes": gt_boxes,
                        "pred_boxes": pred_boxes,
                        "scores": pred_scores
                    })

                sample_index += 1


    # COCO metrics
    if custom_predictions:

        coco_dt = coco_gt.loadRes(
            custom_predictions
        )

        evaluator = COCOeval(
            coco_gt, coco_dt, "bbox"
        )

        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

        map_score = float(evaluator.stats[0])
        map50 = float(evaluator.stats[1])
        map75 = float(evaluator.stats[2])

    else:

        map_score = map50 = map75 = 0.0

    precision = TP / max(TP + FP, 1)
    recall = TP / max(TP + FN, 1)

    f1 = (
        2 * precision * recall /
        max(precision + recall, 1e-8)
    )

    custom_metrics = {
        "mAP_50_95": map_score,
        "mAP_50": map50,
        "mAP_75": map75,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "True_Positives": TP,
        "False_Positives": FP,
        "False_Negatives": FN,
        "Test_Images": len(custom_test_dataset),
        "Best_Epoch": best_epoch,
        "Best_Validation_Loss": best_val_loss,
        "Epochs_Completed": len(custom_history)
    }

    with open(
        CUSTOM_MODEL_DIR / "evaluation_metrics.json",
        "w"
    ) as f:

        json.dump(custom_metrics, f, indent=2)

    with open(
        CUSTOM_MODEL_DIR / "test_predictions.json",
        "w"
    ) as f:

        json.dump(custom_predictions, f, indent=2)

    for name, value in custom_metrics.items():

        writer.add_scalar(
            f"Evaluation/{name}", value, 1
        )


    # Training loss visualization
    history_df = pd.DataFrame(custom_history)

    plt.figure(figsize=(10, 5))

    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation Loss"
    )

    plt.axvline(
        best_epoch,
        linestyle="--",
        label="Best Epoch"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Custom CNN Training Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        CUSTOM_MODEL_DIR / "training_loss_curve.png",
        dpi=150
    )

    plt.close()


    # Prediction visualization
    fig, axes = plt.subplots(
        2, 3, figsize=(15, 10)
    )

    for ax, sample in zip(
        axes.flat, custom_visual_samples
    ):

        ax.imshow(
            sample["image"].permute(1, 2, 0).numpy()
        )

        for box in sample["gt_boxes"]:

            x1, y1, x2, y2 = box.tolist()

            ax.add_patch(
                patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    edgecolor="green",
                    facecolor="none",
                    linewidth=2
                )
            )

        for box, score in zip(
            sample["pred_boxes"],
            sample["scores"]
        ):

            x1, y1, x2, y2 = box.tolist()

            ax.add_patch(
                patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    edgecolor="red",
                    facecolor="none",
                    linewidth=2
                )
            )

            ax.text(
                x1, max(0, y1 - 3),
                f"Robot {score:.2f}",
                color="white",
                fontsize=8,
                bbox=dict(facecolor="red", alpha=0.8)
            )

        ax.axis("off")

    fig.suptitle(
        "Custom CNN: Ground Truth (Green) vs Predictions (Red)"
    )

    fig.tight_layout()

    fig.savefig(
        CUSTOM_MODEL_DIR / "test_predictions.png",
        dpi=150
    )

    writer.add_figure(
        "Evaluation/Test_Predictions",
        fig,
        1,
        close=False
    )

    writer.close()

    plt.close()

    # Final metrics report
    metrics_df = pd.DataFrame(
        custom_metrics.items(),
        columns=["Metric", "Value"]
    )

    metrics_df.to_csv(
        CUSTOM_MODEL_DIR / "evaluation_metrics.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("CUSTOM CNN FINAL REPORT")
    print("=" * 60)

    print("Architecture: Custom Residual CNN")
    print("Pretrained Backbone: None")
    print("Custom Loss: Implemented")
    print("LR Scheduler: Implemented")
    print("Early Stopping: Implemented")
    print("TensorBoard Tracking: Enabled")
    print("Augmented Samples: Logged")
    print("Best Epoch:", best_epoch)
    print("Results Saved:", CUSTOM_MODEL_DIR)

    print(metrics_df.to_string(index=False))

    print("Training and Evaluation Status: SUCCESS")

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    main(args.project,args.epochs,args.overwrite)
