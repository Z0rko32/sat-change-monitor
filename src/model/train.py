"""Training, MLflow tracking, threshold tuning, and FP/FN error gallery for U-Net change detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.contracts import ModelConfig, TrackMode
from src.model.dataset import BitemporalChangeDataset, NormMode


def compute_binary_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> dict[str, float]:
    """Compute binary segmentation metrics (IoU, F1, Precision, Recall, confusion counts)."""
    preds = (probs >= threshold).astype(np.uint8).ravel()
    gt = (targets >= 0.5).astype(np.uint8).ravel()

    tp = int(np.sum((preds == 1) & (gt == 1)))
    fp = int(np.sum((preds == 1) & (gt == 0)))
    fn = int(np.sum((preds == 0) & (gt == 1)))
    tn = int(np.sum((preds == 0) & (gt == 0)))

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "iou": round(float(iou), 4),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def _f_beta(precision: float, recall: float, beta: float) -> float:
    b2 = beta * beta
    return ((1.0 + b2) * precision * recall) / (b2 * precision + recall + 1e-7)


def sweep_best_threshold(
    probs: np.ndarray,
    targets: np.ndarray,
    thresholds: list[float] | None = None,
    beta: float = 1.0,
) -> tuple[float, dict[str, float]]:
    """Find threshold maximizing validation F-beta score (F1 by default)."""
    grid = thresholds or [round(0.10 + 0.05 * i, 2) for i in range(17)]
    best_th = 0.5 if 0.5 in grid else float(grid[len(grid) // 2])
    best_metrics = compute_binary_metrics(probs, targets, threshold=best_th)
    best_score = _f_beta(best_metrics["precision"], best_metrics["recall"], beta)

    for th in grid:
        metrics = compute_binary_metrics(probs, targets, threshold=th)
        score = _f_beta(metrics["precision"], metrics["recall"], beta)
        if score > best_score:
            best_th = float(th)
            best_metrics = metrics
            best_score = score
    return best_th, best_metrics


def save_error_gallery(
    samples: list[dict[str, Any]],
    out_path: str | Path,
    threshold: float = 0.5,
    max_items: int = 6,
) -> Path:
    """Render a 4-column visual gallery (Before | After | GT | Pred) of worst FP/FN tiles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranked = sorted(
        samples, key=lambda s: float(s.get("error_rate", 0.0)), reverse=True
    )[:max_items]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not ranked:
        fig, ax = plt.subplots(1, 1, figsize=(6, 2))
        ax.text(
            0.5, 0.5, "No samples available for error gallery", ha="center", va="center"
        )
        ax.axis("off")
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return out

    n = len(ranked)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    titles = ["Before", "After", "Ground Truth", f"Pred (th={threshold:.2f})"]
    for row_idx, item in enumerate(ranked):
        before_rgb = np.clip(np.transpose(item["before"][:3], (1, 2, 0)), 0.0, 1.0)
        after_rgb = np.clip(np.transpose(item["after"][:3], (1, 2, 0)), 0.0, 1.0)
        gt = item["gt"]
        pred = (item["prob"] >= threshold).astype(np.float32)

        imgs = [before_rgb, after_rgb, gt, pred]
        cmaps = [None, None, "gray", "magma"]
        for col_idx in range(4):
            ax = axes[row_idx, col_idx]
            ax.imshow(imgs[col_idx], cmap=cmaps[col_idx])
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(titles[col_idx], fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(
                    f"{item['tile_id']}\nerr={item['error_rate']:.3f}", fontsize=8
                )

    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def build_unet_model(
    encoder_name: str = "resnet34",
    in_channels: int = 6,
    encoder_weights: str | None = "imagenet",
):
    """Build 6-channel U-Net via segmentation_models_pytorch."""
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=1,
    )


def _bce_dice_loss(logits, targets):
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    smooth = 1.0
    # Batch-level Dice avoids unstable gradients on empty tiles without changes
    inter = (probs * targets).sum(dim=(0, 1, 2, 3))
    denom = probs.sum(dim=(0, 1, 2, 3)) + targets.sum(dim=(0, 1, 2, 3))
    dice_loss = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
    return 0.5 * bce + 0.5 * dice_loss


def train_model(
    manifest_path: str | Path,
    split_path: str | Path,
    track: TrackMode = "buildings",
    encoder: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    encoder_lr_scale: float = 0.2,
    patience: int = 7,
    threshold_beta: float = 0.85,
    out_weights: str | Path = "models/best.pt",
    out_config: str | Path = "models/config.json",
    report_path: str | Path = "reports/train_report.json",
    error_gallery_path: str | Path = "reports/error_gallery.png",
    experiment_name: str = "sat-change-monitor",
    seed: int = 42,
) -> dict[str, Any]:
    """Full training pipeline with MLflow logging, validation threshold sweep, and error gallery."""
    import mlflow
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    np.random.seed(seed)

    normalization: NormMode = "uint8_div255" if track == "buildings" else "s2_div10000"
    train_ds = BitemporalChangeDataset(
        manifest_path,
        split_path,
        split="train",
        track=track,
        normalization=normalization,
        augment=True,
        seed=seed,
    )
    val_ds = BitemporalChangeDataset(
        manifest_path,
        split_path,
        split="val",
        track=track,
        normalization=normalization,
        augment=False,
        seed=seed,
    )
    test_ds = BitemporalChangeDataset(
        manifest_path,
        split_path,
        split="test",
        track=track,
        normalization=normalization,
        augment=False,
        seed=seed,
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(
            f"Empty train ({len(train_ds)}) or val ({len(val_ds)}) dataset for track='{track}'"
        )

    sample_x, _, _ = train_ds[0]
    in_channels = int(sample_x.shape[0])
    tile_size = int(sample_x.shape[1])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=(len(train_ds) >= batch_size),
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = (
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
        if len(test_ds) > 0
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet_model(
        encoder_name=encoder, in_channels=in_channels, encoder_weights=encoder_weights
    ).to(device)
    enc_params = list(model.encoder.parameters()) if hasattr(model, "encoder") else []
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if id(p) not in enc_ids]
    param_groups = (
        [
            {"params": enc_params, "lr": lr * encoder_lr_scale},
            {"params": head_params, "lr": lr},
        ]
        if enc_params
        else [{"params": head_params, "lr": lr}]
    )
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    weights_out = Path(out_weights)
    weights_out.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_experiment(experiment_name)
    best_val_iou = -1.0
    epochs_no_improve = 0

    with mlflow.start_run(run_name=f"unet_{encoder}_{track}_v3"):
        mlflow.log_params(
            {
                "track": track,
                "architecture": "unet",
                "encoder": encoder,
                "in_channels": in_channels,
                "tile_size": tile_size,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "encoder_lr_scale": encoder_lr_scale,
                "weight_decay": weight_decay,
                "patience": patience,
                "threshold_beta": threshold_beta,
                "exposure_aug": track == "buildings",
                "loss": "bce_batch_dice",
                "device": str(device),
                "train_tiles": len(train_ds),
                "val_tiles": len(val_ds),
                "test_tiles": len(test_ds),
            }
        )

        for epoch in range(1, epochs + 1):
            model.train()
            train_losses: list[float] = []
            for x_b, y_b, _ in train_loader:
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x_b)
                    loss = _bce_dice_loss(logits, y_b)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                train_losses.append(float(loss.item()))
            scheduler.step()

            model.eval()
            val_losses: list[float] = []
            val_probs_list: list[np.ndarray] = []
            val_gt_list: list[np.ndarray] = []
            with torch.no_grad():
                for x_b, y_b, _ in val_loader:
                    x_b = x_b.to(device)
                    y_b = y_b.to(device)
                    logits = model(x_b)
                    val_losses.append(float(_bce_dice_loss(logits, y_b).item()))
                    val_probs_list.append(torch.sigmoid(logits).cpu().numpy())
                    val_gt_list.append(y_b.cpu().numpy())

            val_probs = np.concatenate(val_probs_list, axis=0)
            val_gt = np.concatenate(val_gt_list, axis=0)
            val_m = compute_binary_metrics(val_probs, val_gt, threshold=0.5)
            avg_train_loss = float(np.mean(train_losses))
            avg_val_loss = float(np.mean(val_losses))

            mlflow.log_metrics(
                {
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "val_iou": val_m["iou"],
                    "val_f1": val_m["f1"],
                    "val_precision": val_m["precision"],
                    "val_recall": val_m["recall"],
                },
                step=epoch,
            )

            if val_m["iou"] > best_val_iou + 1e-4:
                best_val_iou = val_m["iou"]
                epochs_no_improve = 0
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "encoder": encoder,
                        "in_channels": in_channels,
                        "tile_size": tile_size,
                        "track": track,
                        "normalization": normalization,
                    },
                    weights_out,
                )
            else:
                epochs_no_improve += 1
                if patience > 0 and epochs_no_improve >= patience:
                    break

        # Reload best checkpoint for threshold sweep & test evaluation
        ckpt = torch.load(weights_out, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        val_probs_list, val_gt_list = [], []
        with torch.no_grad():
            for x_b, y_b, _ in val_loader:
                probs = torch.sigmoid(model(x_b.to(device))).cpu().numpy()
                val_probs_list.append(probs)
                val_gt_list.append(y_b.numpy())
        best_th, best_val_metrics = sweep_best_threshold(
            np.concatenate(val_probs_list, axis=0),
            np.concatenate(val_gt_list, axis=0),
            thresholds=[round(0.35 + 0.05 * i, 2) for i in range(11)],
            beta=threshold_beta,
        )
        mlflow.log_metrics(
            {
                "best_threshold": best_th,
                "best_val_f1": best_val_metrics["f1"],
                "best_val_iou": best_val_metrics["iou"],
            }
        )

        # Evaluate on test (or val if test is empty) and build error gallery
        eval_loader = test_loader if test_loader is not None else val_loader
        eval_probs_list, eval_gt_list = [], []
        gallery_samples: list[dict[str, Any]] = []
        half_c = in_channels // 2
        with torch.no_grad():
            for x_b, y_b, tile_ids in eval_loader:
                probs = torch.sigmoid(model(x_b.to(device))).cpu().numpy()
                eval_probs_list.append(probs)
                eval_gt_list.append(y_b.numpy())
                x_np = x_b.numpy()
                y_np = y_b.numpy()
                for i, tid in enumerate(tile_ids):
                    pred_bin = (probs[i, 0] >= best_th).astype(np.uint8)
                    gt_bin = (y_np[i, 0] >= 0.5).astype(np.uint8)
                    err_rate = float(np.mean(pred_bin != gt_bin))
                    gallery_samples.append(
                        {
                            "tile_id": tid,
                            "before": x_np[i, :half_c],
                            "after": x_np[i, half_c:],
                            "gt": gt_bin,
                            "prob": probs[i, 0],
                            "error_rate": err_rate,
                        }
                    )

        test_metrics = compute_binary_metrics(
            np.concatenate(eval_probs_list, axis=0),
            np.concatenate(eval_gt_list, axis=0),
            threshold=best_th,
        )
        mlflow.log_metrics(
            {
                "test_iou": test_metrics["iou"],
                "test_f1": test_metrics["f1"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
            }
        )

        gallery_out = save_error_gallery(
            gallery_samples, error_gallery_path, threshold=best_th
        )

        cfg = ModelConfig(
            mode=track,
            architecture="unet",
            encoder=encoder,
            in_channels=in_channels,
            tile_size=tile_size,
            threshold=best_th,
            normalization=normalization,
            weights_path=str(weights_out).replace("\\", "/"),
        )
        cfg_out = Path(out_config)
        cfg_out.parent.mkdir(parents=True, exist_ok=True)
        cfg_out.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

        mlflow.log_artifact(str(cfg_out))
        mlflow.log_artifact(str(gallery_out))

        report: dict[str, Any] = {
            "track": track,
            "architecture": "unet",
            "encoder": encoder,
            "encoder_weights": encoder_weights,
            "in_channels": in_channels,
            "tile_size": tile_size,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "encoder_lr_scale": encoder_lr_scale,
            "patience": patience,
            "threshold_beta": threshold_beta,
            "seed": seed,
            "device": str(device),
            "datasets": {
                "train_tiles": len(train_ds),
                "val_tiles": len(val_ds),
                "test_tiles": len(test_ds),
                "used_for_test": "test" if test_loader is not None else "val",
            },
            "best_threshold": best_th,
            "best_val_iou": round(float(best_val_iou), 4),
            "val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "artifacts": {
                "weights_path": str(weights_out).replace("\\", "/"),
                "config_path": str(out_config).replace("\\", "/"),
                "error_gallery": str(error_gallery_path).replace("\\", "/"),
                "report_path": str(report_path).replace("\\", "/"),
            },
            "inputs": {
                "manifest": Path(manifest_path).as_posix(),
                "split": Path(split_path).as_posix(),
            },
        }
        report_out = Path(report_path)
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        mlflow.log_artifact(str(report_out))

    return {
        "best_threshold": best_th,
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "weights_path": str(weights_out),
        "config_path": str(out_config),
        "report_path": str(report_path),
        "error_gallery": str(error_gallery_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train U-Net change detection model with MLflow."
    )
    parser.add_argument("--manifest", required=True, help="Path to manifest.csv")
    parser.add_argument("--split", required=True, help="Path to split.csv")
    parser.add_argument(
        "--track", default="buildings", choices=["buildings", "landscape"]
    )
    parser.add_argument("--encoder", default="resnet34")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--encoder-lr-scale", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--threshold-beta", type=float, default=0.85)
    parser.add_argument("--out-weights", default="models/best.pt")
    parser.add_argument("--out-config", default="models/config.json")
    parser.add_argument("--report", default="reports/train_report.json")
    parser.add_argument("--error-gallery", default="reports/error_gallery.png")
    parser.add_argument("--experiment", default="sat-change-monitor")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = train_model(
        manifest_path=args.manifest,
        split_path=args.split,
        track=args.track,
        encoder=args.encoder,
        encoder_weights=None if args.no_pretrained else "imagenet",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        encoder_lr_scale=args.encoder_lr_scale,
        patience=args.patience,
        threshold_beta=args.threshold_beta,
        out_weights=args.out_weights,
        out_config=args.out_config,
        report_path=args.report,
        error_gallery_path=args.error_gallery,
        experiment_name=args.experiment,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
