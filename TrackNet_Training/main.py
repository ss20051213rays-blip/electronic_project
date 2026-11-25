import argparse
import csv
import json
import os
import sys
from pathlib import Path

from datasets import compute_mix_sample_weights, trackNetDataset
from general import train, validate
from model import BallTrackerNet

try:
    import torch
    import torch.optim as optim
except ImportError:
    torch = None
    optim = None


class _NoOpWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def close(self):
        pass


def _create_tb_writer(tb_path: str):
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(tb_path)
    except Exception:
        try:
            from tensorboardX import SummaryWriter

            return SummaryWriter(tb_path)
        except Exception:
            return _NoOpWriter()


def resolve_device(device_arg: str = "auto"):
    """Select compute device: auto prefers CUDA -> Apple MPS -> CPU."""
    if torch is None:
        raise RuntimeError("PyTorch is required to resolve training device.")
    req = (device_arg or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def _save_state_and_checkpoint(
    model,
    optimizer,
    epoch: int,
    best_f1: float,
    model_path: str,
    ckpt_path: str | None = None,
    is_structured_pruned: bool = False,
):
    if is_structured_pruned:
        torch.save(model, model_path)
    else:
        torch.save(model.state_dict(), model_path)

    if ckpt_path is not None:
        payload = {
            "epoch": epoch,
            "best_f1": float(best_f1),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "is_structured_pruned": is_structured_pruned,
        }
        if not is_structured_pruned:
            payload["model_state_dict"] = model.state_dict()
        torch.save(payload, ckpt_path)


def main():
    parser = argparse.ArgumentParser(description="Stage 2 TrackNet Grayscale Domain-Adaptation Training")
    parser.add_argument("--dataset_dir", type=str, default="./datasets/trackNet", help="Prepared dataset folder")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--exp_id", type=str, default="mono_finetune", help="Experiment name under ./exps/")
    parser.add_argument("--num_epochs", type=int, default=30, help="Total training epochs")
    parser.add_argument("--optimizer", type=str, default="adadelta", choices=["adamw", "adadelta"], help="Optimizer")
    parser.add_argument("--lr", type=float, default=0.5, help="Learning rate (use 0.5 for adadelta, 1e-5 for adamw)")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--val_intervals", type=int, default=1, help="Run validation every N epochs")
    parser.add_argument("--steps_per_epoch", type=int, default=0, help="Max steps per epoch (0 = full epoch)")
    parser.add_argument("--early_stop_patience", type=int, default=8, help="Stop after N unimproved validations (0=off)")
    parser.add_argument("--num_workers", type=int, default=-1, help="DataLoader workers (-1 = auto safe default)")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, mps, cpu")
    parser.add_argument("--pretrained", type=str, default="", help="Initial weights (.pt) for fine-tuning")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint or state_dict (.pt) to resume from")
    parser.add_argument("--grayscale", dest="grayscale", action="store_true", help="Convert frames to 3-ch R=G=B gray")
    parser.add_argument("--no_grayscale", dest="grayscale", action="store_false", help="Keep original RGB channels")
    parser.set_defaults(grayscale=True)
    parser.add_argument("--augment", dest="augment", action="store_true", help="Enable train grayscale augmentations")
    parser.add_argument("--no_augment", dest="augment", action="store_false", help="Disable augmentations")
    parser.set_defaults(augment=True)
    parser.add_argument("--amp", dest="amp", action="store_true", help="Enable CUDA AMP (BF16/FP16) mixed precision")
    parser.add_argument("--no_amp", dest="amp", action="store_false", help="Disable CUDA AMP mixed precision")
    parser.set_defaults(amp=True)
    parser.add_argument("--mix_self_ratio", type=float, default=0.5, help="Target fraction for self_source in mixed batches")
    parser.add_argument("--self_source", type=str, default="mono_self", help="Source label for self-recorded clips")
    parser.add_argument("--min_dist", type=float, default=5.0, help="Validation TP pixel threshold")
    parser.add_argument("--conf_threshold", type=int, default=100, help="Validation peak confidence threshold")
    parser.add_argument("--structured_prune", type=float, default=0.0, help="Disabled for Stage 2 unless --allow_unsafe_prune")
    parser.add_argument("--allow_unsafe_prune", action="store_true", help="Explicitly allow structured pruning")
    args = parser.parse_args()

    if args.structured_prune > 0 and not args.allow_unsafe_prune:
        print("[Error] Stage 2 forbids structured pruning (--structured_prune > 0). Omit it or pass --allow_unsafe_prune.")
        sys.exit(2)

    if torch is None:
        print("[Error] PyTorch is not installed in this Python environment.")
        sys.exit(1)

    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    if args.num_workers >= 0:
        num_workers = args.num_workers
    else:
        num_workers = 0 if (sys.platform == "darwin" or device.type == "mps") else 2
    pin_memory = device.type == "cuda"
    persistent_workers = num_workers > 0
    print(f"[Info] Using device: {device} | grayscale={args.grayscale} | augment={args.augment} | amp={use_amp} | workers={num_workers}")

    train_dataset = trackNetDataset(
        "train",
        dataset_dir=args.dataset_dir,
        grayscale=args.grayscale,
        augment=args.augment,
    )
    val_dataset = trackNetDataset(
        "val",
        dataset_dir=args.dataset_dir,
        grayscale=args.grayscale,
        augment=False,
    )

    sample_weights = compute_mix_sample_weights(
        train_dataset.rows,
        self_source=args.self_source,
        self_ratio=args.mix_self_ratio,
    )
    has_mixed_sources = any(r.get("source") == args.self_source for r in train_dataset.rows) and any(
        r.get("source") != args.self_source for r in train_dataset.rows
    )
    if has_mixed_sources and 0.0 < args.mix_self_ratio < 1.0:
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_dataset),
            replacement=True,
        )
        print(f"[Info] Mixed-domain WeightedRandomSampler active (target {args.self_source} ratio = {args.mix_self_ratio:.2f})")
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
    else:
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    model = BallTrackerNet().to(device)
    is_structured_pruned = False
    start_epoch = 1
    val_best_metric = -1.0
    resume_opt_state = None

    if args.pretrained:
        if not os.path.exists(args.pretrained):
            raise FileNotFoundError(f"Pretrained weights not found: {args.pretrained}")
        print(f"[Info] Loading pretrained weights from {args.pretrained}...")
        loaded = torch.load(args.pretrained, map_location=device, weights_only=False)
        if isinstance(loaded, torch.nn.Module):
            model = loaded.to(device)
            is_structured_pruned = True
        else:
            model.load_state_dict(loaded)

    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        print(f"[Info] Resuming from {args.resume}...")
        state = torch.load(args.resume, map_location=device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
            resume_opt_state = state.get("optimizer_state_dict")
            start_epoch = int(state.get("epoch", 0)) + 1
            val_best_metric = float(state.get("best_f1", -1.0))
        elif isinstance(state, torch.nn.Module):
            model = state.to(device)
            is_structured_pruned = True
        else:
            model.load_state_dict(state)

    if args.optimizer == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.Adadelta(model.parameters(), lr=args.lr)

    if resume_opt_state is not None:
        optimizer.load_state_dict(resume_opt_state)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    exps_path = Path("./exps") / args.exp_id
    tb_path = exps_path / "plots"
    tb_path.mkdir(parents=True, exist_ok=True)
    log_writer = _create_tb_writer(str(tb_path))

    model_last_path = str(exps_path / "model_last.pt")
    model_best_path = str(exps_path / "model_best.pt")
    ckpt_last_path = str(exps_path / "checkpoint_last.pt")
    metrics_csv_path = exps_path / "metrics.csv"

    with open(exps_path / "train_config.json", mode="w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    csv_exists = metrics_csv_path.exists()
    metrics_file = open(metrics_csv_path, mode="a", encoding="utf-8", newline="")
    metrics_writer = csv.DictWriter(
        metrics_file,
        fieldnames=[
            "epoch",
            "lr",
            "train_loss",
            "val_loss",
            "precision",
            "recall",
            "f1",
            "mean_err_px",
            "rmse_px",
            "tp",
            "fp",
            "tn",
            "fn",
        ],
        lineterminator="\n",
    )
    if not csv_exists:
        metrics_writer.writeheader()
        metrics_file.flush()

    # Epoch-0 baseline validation before gradient updates (skipped when resuming mid-run)
    if start_epoch == 1 and len(val_dataset) > 0:
        base_metrics = validate(
            model,
            val_loader,
            device,
            epoch=0,
            min_dist=args.min_dist,
            conf_threshold=args.conf_threshold,
            return_details=True,
            use_amp=use_amp,
        )
        metrics_writer.writerow(
            {
                "epoch": 0,
                "lr": f"{optimizer.param_groups[0]['lr']:.6g}",
                "train_loss": "",
                "val_loss": f"{base_metrics['loss']:.6f}",
                "precision": f"{base_metrics['precision']:.6f}",
                "recall": f"{base_metrics['recall']:.6f}",
                "f1": f"{base_metrics['f1']:.6f}",
                "mean_err_px": f"{base_metrics['mean_err_px']:.4f}",
                "rmse_px": f"{base_metrics['rmse_px']:.4f}",
                "tp": base_metrics["tp"],
                "fp": base_metrics["fp"],
                "tn": base_metrics["tn"],
                "fn": base_metrics["fn"],
            }
        )
        metrics_file.flush()
        val_best_metric = base_metrics["f1"]
        _save_state_and_checkpoint(
            model,
            optimizer,
            0,
            val_best_metric,
            model_best_path,
            ckpt_last_path,
            is_structured_pruned=is_structured_pruned,
        )

    no_improve_count = 0
    last_completed_epoch = start_epoch - 1

    try:
        for epoch in range(start_epoch, args.num_epochs + 1):
            train_loss = train(model, train_loader, optimizer, device, epoch, max_iters=args.steps_per_epoch, use_amp=use_amp)
            current_lr = float(optimizer.param_groups[0]["lr"])
            print(f"Train epoch={epoch} | loss={train_loss:.5f} | lr={current_lr:.6g}")
            log_writer.add_scalar("Train/training_loss", train_loss, epoch)
            log_writer.add_scalar("Train/lr", current_lr, epoch)

            row_out = {
                "epoch": epoch,
                "lr": f"{current_lr:.6g}",
                "train_loss": f"{train_loss:.6f}",
                "val_loss": "",
                "precision": "",
                "recall": "",
                "f1": "",
                "mean_err_px": "",
                "rmse_px": "",
                "tp": "",
                "fp": "",
                "tn": "",
                "fn": "",
            }

            if len(val_dataset) > 0 and (epoch % args.val_intervals == 0 or epoch == args.num_epochs):
                val_metrics = validate(
                    model,
                    val_loader,
                    device,
                    epoch=epoch,
                    min_dist=args.min_dist,
                    conf_threshold=args.conf_threshold,
                    return_details=True,
                    use_amp=use_amp,
                )
                f1 = val_metrics["f1"]
                scheduler.step(f1)

                log_writer.add_scalar("Val/loss", val_metrics["loss"], epoch)
                log_writer.add_scalar("Val/precision", val_metrics["precision"], epoch)
                log_writer.add_scalar("Val/recall", val_metrics["recall"], epoch)
                log_writer.add_scalar("Val/f1", f1, epoch)

                row_out.update(
                    {
                        "val_loss": f"{val_metrics['loss']:.6f}",
                        "precision": f"{val_metrics['precision']:.6f}",
                        "recall": f"{val_metrics['recall']:.6f}",
                        "f1": f"{f1:.6f}",
                        "mean_err_px": f"{val_metrics['mean_err_px']:.4f}",
                        "rmse_px": f"{val_metrics['rmse_px']:.4f}",
                        "tp": val_metrics["tp"],
                        "fp": val_metrics["fp"],
                        "tn": val_metrics["tn"],
                        "fn": val_metrics["fn"],
                    }
                )

                if f1 > val_best_metric:
                    val_best_metric = f1
                    no_improve_count = 0
                    _save_state_and_checkpoint(
                        model,
                        optimizer,
                        epoch,
                        val_best_metric,
                        model_best_path,
                        ckpt_path=None,
                        is_structured_pruned=is_structured_pruned,
                    )
                    print(f"[Info] Saved new best model (F1={val_best_metric:.4f}) -> {model_best_path}")
                else:
                    no_improve_count += 1

            metrics_writer.writerow(row_out)
            metrics_file.flush()

            last_completed_epoch = epoch
            _save_state_and_checkpoint(
                model,
                optimizer,
                epoch,
                val_best_metric,
                model_last_path,
                ckpt_last_path,
                is_structured_pruned=is_structured_pruned,
            )

            if args.early_stop_patience > 0 and no_improve_count >= args.early_stop_patience:
                print(f"[Info] Early stopping triggered after {no_improve_count} unimproved validations.")
                break

    except KeyboardInterrupt:
        print("\n[Info] Training interrupted by user (Ctrl+C). Saving checkpoint safely...")
        _save_state_and_checkpoint(
            model,
            optimizer,
            last_completed_epoch,
            val_best_metric,
            model_last_path,
            ckpt_last_path,
            is_structured_pruned=is_structured_pruned,
        )
        print(f"[Info] Resume later with: --resume {ckpt_last_path}")
    finally:
        metrics_file.close()
        log_writer.close()


if __name__ == "__main__":
    main()
