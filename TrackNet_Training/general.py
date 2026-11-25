import math
import numpy as np
import cv2

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None


class _SimpleProgress:
    """Fallback progress wrapper when tqdm is unavailable."""

    def __init__(self, iterable):
        self._iterable = iterable

    def __iter__(self):
        return iter(self._iterable)

    def set_postfix(self, *args, **kwargs):
        pass


def _progress(iterable, **kwargs):
    if _tqdm is not None:
        return _tqdm(iterable, **kwargs)
    return _SimpleProgress(iterable)


def postprocess(
    feature_map,
    scale=2,
    conf_threshold=100,
    method="peak",
    shape=(360, 640),
):
    """
    Decode TrackNet predicted argmax heatmap into original image coordinates.

    Args:
        feature_map: 1D (H*W,) or 2D (H, W) array with class scores in [0, 255].
        scale: Spatial scale factor from heatmap resolution (640x360) to input resolution (1280x720).
        conf_threshold: Minimum peak confidence (0..255) required to emit a detection.
        method: 'peak' (argmax pixel via cv2.minMaxLoc, matching TrackNetDetector) or 'hough'.
        shape: Heatmap (H, W) shape.

    Returns:
        (x, y) float tuple in scaled coordinates, or (None, None) if below threshold.
    """
    fmap = np.asarray(feature_map, dtype=np.float32).reshape(shape)

    if method == "peak":
        max_conf = float(np.max(fmap))
        if max_conf < float(conf_threshold):
            return None, None
        _, _, _, max_loc = cv2.minMaxLoc(fmap)
        cx, cy = max_loc
        return float(cx * scale), float(cy * scale)

    if method == "hough":
        fmap_u8 = np.clip(fmap, 0, 255).astype(np.uint8)
        _, heatmap = cv2.threshold(fmap_u8, int(conf_threshold), 255, cv2.THRESH_BINARY)
        circles = cv2.HoughCircles(
            heatmap,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=1,
            param1=50,
            param2=2,
            minRadius=2,
            maxRadius=7,
        )
        if circles is not None and circles.shape[1] >= 1:
            x = float(circles[0][0][0] * scale)
            y = float(circles[0][0][1] * scale)
            return x, y
        return None, None

    raise ValueError(f"Unsupported postprocess method: {method}")


def _cuda_amp_config(device, use_amp: bool):
    if not (use_amp and torch is not None and hasattr(device, "type") and device.type == "cuda"):
        return False, None
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return True, amp_dtype


def train(model, train_loader, optimizer, device, epoch, max_iters=200, use_amp=False):
    """Run one training epoch (or up to max_iters steps if max_iters > 0)."""
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for train().")

    losses = []
    criterion = nn.CrossEntropyLoss()
    model.train()

    amp_enabled, amp_dtype = _cuda_amp_config(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    loader_len = len(train_loader) if hasattr(train_loader, "__len__") else None
    total = min(loader_len, max_iters) if (loader_len is not None and max_iters > 0) else loader_len
    pbar = _progress(enumerate(train_loader), total=total, desc=f"Train Epoch {epoch}", leave=True)

    for iter_id, batch in pbar:
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            out = model(batch[0].float().to(device))
            gt = batch[1].long().to(device)
            loss = criterion(out, gt)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        loss_val = float(loss.item())
        losses.append(loss_val)
        pbar.set_postfix({"loss": round(loss_val, 4)})

        if max_iters > 0 and (iter_id + 1) >= max_iters:
            break

    return float(np.mean(losses)) if losses else 0.0


def validate(
    model,
    val_loader,
    device,
    epoch,
    min_dist=5.0,
    conf_threshold=100,
    postprocess_method="peak",
    return_details=False,
    use_amp=False,
):
    """Evaluate model on validation dataloader and compute detection + pixel error metrics."""
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for validate().")

    losses = []
    tp = [0, 0, 0, 0]
    fp = [0, 0, 0, 0]
    tn = [0, 0, 0, 0]
    fn = [0, 0, 0, 0]
    tp_errors = []
    all_det_errors = []

    criterion = nn.CrossEntropyLoss()
    model.eval()
    amp_enabled, amp_dtype = _cuda_amp_config(device, use_amp)

    total = len(val_loader) if hasattr(val_loader, "__len__") else None
    pbar = _progress(enumerate(val_loader), total=total, desc=f"Val Epoch {epoch}", leave=False)

    with torch.no_grad():
        for _, batch in pbar:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                out = model(batch[0].float().to(device))
                gt = batch[1].long().to(device)
                loss = criterion(out, gt)
            loss_val = float(loss.item())
            losses.append(loss_val)
            pbar.set_postfix({"loss": round(loss_val, 4)})

            output = out.argmax(dim=1).detach().cpu().numpy()
            for i in range(len(output)):
                x_pred, y_pred = postprocess(
                    output[i],
                    scale=2,
                    conf_threshold=conf_threshold,
                    method=postprocess_method,
                )
                x_gt = float(batch[2][i])
                y_gt = float(batch[3][i])
                vis_raw = int(batch[4][i])
                vis = vis_raw if vis_raw in (0, 1, 2, 3) else (1 if vis_raw > 0 else 0)
                has_valid_gt = (
                    vis != 0
                    and math.isfinite(x_gt)
                    and math.isfinite(y_gt)
                    and x_gt >= 0.0
                    and y_gt >= 0.0
                )

                if x_pred is not None and y_pred is not None:
                    if has_valid_gt:
                        dst = math.hypot(x_pred - x_gt, y_pred - y_gt)
                        all_det_errors.append(dst)
                        if dst < min_dist:
                            tp[vis] += 1
                            tp_errors.append(dst)
                        else:
                            fp[vis] += 1
                    else:
                        fp[vis] += 1
                else:
                    if has_valid_gt:
                        fn[vis] += 1
                    else:
                        tn[vis] += 1

    eps = 1e-15
    tp_sum = sum(tp)
    fp_sum = sum(fp)
    tn_sum = sum(tn)
    fn_sum = sum(fn)
    precision = tp_sum / (tp_sum + fp_sum + eps)
    pos_gt = tp[1] + fp[1] + fn[1] + tp[2] + fp[2] + fn[2] + tp[3] + fp[3] + fn[3]
    recall = tp_sum / (pos_gt + eps)
    f1 = 2.0 * precision * recall / (precision + recall + eps)

    mean_loss = float(np.mean(losses)) if losses else 0.0
    mean_err_px = float(np.mean(tp_errors)) if tp_errors else float("nan")
    rmse_px = float(np.sqrt(np.mean(np.square(tp_errors)))) if tp_errors else float("nan")
    det_mean_err_px = float(np.mean(all_det_errors)) if all_det_errors else float("nan")

    print(
        f"Val epoch={epoch} | loss={mean_loss:.5f} | "
        f"P={precision:.4f} R={recall:.4f} F1={f1:.4f} | "
        f"TP={tp_sum} FP={fp_sum} TN={tn_sum} FN={fn_sum} | "
        f"TP_err={mean_err_px:.2f}px RMSE={rmse_px:.2f}px"
    )

    if return_details:
        return {
            "loss": mean_loss,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "mean_err_px": mean_err_px,
            "rmse_px": rmse_px,
            "det_mean_err_px": det_mean_err_px,
            "tp": tp_sum,
            "fp": fp_sum,
            "tn": tn_sum,
            "fn": fn_sum,
        }
    return mean_loss, float(precision), float(recall), float(f1)
