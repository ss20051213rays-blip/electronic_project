import argparse
import sys

from datasets import trackNetDataset
from general import validate
from model import BallTrackerNet

try:
    import torch
except ImportError:
    torch = None


def resolve_device(device_arg: str = "auto"):
    req = (device_arg or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a TrackNet checkpoint on validation CSV")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .pt weights")
    parser.add_argument("--dataset_dir", type=str, default="./datasets/trackNet", help="Dataset directory")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, mps, cpu")
    parser.add_argument("--grayscale", dest="grayscale", action="store_true", help="Convert inputs to 3-ch R=G=B gray")
    parser.add_argument("--no_grayscale", dest="grayscale", action="store_false", help="Keep original RGB inputs")
    parser.set_defaults(grayscale=True)
    parser.add_argument("--min_dist", type=float, default=5.0, help="TP pixel distance threshold")
    parser.add_argument("--conf_threshold", type=int, default=100, help="Peak confidence threshold")
    args = parser.parse_args()

    if torch is None:
        print("[Error] PyTorch is required for test.py")
        sys.exit(1)

    device = resolve_device(args.device)
    num_workers = 0 if (sys.platform == "darwin" or device.type == "mps") else 2
    val_dataset = trackNetDataset("val", dataset_dir=args.dataset_dir, grayscale=args.grayscale, augment=False)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    loaded = torch.load(args.model_path, map_location=device, weights_only=False)
    if isinstance(loaded, torch.nn.Module):
        model = loaded.to(device)
    else:
        model = BallTrackerNet().to(device)
        state = loaded["model_state_dict"] if isinstance(loaded, dict) and "model_state_dict" in loaded else loaded
        model.load_state_dict(state)

    details = validate(
        model,
        val_loader,
        device,
        epoch=-1,
        min_dist=args.min_dist,
        conf_threshold=args.conf_threshold,
        return_details=True,
    )
    print(
        f"[Result] Precision={details['precision']:.4f} Recall={details['recall']:.4f} "
        f"F1={details['f1']:.4f} MeanErr={details['mean_err_px']:.2f}px RMSE={details['rmse_px']:.2f}px"
    )
