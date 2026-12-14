import sys
from pathlib import Path
import torch

# Add project root to path
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root / "tracknet_pytorch"))

try:
    from model import BallTrackerNet
except ImportError:
    print("Cannot import BallTrackerNet. Make sure tracknet_pytorch is available.")
    sys.exit(1)


def _resolve_cli_path(raw: str, fallback_base: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.exists() or p.parent.exists():
        return p.resolve()
    return (fallback_base / p).resolve()


def export_to_onnx(model_path, onnx_path, use_fp16=False):
    device = "cpu"
    print(f"Loading weights from {model_path}...")
    loaded = torch.load(model_path, map_location=device, weights_only=False)
    if isinstance(loaded, torch.nn.Module):
        print("Detected full model object (e.g. from structural pruning).")
        model = loaded.to(device)
    else:
        print("Detected state_dict. Loading into base BallTrackerNet architecture.")
        state = loaded["model_state_dict"] if isinstance(loaded, dict) and "model_state_dict" in loaded else loaded
        model = BallTrackerNet().to(device)
        model.load_state_dict(state)

    if use_fp16:
        print("Converting model to FP16...")
        model = model.half()

    model.eval()

    # TrackNet takes 3 concatenated frames: [batch_size, 9, 360, 640]
    dummy_input = torch.randn(1, 9, 360, 640, device=device)
    if use_fp16:
        dummy_input = dummy_input.half()

    Path(onnx_path).parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting to ONNX: {onnx_path}...")
    export_kwargs = dict(
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input_frames"],
        output_names=["heatmap"],
        dynamic_axes={
            "input_frames": {0: "batch_size", 2: "height", 3: "width"},
            "heatmap": {0: "batch_size", 2: "spatial_dim"},
        },
    )
    try:
        torch.onnx.export(model, dummy_input, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(onnx_path), **export_kwargs)
    print("ONNX export complete! The model is now ready for hardware acceleration.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="../models/tracknet_full.pt", help="Path to PyTorch weights")
    parser.add_argument("--output", default="../models/tracknet_full.onnx", help="Path to save ONNX model")
    parser.add_argument("--int8", action="store_true", help="Export model to INT8 quantized format for CPU acceleration")
    args = parser.parse_args()

    weights_path = _resolve_cli_path(args.weights, current_dir)
    onnx_path = _resolve_cli_path(args.output, current_dir)

    if args.int8 and not str(onnx_path).endswith("_int8.onnx"):
        onnx_path = onnx_path.with_name(onnx_path.stem + "_int8.onnx")

    # Always export a standard FP32 ONNX first as the base
    base_onnx_path = onnx_path if not args.int8 else onnx_path.with_name(onnx_path.stem.replace("_int8", "") + ".onnx")
    export_to_onnx(weights_path, base_onnx_path, use_fp16=False)

    if args.int8:
        print(f"Applying ONNX Dynamic INT8 Quantization to {base_onnx_path}...")
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(base_onnx_path), str(onnx_path), weight_type=QuantType.QUInt8)
        print(f"INT8 Quantization complete! Model saved to {onnx_path}.")
