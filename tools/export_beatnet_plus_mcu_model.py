"""Export packaged mir-core BeatNet+ baseline into MCU C++ arrays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


KEYS = [
    "conv1.weight",
    "conv1.bias",
    "linear0.weight",
    "linear0.bias",
    "lstm.weight_ih_l0",
    "lstm.weight_hh_l0",
    "lstm.bias_ih_l0",
    "lstm.bias_hh_l0",
    "lstm.weight_ih_l1",
    "lstm.weight_hh_l1",
    "lstm.bias_ih_l1",
    "lstm.bias_hh_l1",
    "lstm.weight_ih_l2",
    "lstm.weight_hh_l2",
    "lstm.bias_ih_l2",
    "lstm.bias_hh_l2",
    "lstm.weight_ih_l3",
    "lstm.weight_hh_l3",
    "lstm.bias_ih_l3",
    "lstm.bias_hh_l3",
    "output_linear.weight",
    "output_linear.bias",
]

SYMBOLS = {
    "conv1.weight": "kConv1Weight",
    "conv1.bias": "kConv1Bias",
    "linear0.weight": "kLinear0Weight",
    "linear0.bias": "kLinear0Bias",
    "lstm.weight_ih_l0": "kLstmWeightIhL0",
    "lstm.weight_hh_l0": "kLstmWeightHhL0",
    "lstm.bias_ih_l0": "kLstmBiasIhL0",
    "lstm.bias_hh_l0": "kLstmBiasHhL0",
    "lstm.weight_ih_l1": "kLstmWeightIhL1",
    "lstm.weight_hh_l1": "kLstmWeightHhL1",
    "lstm.bias_ih_l1": "kLstmBiasIhL1",
    "lstm.bias_hh_l1": "kLstmBiasHhL1",
    "lstm.weight_ih_l2": "kLstmWeightIhL2",
    "lstm.weight_hh_l2": "kLstmWeightHhL2",
    "lstm.bias_ih_l2": "kLstmBiasIhL2",
    "lstm.bias_hh_l2": "kLstmBiasHhL2",
    "lstm.weight_ih_l3": "kLstmWeightIhL3",
    "lstm.weight_hh_l3": "kLstmWeightHhL3",
    "lstm.bias_ih_l3": "kLstmBiasIhL3",
    "lstm.bias_hh_l3": "kLstmBiasHhL3",
    "output_linear.weight": "kOutputLinearWeight",
    "output_linear.bias": "kOutputLinearBias",
}


def c_float(value: float) -> str:
    if not np.isfinite(value):
        raise ValueError(f"non-finite value in weights: {value}")
    return f"{value:.9g}f"


def load_arrays(checkpoint: Path) -> dict[str, np.ndarray]:
    try:
        import torch
    except OSError as exc:
        raise SystemExit(
            "PyTorch is installed but Windows blocked one of its DLLs while "
            f"loading it: {exc}\n"
            "Run this script in a Python environment where torch can import successfully."
        ) from exc
    except ImportError as exc:
        raise SystemExit("PyTorch is required to read .pt checkpoints.") from exc

    state = torch.load(checkpoint, map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    cleaned = {}
    for key, value in state.items():
        for prefix in ("model.", "module.", "main_branch."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value

    arrays: dict[str, np.ndarray] = {}
    for key in KEYS:
        if key not in cleaned:
            raise KeyError(f"missing weight {key} in {checkpoint}")
        arrays[key] = cleaned[key].detach().cpu().contiguous().numpy().astype(np.float32)
    return arrays


def write_array(cpp, symbol: str, array: np.ndarray) -> None:
    flat = array.reshape(-1)
    cpp.write(f"alignas(16) const float {symbol}[{flat.size}] = {{\n")
    for start in range(0, flat.size, 8):
        cpp.write("    " + ", ".join(c_float(float(v)) for v in flat[start : start + 8]) + ",\n")
    cpp.write("};\n\n")


def write_header(out_dir: Path, arrays: dict[str, np.ndarray]) -> None:
    with (out_dir / "beatnet_plus_mcu_model.h").open("w", encoding="utf-8", newline="\n") as h:
        h.write("#pragma once\n\n#include <cstddef>\n\nnamespace beatnet_plus_mcu_model {\n\n")
        h.write("constexpr int kInputSize = 288;\n")
        h.write("constexpr int kConvKernel = 10;\n")
        h.write("constexpr int kConvChannels = 2;\n")
        h.write("constexpr int kLinear0In = 278;\n")
        h.write("constexpr int kHiddenSize = 150;\n")
        h.write("constexpr int kLstmLayers = 4;\n")
        h.write("constexpr int kOutputSize = 3;\n\n")
        for key in KEYS:
            shape = ", ".join(str(v) for v in arrays[key].shape)
            h.write(f"// {key}, shape [{shape}]\n")
            h.write(f"extern const float {SYMBOLS[key]}[{arrays[key].size}];\n")
        h.write("\n}  // namespace beatnet_plus_mcu_model\n")


def write_cpp(out_dir: Path, arrays: dict[str, np.ndarray]) -> None:
    with (out_dir / "beatnet_plus_mcu_model.cpp").open("w", encoding="utf-8", newline="\n") as cpp:
        cpp.write('#include "beatnet_plus_mcu_model.h"\n\nnamespace beatnet_plus_mcu_model {\n\n')
        for key in KEYS:
            write_array(cpp, SYMBOLS[key], arrays[key])
        cpp.write("}  // namespace beatnet_plus_mcu_model\n")


def write_manifest(out_dir: Path, checkpoint: Path, arrays: dict[str, np.ndarray]) -> None:
    params = sum(int(array.size) for array in arrays.values())
    manifest = {
        "source_checkpoint": str(checkpoint),
        "architecture": "mir_core.models.beatnet.BeatNetPlusBatch baseline",
        "input_features": 288,
        "output_values": 3,
        "parameter_count": params,
        "weight_bytes_float32": params * 4,
        "tensors": [
            {
                "name": key,
                "symbol": SYMBOLS[key],
                "shape": list(arrays[key].shape),
                "size": int(arrays[key].size),
                "bytes": int(arrays[key].size) * 4,
            }
            for key in KEYS
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("python_reference/mir_core/checkpoints/beatnet_plus/baseline.pt"),
        help="BeatNet+ baseline checkpoint from bundled python_reference.",
    )
    parser.add_argument("--out", type=Path, default=Path("generated/beatnet_plus"))
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    if not checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")

    args.out.mkdir(parents=True, exist_ok=True)
    arrays = load_arrays(checkpoint)
    write_header(args.out, arrays)
    write_cpp(args.out, arrays)
    write_manifest(args.out, checkpoint, arrays)
    print(f"Exported mir-core BeatNet+ baseline to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
