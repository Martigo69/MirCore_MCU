"""Export mir-core BockTCN into faithful MCU C++ arrays.

This script exports every tensor required by the C++ runtime in
src/mir_core_mcu/models/bock_tcn/bock_tcn_mcu_infer.cpp. It does not create trained weights. Without a
checkpoint it refuses to export random initialization unless
--allow-random-init is passed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Iterable


def _format_array(values: Iterable[float], per_line: int = 8) -> str:
    vals = [f"{float(v):.9g}f" for v in values]
    if not vals:
        return ""
    lines = []
    for i in range(0, len(vals), per_line):
        lines.append("    " + ", ".join(vals[i : i + per_line]))
    return ",\n".join(lines)


def _write_array(name: str, size_expr: str, values: Iterable[float]) -> str:
    body = _format_array(values)
    return f"const float {name}[{size_expr}] = {{\n{body}\n}};\n"


def _clean_state_dict(raw):
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    cleaned = {}
    for key, value in state.items():
        for prefix in ("model.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mir-core", default="python_reference", help="Path containing the mir_core Python package")
    parser.add_argument(
        "--checkpoint",
        default="python_reference/mir_core/checkpoints/bocktcn/baseline.pkl",
        help="BockTCN checkpoint. Default: bundled python_reference bocktcn/baseline.pkl",
    )
    parser.add_argument("--out", default="generated/bock_tcn", help="Output directory")
    parser.add_argument("--allow-random-init", action="store_true")
    args = parser.parse_args()

    mir_core_path = pathlib.Path(args.mir_core).resolve()
    checkpoint_path = pathlib.Path(args.checkpoint)
    sys.path.insert(0, str(mir_core_path))

    try:
        import torch
        from mir_core.models.bock_tcn.tcn import BockTCN
    except Exception as exc:  # pragma: no cover - command-line guard
        raise SystemExit(f"Could not import mir-core/PyTorch: {exc!r}")

    has_checkpoint = checkpoint_path.exists()
    if not has_checkpoint and not args.allow_random_init:
        raise SystemExit(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Put your trained BockTCN weights there, pass --checkpoint, or use "
            "--allow-random-init only for build/integration testing."
        )

    model = BockTCN(include_downbeats=True, include_tempo=False)
    model.eval()

    checkpoint_status = "random_initialization"
    missing = []
    unexpected = []
    if has_checkpoint:
        raw = torch.load(checkpoint_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(_clean_state_dict(raw), strict=False)
        checkpoint_status = "checkpoint_loaded"
        if missing or unexpected:
            print("Warning: checkpoint did not match strictly.")
            print("Missing:", missing)
            print("Unexpected:", unexpected)

    sd = model.state_dict()
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    residual_w = []
    residual_b = []
    conv1_w = []
    conv1_b = []
    conv2_w = []
    conv2_b = []
    conv3_w = []
    conv3_b = []
    for idx in range(11):
        prefix = f"tcn.tcn_layers.tcn_{idx}"
        residual_w.append(sd[f"{prefix}.res.weight"].contiguous().flatten())
        residual_b.append(sd[f"{prefix}.res.bias"].contiguous())
        conv1_w.append(sd[f"{prefix}.conv_1.weight"].contiguous().flatten())
        conv1_b.append(sd[f"{prefix}.conv_1.bias"].contiguous())
        conv2_w.append(sd[f"{prefix}.conv_2.weight"].contiguous().flatten())
        conv2_b.append(sd[f"{prefix}.conv_2.bias"].contiguous())
        conv3_w.append(sd[f"{prefix}.conv_3.weight"].contiguous().flatten())
        conv3_b.append(sd[f"{prefix}.conv_3.bias"].contiguous())

    beat_w = sd["beats_dense.weight"][0].contiguous()
    beat_b = sd["beats_dense.bias"].contiguous()
    checkpoint_missing_downbeat = any(key.startswith("downbeats_dense.") for key in missing)
    down_w = sd.get("downbeats_dense.weight")
    down_b = sd.get("downbeats_dense.bias")
    if down_w is None or checkpoint_missing_downbeat:
        down_w = torch.zeros_like(beat_w)
        down_b = torch.zeros_like(beat_b)
    else:
        down_w = down_w[0].contiguous()
        down_b = down_b.contiguous()

    source = [
        '#include "bock_tcn_mcu_model.h"',
        "",
        "namespace bock_tcn_mcu_model {",
        "",
        _write_array("kConv1Weight", "kFilters * 3 * 3", sd["conv_1.weight"].contiguous().flatten().tolist()),
        _write_array("kConv1Bias", "kFilters", sd["conv_1.bias"].contiguous().tolist()),
        _write_array("kConv2Weight", "kFilters * kFilters * 3 * 3", sd["conv_2.weight"].contiguous().flatten().tolist()),
        _write_array("kConv2Bias", "kFilters", sd["conv_2.bias"].contiguous().tolist()),
        _write_array("kConv3Weight", "kFilters * kFilters * 8", sd["conv_3.weight"].contiguous().flatten().tolist()),
        _write_array("kConv3Bias", "kFilters", sd["conv_3.bias"].contiguous().tolist()),
        _write_array("kTcnResWeight", "kTcnLayers * kFilters * kFilters", torch.cat(residual_w).tolist()),
        _write_array("kTcnResBias", "kTcnLayers * kFilters", torch.cat(residual_b).tolist()),
        _write_array("kTcnConv1Weight", "kTcnLayers * kFilters * kFilters * kTcnKernel", torch.cat(conv1_w).tolist()),
        _write_array("kTcnConv1Bias", "kTcnLayers * kFilters", torch.cat(conv1_b).tolist()),
        _write_array("kTcnConv2Weight", "kTcnLayers * kFilters * kFilters * kTcnKernel", torch.cat(conv2_w).tolist()),
        _write_array("kTcnConv2Bias", "kTcnLayers * kFilters", torch.cat(conv2_b).tolist()),
        _write_array("kTcnConv3Weight", "kTcnLayers * kFilters * (2 * kFilters)", torch.cat(conv3_w).tolist()),
        _write_array("kTcnConv3Bias", "kTcnLayers * kFilters", torch.cat(conv3_b).tolist()),
        _write_array("kBeatDenseWeight", "kFilters", beat_w.tolist()),
        _write_array("kBeatDenseBias", "1", beat_b.tolist()),
        _write_array("kDownbeatDenseWeight", "kFilters", down_w.tolist()),
        _write_array("kDownbeatDenseBias", "1", down_b.tolist()),
        "}  // namespace bock_tcn_mcu_model",
        "",
    ]
    (out_dir / "bock_tcn_mcu_model.cpp").write_text("\n".join(source), encoding="ascii")

    manifest = {
        "model": "mir_core.models.bock_tcn.BockTCN",
        "status": checkpoint_status,
        "trained": has_checkpoint,
        "checkpoint": str(checkpoint_path.resolve()) if has_checkpoint else None,
        "input": {
            "shape": [128, 81],
            "meaning": "128 frames of 81-band log-magnitude features",
        },
        "output": {
            "shape": [124, 2],
            "channels": ["beat", "downbeat"],
        },
        "architecture": {
            "conv_frontend": ["conv2d_3x3_valid", "maxpool_1x3", "conv2d_3x3_valid", "maxpool_1x3", "conv2d_1x8_valid"],
            "filters": 16,
            "tcn_layers": 11,
            "tcn_kernel": 5,
            "dilations": [2**i for i in range(11)],
            "matches_mir_core_file": "mir_core/models/bock_tcn/tcn.py",
        },
        "warning": None if has_checkpoint else "Random initialized weights are not useful for beat detection.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote faithful BockTCN MCU artifacts to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
