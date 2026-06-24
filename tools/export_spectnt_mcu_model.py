"""Export mir-core SpecTNT checkpoint tensors into C++ arrays."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Iterable


def _clean_key(key: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]", "_", key)


def _format_array(values: Iterable[float], per_line: int = 8) -> str:
    vals = [f"{float(v):.9g}f" for v in values]
    return ",\n".join(
        "    " + ", ".join(vals[i : i + per_line])
        for i in range(0, len(vals), per_line)
    )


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
    parser.add_argument("--mir-core", default="python_reference")
    parser.add_argument("--checkpoint", default="checkpoints/spectnt.pt")
    parser.add_argument("--out", default="generated/spectnt")
    parser.add_argument("--allow-random-init", action="store_true")
    args = parser.parse_args()

    mir_core_path = pathlib.Path(args.mir_core).resolve()
    checkpoint_path = pathlib.Path(args.checkpoint)
    sys.path.insert(0, str(mir_core_path))

    try:
        import torch
        from mir_core.models.spectnt import SpecTNT
    except Exception as exc:
        raise SystemExit(f"Could not import mir-core/PyTorch: {exc!r}")

    has_checkpoint = checkpoint_path.exists()
    if not has_checkpoint and not args.allow_random_init:
        raise SystemExit(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Put SpecTNT weights there, pass --checkpoint, or use --allow-random-init "
            "only for build testing."
        )

    model = SpecTNT()
    model.eval()
    status = "random_initialization"
    missing = []
    unexpected = []
    if has_checkpoint:
        raw = torch.load(checkpoint_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(_clean_state_dict(raw), strict=False)
        status = "checkpoint_loaded"

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()

    declarations = ["#pragma once", "", "namespace spectnt_mcu_model {", ""]
    definitions = ['#include "spectnt_mcu_model.h"', "", "namespace spectnt_mcu_model {", ""]
    manifest_tensors = {}

    for key, tensor in sd.items():
        name = "k" + _clean_key(key)
        flat = tensor.detach().cpu().contiguous().flatten().tolist()
        declarations.append(f"extern const float {name}[{len(flat)}];")
        definitions.append(f"const float {name}[{len(flat)}] = {{\n{_format_array(flat)}\n}};")
        manifest_tensors[key] = {
            "array": name,
            "shape": list(tensor.shape),
            "size": len(flat),
        }

    declarations.extend(["", "}  // namespace spectnt_mcu_model", ""])
    definitions.extend(["", "}  // namespace spectnt_mcu_model", ""])
    (out_dir / "spectnt_mcu_model.h").write_text("\n".join(declarations), encoding="ascii")
    (out_dir / "spectnt_mcu_model.cpp").write_text("\n\n".join(definitions), encoding="ascii")
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model": "mir_core.models.spectnt.SpecTNT",
                "status": status,
                "trained": has_checkpoint,
                "checkpoint": str(checkpoint_path.resolve()) if has_checkpoint else None,
                "missing": list(missing),
                "unexpected": list(unexpected),
                "tensors": manifest_tensors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote SpecTNT MCU tensors to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
