"""Rebuild the double-click version from the published binary packs. No extra dependencies."""

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wrap(seed):
    path = ROOT / "build" / "trails" / str(seed)
    index = (path / "index.js").read_text(encoding="utf8")
    meta = json.loads(index.split("=", 1)[1].strip().removesuffix(";"))
    for name, length, _ in meta["groups"]:
        blob = (path / f"{name}.bin").read_bytes()
        if len(blob) != length:
            raise ValueError(f"Truncated file {seed}/{name}")
        (path / f"{name}.js").write_bytes(b'document.currentScript.mesh="' + base64.b64encode(blob) + b'";\n')


if __name__ == "__main__":
    for k in [2, 6, 8, 12, 42, 211]:
        wrap(k)
        print(k, "ready")
