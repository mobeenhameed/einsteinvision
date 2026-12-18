"""Merge all det_*.json files under outputs/scene1/blender_frames into one JSON."""

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    src = root / "outputs" / "scene3" / "blender_frames"
    out = root / "outputs" / "scene3" / "blender_frames_merged.json"

    files = sorted(src.glob("det_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    if not files:
        raise SystemExit(f"No det_*.json files found in {src}")

    frames = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            frames.append(json.load(f))

    payload = {
        "source_dir": str(src),
        "n_frames": len(frames),
        "frames": frames,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Merged {len(frames)} files -> {out}")


if __name__ == "__main__":
    main()
