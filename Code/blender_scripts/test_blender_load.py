"""
Quick sanity-check script – run inside Blender headless mode:

    blender --background --python test_blender_load.py

Checks:
  1. bpy is importable and reports version
  2. Every expected asset .blend file exists on disk
  3. A single asset (Pedestrain.blend) can actually be appended into the scene
  4. A minimal render (64x64) completes without error
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy

# ---------------------------------------------------------------------------
# Resolve asset directory the same way build_scene.py does
# ---------------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
ASSETS_DIR   = PROJECT_ROOT / "P3Data" / "P3Data" / "Assets"

EXPECTED_ASSETS = {
    "Pedestrain.blend":            ASSETS_DIR / "Pedestrain.blend",
    "StopSign.blend":              ASSETS_DIR / "StopSign.blend",
    "TrafficSignal.blend":         ASSETS_DIR / "TrafficSignal.blend",
    "TrafficConeAndCylinder.blend":ASSETS_DIR / "TrafficConeAndCylinder.blend",
    "Dustbin.blend":               ASSETS_DIR / "Dustbin.blend",
    "SpeedLimitSign.blend":        ASSETS_DIR / "SpeedLimitSign.blend",
    "Vehicles/SedanAndHatchback.blend": ASSETS_DIR / "Vehicles" / "SedanAndHatchback.blend",
    "Vehicles/Truck.blend":        ASSETS_DIR / "Vehicles" / "Truck.blend",
    "Vehicles/Motorcycle.blend":   ASSETS_DIR / "Vehicles" / "Motorcycle.blend",
    "Vehicles/Bicycle.blend":      ASSETS_DIR / "Vehicles" / "Bicycle.blend",
    "Vehicles/PickupTruck.blend":  ASSETS_DIR / "Vehicles" / "PickupTruck.blend",
    "Vehicles/SUV.blend":          ASSETS_DIR / "Vehicles" / "SUV.blend",
}


def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def check_bpy() -> None:
    section("1. bpy version")
    print(f"  Blender version : {bpy.app.version_string}")
    print(f"  Python version  : {sys.version.split()[0]}")
    print("  [PASS]")


def check_asset_files() -> None:
    section("2. Asset file existence")
    all_ok = True
    for name, path in EXPECTED_ASSETS.items():
        exists = path.exists()
        status = "PASS" if exists else "FAIL"
        print(f"  [{status}] {name}")
        if not exists:
            all_ok = False
    if not all_ok:
        print("\n  One or more asset files are missing – check ASSETS_DIR:")
        print(f"  {ASSETS_DIR}")
    else:
        print("\n  All asset files found.")


def check_append_object() -> None:
    section("3. Append object from Pedestrain.blend")
    blend_path = ASSETS_DIR / "Pedestrain.blend"
    if not blend_path.exists():
        print("  [SKIP] File not found, skipping append test.")
        return

    # List what's inside the blend's Object library
    with bpy.data.libraries.load(str(blend_path), link=False) as (src, dst):
        available = list(src.objects)
        print(f"  Objects in file : {available}")
        if available:
            dst.objects = [available[0]]

    if bpy.data.objects:
        imported = [o.name for o in bpy.data.objects]
        print(f"  Objects in scene after append: {imported}")
        print("  [PASS]")
    else:
        print("  [FAIL] No objects were appended.")


def check_render() -> None:
    section("4. Minimal headless render (64x64 PNG)")
    scene = bpy.context.scene
    scene.render.resolution_x = 64
    scene.render.resolution_y = 64
    scene.render.image_settings.file_format = "PNG"

    out_path = Path(__file__).resolve().parent / "_test_render_output.png"
    scene.render.filepath = str(out_path)

    bpy.ops.render.render(write_still=True)

    if out_path.exists():
        print(f"  Render written to: {out_path}")
        print("  [PASS]")
    else:
        print("  [FAIL] Output file was not created.")


def main() -> None:
    print("\nBlender load test")
    print("-" * 60)

    check_bpy()
    check_asset_files()
    check_append_object()
    check_render()

    section("Done")


main()
