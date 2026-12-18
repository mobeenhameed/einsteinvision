"""
Load multiple P3 .blend assets into one scene for visual inspection.

Run inside Blender:

    blender --background --python preview_assets.py
    blender --python preview_assets.py

Output:
  - Console: per-file object names, load OK / missing / empty
  - PNG:     <this_dir>/_asset_preview.png (1280x720)

Uses the same ASSET_PATHS as build_scene.py (prefers the first mesh-like
object; skips lights and cameras when the .blend lists them first).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
import mathutils

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_scene  # noqa: E402

# Order for a single row (props first, then vehicles)
PREVIEW_KEYS = [
    "pedestrian",
    "stop_sign",
    "traffic_light",
    "traffic_cone",
    "dustbin",
    "speed_sign",
    "vehicle",
    "truck",
    "motorcycle",
    "bicycle",
    "pickup",
    "suv",
]

STEP = 5.0


def _render_engine_id() -> str:
    engines = {
        item.identifier
        for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    }
    if "BLENDER_EEVEE_NEXT" in engines:
        return "BLENDER_EEVEE_NEXT"
    if "BLENDER_EEVEE" in engines:
        return "BLENDER_EEVEE"
    return "CYCLES"


def clear_scene() -> None:
    if bpy.ops.object.select_all.poll():
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)


def append_preferred_object(blend_path: Path) -> tuple[bpy.types.Object | None, list[str]]:
    """Append one object from the blend, skipping lights/cameras when possible."""
    if not blend_path.exists():
        return None, []

    names_in_file: list[str] = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (src, dst):
        names_in_file = list(src.objects)

    if not names_in_file:
        return None, names_in_file

    chosen: bpy.types.Object | None = None
    skip_types = {"LIGHT", "CAMERA"}

    for name in names_in_file:
        before = {o.name for o in bpy.data.objects}
        with bpy.data.libraries.load(str(blend_path), link=False) as (src, dst):
            dst.objects = [name]
        after = {o.name for o in bpy.data.objects}
        new_names = after - before
        if not new_names:
            continue
        obj = bpy.data.objects[sorted(new_names)[0]]
        if obj.type in skip_types:
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        chosen = obj
        break

    if chosen is None:
        before = {o.name for o in bpy.data.objects}
        with bpy.data.libraries.load(str(blend_path), link=False) as (src, dst):
            dst.objects = [names_in_file[0]]
        after = {o.name for o in bpy.data.objects}
        new_names = after - before
        if new_names:
            chosen = bpy.data.objects[sorted(new_names)[0]]

    return chosen, names_in_file


def _orient_negative_z_toward(obj: bpy.types.Object, target: mathutils.Vector) -> None:
    """Rotate so local -Z points from the object toward *target* (Sun / Camera convention)."""
    direction = (target - obj.location).normalized()
    quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = quat


def add_sun_toward(target: mathutils.Vector) -> None:
    sun_loc = target + mathutils.Vector((18.0, -42.0, 55.0))
    bpy.ops.object.light_add(type="SUN", location=sun_loc.to_tuple())
    sun = bpy.context.active_object
    if sun and sun.data:
        sun.data.energy = 6.0
    _orient_negative_z_toward(sun, target)


def add_area_fill(target: mathutils.Vector) -> None:
    loc = target + mathutils.Vector((0.0, -12.0, 14.0))
    bpy.ops.object.light_add(type="AREA", location=loc.to_tuple())
    fill = bpy.context.active_object
    if fill and fill.data:
        fill.data.energy = 2500.0
        if hasattr(fill.data, "size"):
            fill.data.size = 24.0
    _orient_negative_z_toward(fill, target)


def ensure_in_root_collection(obj: bpy.types.Object) -> None:
    root = bpy.context.scene.collection
    try:
        root.objects.link(obj)
    except RuntimeError:
        pass  # already in this collection


def unhide_object_tree(root: bpy.types.Object) -> None:
    stack = [root]
    while stack:
        o = stack.pop()
        o.hide_render = False
        o.hide_viewport = False
        stack.extend(o.children)


def iter_mesh_objects(root: bpy.types.Object) -> list[bpy.types.Object]:
    found: list[bpy.types.Object] = []
    stack = [root]
    while stack:
        o = stack.pop()
        if o.type == "MESH" and o.data is not None:
            found.append(o)
        stack.extend(o.children)
    return found


def align_root_vertical_to_row(root: bpy.types.Object) -> None:
    """Shift root Z so the hierarchy's world Z midpoint sits near 0 (kits use deep hierarchies)."""
    deps = bpy.context.evaluated_depsgraph_get()
    zs: list[float] = []

    def walk(o: bpy.types.Object) -> None:
        if o.type == "MESH" and o.bound_box:
            eo = o.evaluated_get(deps)
            for c in o.bound_box:
                zs.append((eo.matrix_world @ mathutils.Vector(c)).z)
        for ch in o.children:
            walk(ch)

    walk(root)
    if zs:
        zc = 0.5 * (min(zs) + max(zs))
        root.location.z -= zc


def apply_clay_material(roots: list[bpy.types.Object]) -> None:
    """Replace materials on all mesh objects under each root (append roots are often empties)."""
    name = "_PreviewClay"
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (0.72, 0.74, 0.78, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.4
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    for root in roots:
        for obj in iter_mesh_objects(root):
            slots = obj.data.materials
            if len(slots) == 0:
                slots.append(mat)
            else:
                for i in range(len(slots)):
                    slots[i] = mat


def configure_camera_for_center(
    cam: bpy.types.Object,
    center: mathutils.Vector,
    span: float,
) -> None:
    while cam.constraints:
        cam.constraints.remove(cam.constraints[0])

    dist = max(span * 2.2, 22.0)
    cam.location = center + mathutils.Vector((0.0, -dist, span * 0.35))
    cam.data.lens = 24.0
    cam.data.clip_start = 0.02
    cam.data.clip_end = max(dist * 5.0, 800.0)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=center.to_tuple())
    look_at = bpy.context.active_object
    look_at.name = "_PreviewLookTarget"
    track = cam.constraints.new(type="TRACK_TO")
    track.target = look_at
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    bpy.context.view_layer.update()


def main() -> None:
    print("\nAsset preview — loading blends from build_scene.ASSET_PATHS")
    print(f"  ASSETS_DIR = {build_scene.ASSETS_DIR}")
    print("-" * 60)

    clear_scene()

    loaded: list[tuple[str, bpy.types.Object]] = []
    missing = 0
    empty_file = 0

    for i, key in enumerate(PREVIEW_KEYS):
        path = build_scene.ASSET_PATHS[key]
        obj, available = append_preferred_object(path)
        label = f"{key} ← {path.name}"

        if not path.exists():
            print(f"  [MISS] {label}")
            missing += 1
            continue

        print(f"  [FILE] {label}")
        print(f"         objects in library: {available}")

        if obj is None:
            print("         [EMPTY] no objects appended")
            empty_file += 1
            continue

        obj.location = mathutils.Vector((i * STEP, 0.0, 0.0))
        bpy.context.view_layer.update()
        align_root_vertical_to_row(obj)
        unhide_object_tree(obj)
        ensure_in_root_collection(obj)
        loaded.append((key, obj))
        print(f"         [OK]   appended: {obj.name!r} at x={obj.location.x:.1f}")

    if not loaded:
        print("\nNothing loaded — check P3Data path and .blend files.")
        sys.exit(1)

    n = len(loaded)
    center_x = 0.5 * (n - 1) * STEP
    # Use the *layout* center, not mesh world AABB: assets often have huge internal geometry
    # far from the object origin, which would push the camera kilometers away.
    center = mathutils.Vector((center_x, 0.0, 0.0))
    span = max((n - 1) * STEP, STEP) + 14.0
    asset_objs = [o for _, o in loaded]

    add_sun_toward(center)
    add_area_fill(center)

    apply_clay_material(asset_objs)

    bpy.ops.object.camera_add(location=(center.x, -35.0, 12.0))
    cam = bpy.context.active_object
    configure_camera_for_center(cam, center, span)
    bpy.context.scene.camera = cam

    # Slight sky tint so a "blank" render is obvious vs geometry.
    world = bpy.context.scene.world
    if world and world.node_tree:
        bg = world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.12, 0.14, 0.18, 1.0)
            bg.inputs[1].default_value = 0.35

    scene = bpy.context.scene
    # Lift dark PBR assets out of a flat gray slab (Filmic crushes lows for this quick preview).
    vs = scene.view_settings
    vs.view_transform = "Standard"
    vs.look = "None"
    vs.exposure = 0.35

    use_headless = "--background" in sys.argv or bool(getattr(bpy.app, "background", False))
    if use_headless:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 40
        if hasattr(scene.cycles, "use_denoising"):
            scene.cycles.use_denoising = True
    else:
        scene.render.engine = _render_engine_id()
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"

    out_path = SCRIPT_DIR / "_asset_preview.png"
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)

    print("-" * 60)
    print(f"  Render: {out_path}")
    print(f"  Summary: loaded={len(loaded)}, missing_files={missing}, empty_blends={empty_file}")


if __name__ == "__main__":
    main()
