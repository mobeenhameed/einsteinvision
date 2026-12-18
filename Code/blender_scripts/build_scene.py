"""
Blender scene builder – run in headless mode:
    blender --background --python build_scene.py -- <detections.json> <output.png> \\
        [samples] [resolution_pct] [use_vehicle_motion_blends]

Optional argv after ``<output.png>``:
  samples (int, default 32), resolution_pct (int, default 100),
  use_vehicle_motion_blends (1/0 or true/false, default 1) — when enabled,
  cars/trucks/SUVs/pickups use ``<base>_parked.blend`` / ``<base>_moving.blend``
  in ``Assets/Vehicles/`` when those files exist and ``vehicle_motion_state`` is
  set in the JSON.

Reads a detection JSON produced by pipeline.py and builds a Tesla-style
3-D visualization scene, then renders it to PNG.

Coordinate mapping  (camera frame → Blender world frame):
    Camera  X (right)   → Blender +X
    Camera  Y (down)    → Blender -Z   (Blender is Y-up)
    Camera  Z (forward) → Blender +Y
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import mathutils

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
ASSETS_DIR   = PROJECT_ROOT / "P3Data" / "P3Data" / "Assets"

ASSET_PATHS = {
    "vehicle":               ASSETS_DIR / "Vehicles" / "SedanAndHatchback.blend",
    "truck":                 ASSETS_DIR / "Vehicles" / "Truck.blend",
    "motorcycle":            ASSETS_DIR / "Vehicles" / "Motorcycle.blend",
    "bicycle":               ASSETS_DIR / "Vehicles" / "Bicycle.blend",
    "pickup":                ASSETS_DIR / "Vehicles" / "PickupTruck.blend",
    "suv":                   ASSETS_DIR / "Vehicles" / "SUV.blend",
    "pedestrian":            ASSETS_DIR / "Pedestrain.blend",
    "traffic_light":         ASSETS_DIR / "TrafficSignal.blend",
    "traffic_light_red":     ASSETS_DIR / "TrafficSignal_Red.blend",
    "traffic_light_yellow":  ASSETS_DIR / "TrafficSignal_Yellow.blend",
    "traffic_light_green":   ASSETS_DIR / "TrafficSignal_Green.blend",
    # Shape-specific heads (match ``TrafficLightClassifier.classify_indicator``).
    "traffic_light_red_down":    ASSETS_DIR / "TrafficSignal_Red_down.blend",
    "traffic_light_red_left":    ASSETS_DIR / "TrafficSignal_Red_left.blend",
    "traffic_light_red_up":      ASSETS_DIR / "TrafficSignal_Red_up.blend",
    "traffic_light_yellow_down": ASSETS_DIR / "TrafficSignal_Yellow_down.blend",
    "traffic_light_yellow_left": ASSETS_DIR / "TrafficSignal_Yellow_left.blend",
    "traffic_light_yellow_up":   ASSETS_DIR / "TrafficSignal_Yellow_up.blend",
    "traffic_light_green_down":  ASSETS_DIR / "TrafficSignal_Green_down.blend",
    "traffic_light_green_left":  ASSETS_DIR / "TrafficSignal_Green_left.blend",
    "traffic_light_green_up":    ASSETS_DIR / "TrafficSignal_Green_up.blend",
    "stop_sign":             ASSETS_DIR / "StopSign.blend",
    "traffic_cone":          ASSETS_DIR / "TrafficConeAndCylinder.blend",
    "speed_sign":            ASSETS_DIR / "SpeedLimitSign.blend",
    # Course pack: P3Data/P3Data/Assets/Dustbin.blend (P3Data/ is gitignored).
    "dustbin":               ASSETS_DIR / "Dustbin.blend",
    # Roadside objects from Grounding DINO; missing .blend → _place_asset uses
    # a simple primitive (bollard often has no file).
    "bollard":               ASSETS_DIR / "Bollard.blend",
}

# Vehicle types that may have parallel ``<stem>_parked.blend`` / ``<stem>_moving.blend``
# beside the base file in ``Vehicles/`` (see ``_resolve_vehicle_blend_path``).
VEHICLE_MOTION_BLEND_KEYS: frozenset[str] = frozenset(
    {"vehicle", "truck", "pickup", "suv"},
)

STOP_SIGN_TEXTURE = ASSETS_DIR / "StopSignImage.png"

TL_EMISSION: dict[str, tuple[float, float, float]] = {
    "red":     (1.0,  0.05, 0.05),
    "yellow":  (1.0,  0.80, 0.00),
    "green":   (0.05, 1.0,  0.10),
    "unknown": (0.30, 0.30, 0.30),
}

# Maps pipeline JSON ``vehicles[].type`` to keys in ``ASSET_PATHS``.
JSON_VEHICLE_TYPE_TO_ASSET: dict[str, str] = {
    "sedan":        "vehicle",
    "hatchback":    "vehicle",
    "suv":          "suv",
    "pickup_truck": "pickup",
    "truck":        "truck",
    "bicycle":      "bicycle",
    "motorcycle":   "motorcycle",
    "vehicle":      "vehicle",
}

# Expected real-world heights (metres) used to auto-scale appended assets
ASSET_REAL_HEIGHT: dict[str, float] = {
    "vehicle":              1.50,
    "truck":                3.50,
    "motorcycle":           1.20,
    "bicycle":              1.10,
    "pickup":               1.80,
    "suv":                  1.70,
    "pedestrian":           1.75,
    "traffic_light":        0.80,   # signal head only (no pole)
    "traffic_light_red":    0.80,
    "traffic_light_yellow": 0.80,
    "traffic_light_green":  0.80,
    "traffic_light_red_down":    0.80,
    "traffic_light_red_left":    0.80,
    "traffic_light_red_up":      0.80,
    "traffic_light_yellow_down": 0.80,
    "traffic_light_yellow_left": 0.80,
    "traffic_light_yellow_up":   0.80,
    "traffic_light_green_down":  0.80,
    "traffic_light_green_left":  0.80,
    "traffic_light_green_up":    0.80,
    "stop_sign":            2.20,   # sign face + short pole visible in frame
    "traffic_cone":         0.70,
    "speed_sign":           2.50,
    # Roadside objects
    "dustbin":              0.96,
    "bollard":              0.90,
}

# Extra Z rotation (radians) after append so the model's nose faces Blender +Y
# (travel direction).  Matches how each .blend root is authored:
#   +X → SedanAndHatchback, Motorcycle
#   +Y → SUV, Truck, Bicycle
#   −X → PickupTruck
_ASSET_TRAVEL_YAW_Z: dict[str, float] = {
    "vehicle":    math.pi / 2,   # +X → +Y
    "motorcycle": math.pi / 2,
    "suv":        0.0,
    "truck":      0.0,
    "bicycle":    0.0,
    "pickup":     -math.pi / 2,  # −X → +Y
}

LANE_COLOR: dict[str, tuple[float, float, float]] = {
    "white":  (0.95, 0.95, 0.95),
    "yellow": (1.0,  0.85, 0.00),
}


# ===========================================================================
# Entry point
# ===========================================================================

def main() -> None:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        print("Usage: blender --background --python build_scene.py -- "
              "<json> <out.png> [samples] [resolution_pct] [use_vehicle_motion_blends]")
        sys.exit(1)

    if len(argv) < 2:
        print("Error: need <json_path> <output_png> [samples] [resolution_pct] "
              "[use_vehicle_motion_blends]")
        sys.exit(1)

    json_path = Path(argv[0])
    out_png   = Path(argv[1])
    samples = int(argv[2]) if len(argv) >= 3 else 32
    resolution_pct = int(argv[3]) if len(argv) >= 4 else 100
    use_vehicle_motion_blends = True
    if len(argv) >= 5:
        tok = str(argv[4]).strip().lower()
        use_vehicle_motion_blends = tok not in ("0", "false", "no", "off")

    with open(json_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    build_scene(data, use_vehicle_motion_blends=use_vehicle_motion_blends)
    do_render(out_png, samples=samples, resolution_pct=resolution_pct)


# ===========================================================================
# Heading helpers
# ===========================================================================

def _effective_vehicle_heading(det: dict) -> float | None:
    """Use saved perception yaw, including for JSON from the legacy estimator."""
    if det.get("heading_source") == "flow":
        return det.get("heading_ry_rad_monodetr")
    return det.get("heading_ry_rad")


# ===========================================================================
# Scene construction
# ===========================================================================

def build_scene(data: dict, *, use_vehicle_motion_blends: bool = True) -> None:
    clear_scene()
    setup_world()
    setup_lighting()
    add_road_plane()
    ego_obj = add_ego_car()
    setup_camera(ego_obj)

    for lane in data.get("lanes", []):
        add_lane(lane)

    for det in data.get("vehicles", []):
        vtype     = det.get("type", "vehicle")
        asset_key = JSON_VEHICLE_TYPE_TO_ASSET.get(vtype, "vehicle")
        ry = _effective_vehicle_heading(det)
        if ry is None:
            _fallback_primitive("vehicle_position", cam_to_blender(det["position_3d"]))
            continue
        _place_asset(
            asset_key,
            det["position_3d"],
            heading_ry_rad=ry,
            vehicle_motion_state=det.get("vehicle_motion_state"),
            use_vehicle_motion_blends=use_vehicle_motion_blends,
        )

    for det in data.get("pedestrians", []):
        smplx_path = det.get("smplx_obj_path")
        if smplx_path:
            # Use posed SMPL-X mesh from PyMAF-X; falls back to static mesh on failure
            _place_smplx_pedestrian(
                smplx_path,
                det["position_3d"],
                heading_ry_rad=det.get("heading_ry_rad"),
            )
        else:
            _place_asset("pedestrian", det["position_3d"],
                         heading_ry_rad=det.get("heading_ry_rad"))

    for det in data.get("traffic_lights", []):
        add_traffic_light(det)

    for det in data.get("stop_signs", []):
        add_stop_sign(det)

    for det in data.get("speed_signs", []):
        add_speed_sign(det)

    for det in data.get("road_arrows", []):
        add_road_arrow(det)

    for det in data.get("roadside_objects", []):
        add_roadside_object(det)


# ===========================================================================
# Low-level helpers (re-used from preview_assets.py style)
# ===========================================================================

def _append_object(blend_path: Path) -> bpy.types.Object | None:
    """
    Append the first non-camera, non-light object from a .blend file.
    Handles hierarchical rigs where the root may be an Empty.
    Ensures the object is visible and linked to the scene collection.
    """
    if not blend_path.exists():
        print(f"[build_scene] WARNING: {blend_path.name} not found")
        return None

    # List available objects in the library
    names_in_file: list[str] = []
    with bpy.data.libraries.load(str(blend_path), link=False) as (src, _):
        names_in_file = list(src.objects)

    if not names_in_file:
        return None

    skip_types = {"LIGHT", "CAMERA", "LIGHT_PROBE"}

    chosen: bpy.types.Object | None = None
    for name in names_in_file:
        before = {o.name for o in bpy.data.objects}
        with bpy.data.libraries.load(str(blend_path), link=False) as (src, dst):
            dst.objects = [name]
        after  = {o.name for o in bpy.data.objects}
        new_names = after - before
        if not new_names:
            continue
        obj = bpy.data.objects[sorted(new_names)[0]]
        if obj.type in skip_types:
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        chosen = obj
        break

    if chosen is None and names_in_file:
        # Fall back: load whatever is in the file
        before = {o.name for o in bpy.data.objects}
        with bpy.data.libraries.load(str(blend_path), link=False) as (src, dst):
            dst.objects = [names_in_file[0]]
        after = {o.name for o in bpy.data.objects}
        new_names = after - before
        if new_names:
            chosen = bpy.data.objects[sorted(new_names)[0]]

    if chosen is None:
        return None

    _ensure_in_root_collection(chosen)
    _unhide_object_tree(chosen)
    return chosen


def _ensure_in_root_collection(obj: bpy.types.Object) -> None:
    root = bpy.context.scene.collection
    try:
        root.objects.link(obj)
    except RuntimeError:
        pass


def _unhide_object_tree(root: bpy.types.Object) -> None:
    stack = [root]
    while stack:
        o = stack.pop()
        o.hide_render   = False
        o.hide_viewport = False
        stack.extend(o.children)


def _apply_travel_yaw_z(obj: bpy.types.Object, z_angle: float) -> None:
    """
    Composes a Z-axis rotation with *obj*'s world rotation so travel (+Y) matches
    the asset's authored forward (see ``_ASSET_TRAVEL_YAW_Z``).
    """
    if abs(z_angle) < 1e-9:
        return
    bpy.context.view_layer.update()
    loc, rot_q, scale = obj.matrix_world.decompose()
    delta = mathutils.Quaternion((0.0, 0.0, 1.0), z_angle)
    new_rot = delta @ rot_q
    obj.matrix_world = mathutils.Matrix.LocRotScale(loc, new_rot, scale)
    bpy.context.view_layer.update()


def _rotate_forward(obj: bpy.types.Object) -> None:
    """+90° Z for models authored facing +X (sedan/motorcycle)."""
    _apply_travel_yaw_z(obj, math.pi / 2)


def _rotate_face_camera(obj: bpy.types.Object) -> None:
    """
    Rotate *obj* −90° around Z so its signal face points toward −Y (the ego
    car / camera direction).  TrafficSignal.blend is authored with the signal
    face along +X — the mirror-image of the vehicle convention — so we need
    the opposite sign to _rotate_forward.
    """
    bpy.context.view_layer.update()
    loc, rot_q, scale = obj.matrix_world.decompose()
    delta = mathutils.Quaternion((0.0, 0.0, 1.0), -math.pi / 2)
    new_rot = delta @ rot_q
    obj.matrix_world = mathutils.Matrix.LocRotScale(loc, new_rot, scale)
    bpy.context.view_layer.update()


def _auto_scale_object(obj: bpy.types.Object, target_height_m: float) -> None:
    """
    Scale the object uniformly so its world bounding-box height equals
    ``target_height_m`` metres.  No-op if the object has no geometry.
    """
    deps = bpy.context.evaluated_depsgraph_get()
    zs: list[float] = []

    def _walk(o: bpy.types.Object) -> None:
        if o.type == "MESH" and o.bound_box:
            eo = o.evaluated_get(deps)
            for corner in o.bound_box:
                zs.append((eo.matrix_world @ mathutils.Vector(corner)).z)
        for child in o.children:
            _walk(child)

    _walk(obj)
    if not zs:
        return
    current_h = max(zs) - min(zs)
    if current_h < 1e-4:
        return
    scale_factor = target_height_m / current_h
    obj.scale = (obj.scale.x * scale_factor,
                 obj.scale.y * scale_factor,
                 obj.scale.z * scale_factor)
    bpy.context.view_layer.update()


def _align_to_ground(obj: bpy.types.Object) -> None:
    """Shift the object so its world bounding-box bottom sits at z=0."""
    deps = bpy.context.evaluated_depsgraph_get()
    zs: list[float] = []

    def _walk(o: bpy.types.Object) -> None:
        if o.type == "MESH" and o.bound_box:
            eo = o.evaluated_get(deps)
            for corner in o.bound_box:
                zs.append((eo.matrix_world @ mathutils.Vector(corner)).z)
        for child in o.children:
            _walk(child)

    _walk(obj)
    if zs:
        obj.location.z -= min(zs)   # shift up so bottom = 0
    bpy.context.view_layer.update()


# ===========================================================================
# Scene setup
# ===========================================================================

def clear_scene() -> None:
    if bpy.ops.object.select_all.poll():
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
    for block in list(bpy.data.meshes):
        bpy.data.meshes.remove(block)
    for block in list(bpy.data.materials):
        bpy.data.materials.remove(block)


def setup_world() -> None:
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.node_tree.nodes.clear()
    bg_node  = world.node_tree.nodes.new("ShaderNodeBackground")
    out_node = world.node_tree.nodes.new("ShaderNodeOutputWorld")
    world.node_tree.links.new(bg_node.outputs["Background"], out_node.inputs["Surface"])
    bg_node.inputs["Color"].default_value    = (0.0, 0.0, 0.0, 1.0)  # pure black
    bg_node.inputs["Strength"].default_value = 0.0


def setup_lighting() -> None:
    target = mathutils.Vector((0.0, 30.0, 0.0))

    # Key sun — keep energy moderate for CYCLES
    bpy.ops.object.light_add(type="SUN", location=(target + mathutils.Vector((18, -42, 55))).to_tuple())
    sun = bpy.context.active_object
    if sun and sun.data:
        sun.data.energy = 2.5
    _orient_toward(sun, target)

    # Soft fill
    bpy.ops.object.light_add(type="AREA", location=(target + mathutils.Vector((0, -12, 14))).to_tuple())
    fill = bpy.context.active_object
    if fill and fill.data:
        fill.data.energy = 300.0
        if hasattr(fill.data, "size"):
            fill.data.size = 24.0
    _orient_toward(fill, target)

    # Rim / back light — cool blue, behind and above the scene to create
    # a subtle glow on the far edges of vehicles (three-point lighting).
    bpy.ops.object.light_add(type="AREA", location=(target + mathutils.Vector((0, 60, 20))).to_tuple())
    rim = bpy.context.active_object
    if rim and rim.data:
        rim.data.energy = 600.0
        if hasattr(rim.data, "size"):
            rim.data.size = 30.0
        rim.data.color = (0.55, 0.70, 1.0)  # cool blue tint
    _orient_toward(rim, target)


def _orient_toward(obj: bpy.types.Object, target: mathutils.Vector) -> None:
    direction = (target - obj.location).normalized()
    quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = quat


def add_road_plane() -> None:
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 50, 0))
    plane = bpy.context.active_object
    plane.name = "Road"

    mat = bpy.data.materials.new("RoadMat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.03, 0.03, 0.035, 1.0)  # near-black asphalt
        bsdf.inputs["Roughness"].default_value  = 0.7
        # Specular — small highlight gives wet-asphalt sheen
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.15
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = 0.15

        # Subtle noise bump to break up the flat surface
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value     = 80.0
        noise.inputs["Detail"].default_value    = 6.0
        noise.inputs["Roughness"].default_value = 0.6
        noise.inputs["Distortion"].default_value = 0.2
        noise.location = (-500, -150)

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.04
        bump.location = (-250, -150)

        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    plane.data.materials.append(mat)


def add_ego_car() -> bpy.types.Object | None:
    obj = _append_object(ASSET_PATHS["vehicle"])
    if obj is None:
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
        obj = bpy.context.active_object
        obj.scale = (1.0, 2.2, 0.75)
        obj.name  = "EgoCar"
    else:
        # Model length is along Blender X; rotate 90° CCW around Z so the
        # car faces +Y (direction of travel) and shows its rear to the camera.
        _rotate_forward(obj)
        _auto_scale_object(obj, ASSET_REAL_HEIGHT["vehicle"])
        _align_to_ground(obj)
        obj.location.x = 0.0
        obj.location.y = 0.0
    # Tint ego car blue to distinguish from detected vehicles
    _tint_objects_in_tree(obj, (0.2, 0.4, 0.9))
    return obj


def setup_camera(ego_obj: bpy.types.Object | None) -> None:
    cam_data = bpy.data.cameras.new("VisCam")
    # 35 mm gives a natural perspective similar to the Tesla UI
    cam_data.lens       = 35.0
    cam_data.clip_start = 0.1
    cam_data.clip_end   = 500.0
    cam_obj = bpy.data.objects.new("VisCam", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)

    # Tesla-style follow-cam: low and close behind the ego car.
    # The ego car sits at origin; camera is 8 m behind and 4.5 m high —
    # roughly at the height of an overpass, looking forward along the road.
    cam_obj.location = mathutils.Vector((0.0, -8.0, 4.5))
    bpy.context.scene.camera = cam_obj

    # TrackTo target: a point on the road ~30 m ahead at hood height,
    # so the camera tilts down slightly and the ego car sits in the
    # lower-centre of the frame (matching the Tesla visualization style).
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 30.0, 0.5))
    look_at = bpy.context.active_object
    look_at.name = "_LookTarget"

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target     = look_at
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis    = "UP_Y"
    bpy.context.view_layer.update()


# ===========================================================================
# Object placement
# ===========================================================================

def _resolve_vehicle_blend_path(
    base_blend: Path,
    motion_state: str | None,
) -> Path:
    """Pick ``<stem>_parked`` / ``<stem>_moving`` beside ``base_blend`` when present."""
    if motion_state not in ("parked", "moving"):
        return base_blend
    parent = base_blend.parent
    stem = base_blend.stem
    cand = parent / f"{stem}_{motion_state}.blend"
    return cand if cand.exists() else base_blend


def _apply_heading_ry(obj: bpy.types.Object, ry_rad: float) -> None:
    """
    Apply per-detection 3-D heading yaw to an already-placed asset.

    Convention mapping (camera frame → Blender world):
      Camera  Z forward  → Blender +Y
      Camera  X right    → Blender +X
      Camera  Y down     → Blender −Z

    In the KITTI camera frame, ``ry`` is the heading around the vertical
    axis (Y-down), measured from the positive Z axis (i.e. forward).
    In Blender world, the equivalent axis is −Z (Z-up world, Z-down camera).

    After ``_ASSET_TRAVEL_YAW_Z`` has already aligned the asset's nose to
    Blender +Y (= camera forward), we add ``−ry`` around Blender's Z axis
    so that ry=0 stays pointing forward and positive ry rotates clockwise
    (to the right) when viewed from above, matching the KITTI convention.
    """
    if abs(ry_rad) < 1e-4:
        return
    # negate: KITTI ry increases counter-clockwise when viewed from above
    # (right-hand rule around Y-down); Blender Z-up is opposite handedness.
    _apply_travel_yaw_z(obj, -ry_rad)


def _place_asset(
    asset_key: str,
    position_3d: list[float],
    heading_ry_rad: float | None = None,
    *,
    vehicle_motion_state: str | None = None,
    use_vehicle_motion_blends: bool = True,
) -> bpy.types.Object | None:
    """Append an asset and place it at position_3d (camera frame coords).

    Parameters
    ----------
    asset_key       : key into ASSET_PATHS / _ASSET_TRAVEL_YAW_Z
    position_3d     : [x, y, z] in camera frame (metres)
    heading_ry_rad  : optional global yaw from MonoDETR (KITTI camera frame).
                      When present, rotates the asset to face the predicted
                      heading direction instead of the default +Y (forward).
    vehicle_motion_state : for motor vehicles, optional ``"parked"`` / ``"moving"``
                      to select a matching ``*_parked.blend`` / ``*_moving.blend``.
    use_vehicle_motion_blends : when False, always use the base ``ASSET_PATHS`` file.
    """
    bv = cam_to_blender(position_3d)

    blend_path = ASSET_PATHS.get(asset_key)
    if blend_path is None or not blend_path.exists():
        obj = _fallback_primitive(asset_key, bv)
        if heading_ry_rad is not None:
            _apply_heading_ry(obj, heading_ry_rad - math.pi / 2)
        return obj
    if (
        use_vehicle_motion_blends
        and asset_key in VEHICLE_MOTION_BLEND_KEYS
    ):
        blend_path = _resolve_vehicle_blend_path(blend_path, vehicle_motion_state)

    obj = _append_object(blend_path)
    if obj is None:
        obj = _fallback_primitive(asset_key, bv)
        if heading_ry_rad is not None:
            _apply_heading_ry(obj, heading_ry_rad - math.pi / 2)
        return obj

    # 1. Align asset's authored forward to Blender +Y (travel direction).
    yaw = _ASSET_TRAVEL_YAW_Z.get(asset_key)
    if yaw is not None:
        _apply_travel_yaw_z(obj, yaw)

    # 2. Apply per-detection heading from MonoDETR when available.
    if heading_ry_rad is not None:
        _apply_heading_ry(obj, heading_ry_rad-math.pi/2)

    # Scale to real-world size before aligning to ground
    target_h = ASSET_REAL_HEIGHT.get(asset_key, 1.5)
    _auto_scale_object(obj, target_h)
    _align_to_ground(obj)
    obj.location.x = bv.x
    obj.location.y = bv.y
    bpy.context.view_layer.update()
    return obj


def _place_smplx_pedestrian(
    obj_path: str,
    position_3d: list[float],
    heading_ry_rad: float | None = None,
) -> bpy.types.Object | None:
    """Import an SMPL-X OBJ mesh and place it as a posed pedestrian.

    The OBJ has already been converted to Blender world coords (Z-up, +Y
    forward) by pose_estimator.py, so we only need to scale, ground-align,
    and position it.

    Falls back to the static Pedestrain.blend asset if import fails.
    """
    obj_file = Path(obj_path)
    if not obj_file.exists():
        print(f"[build_scene] SMPL-X OBJ not found: {obj_file.name}; using static mesh")
        return _place_asset("pedestrian", position_3d, heading_ry_rad=heading_ry_rad)

    bv = cam_to_blender(position_3d)

    # ── import OBJ ──────────────────────────────────────────────────────
    before = {o.name for o in bpy.data.objects}
    try:
        # Blender 3.x+: wm.obj_import operator with explicit axes
        bpy.ops.wm.obj_import(
            filepath=str(obj_file),
            forward_axis="Y",
            up_axis="Z",
        )
    except AttributeError:
        try:
            # Legacy Blender 2.9x path
            bpy.ops.import_scene.obj(filepath=str(obj_file), axis_up="Z", axis_forward="Y")
        except Exception as exc:
            print(f"[build_scene] OBJ import failed ({exc}); using static mesh")
            return _place_asset("pedestrian", position_3d, heading_ry_rad=heading_ry_rad)
    except Exception as exc:
        print(f"[build_scene] OBJ import failed ({exc}); using static mesh")
        return _place_asset("pedestrian", position_3d, heading_ry_rad=heading_ry_rad)

    after    = {o.name for o in bpy.data.objects}
    new_names = after - before
    if not new_names:
        print("[build_scene] OBJ import produced no new objects; using static mesh")
        return _place_asset("pedestrian", position_3d, heading_ry_rad=heading_ry_rad)

    obj = bpy.data.objects[sorted(new_names)[0]]
    _ensure_in_root_collection(obj)

    # ── heading yaw (KITTI ry) ───────────────────────────────────────────
    # Vertices were exported facing +Y; apply the same convention as static assets
    if heading_ry_rad is not None:
        _apply_heading_ry(obj, heading_ry_rad - math.pi / 2)

    # ── scale to real height + align feet to ground ──────────────────────
    _auto_scale_object(obj, ASSET_REAL_HEIGHT["pedestrian"])
    _align_to_ground(obj)

    # ── place at scene position ──────────────────────────────────────────
    obj.location.x = bv.x
    obj.location.y = bv.y

    # Give the posed mesh a natural human skin-tone material
    _apply_skin_material(obj)

    bpy.context.view_layer.update()
    return obj


def _apply_skin_material(obj: bpy.types.Object) -> None:
    """Apply a simple skin-tone Principled BSDF to all meshes in the object tree."""
    mat = bpy.data.materials.new(name="SmplxSkin")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.76, 0.60, 0.46, 1.0)
        bsdf.inputs["Roughness"].default_value  = 0.7
        bsdf.inputs["Subsurface Weight"].default_value = 0.05 if "Subsurface Weight" in bsdf.inputs else 0

    def _walk(o: bpy.types.Object) -> None:
        if o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(mat)
        for child in o.children:
            _walk(child)

    _walk(obj)


def add_lane(lane: dict) -> None:
    world_pts = lane.get("world_pts")
    if not world_pts or len(world_pts) < 2:
        return

    color_name = lane.get("color", "white")
    lane_type  = lane.get("type",  "solid")
    rgb        = LANE_COLOR.get(color_name, (0.95, 0.95, 0.95))

    blender_pts = []
    for pt in world_pts:
        bv = cam_to_blender(pt)
        if 1.0 < bv.y < 80.0 and abs(bv.x) < 25.0:
            blender_pts.append(bv)

    if len(blender_pts) < 2:
        return

    blender_pts.sort(key=lambda v: v.y)
    strip_w = 0.12

    verts, faces = [], []
    for p in blender_pts:
        verts.append((p.x - strip_w / 2, p.y, 0.01))
        verts.append((p.x + strip_w / 2, p.y, 0.01))

    for i in range(len(blender_pts) - 1):
        v0 = i * 2
        faces.append((v0, v0 + 1, v0 + 3, v0 + 2))

    if lane_type == "dashed":
        faces = [f for i, f in enumerate(faces) if i % 2 == 0]

    mesh = bpy.data.meshes.new("LaneMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("Lane", mesh)
    bpy.context.scene.collection.objects.link(obj)

    mat = bpy.data.materials.new("LaneMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value       = (*rgb, 1.0)
        bsdf.inputs["Emission Color"].default_value   = (*rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 1.5
        bsdf.inputs["Roughness"].default_value         = 0.4
    obj.data.materials.append(mat)


# Fixed world-space height for the centre of every traffic signal head (metres).
# Monocular depth back-projection gives unreliable heights for TLs because a
# small depth error is amplified by (v − cy)/fy.  Using a canonical mounting
# height gives visually consistent results regardless of detection noise.
_TL_SIGNAL_CENTER_Z_M = 3.5

# ``classify_indicator`` label → suffix in ASSET_PATHS keys ``traffic_light_<color>_<suffix>``.
# Circle lamps use ``traffic_light_<color>`` (no suffix).  There is no right-arrow blend;
# ``right_arrow`` falls through to the circle asset.
_TL_INDICATOR_SHAPE: dict[str, str] = {
    "down_arrow": "down",
    "down_arrow_short": "down",
    "left_arrow": "left",
    "straight": "up",
}


def _traffic_light_asset_key(det: dict) -> str:
    """
    Choose a ``ASSET_PATHS`` key from JSON ``color`` and ``indicator``
    (written by ``pipeline.process_frame`` / ``TrafficLightClassifier``).
    """
    color = det.get("color", "unknown")
    if color not in ("red", "yellow", "green"):
        return "traffic_light"

    indicator = det.get("indicator") or "unknown"
    shape = _TL_INDICATOR_SHAPE.get(indicator)
    if shape is not None:
        key = f"traffic_light_{color}_{shape}"
        p = ASSET_PATHS.get(key)
        if p is not None and p.exists():
            return key

    key = f"traffic_light_{color}"
    if key in ASSET_PATHS and ASSET_PATHS[key].exists():
        return key
    return "traffic_light"


def add_traffic_light(det: dict) -> None:
    color = det.get("color", "unknown")
    cam_x, cam_y, cam_z = det["position_3d"]

    # Clamp implausible lateral spread.
    if not (math.isfinite(cam_x) and 1.0 <= cam_z <= 150.0 and abs(cam_x) <= 30.0):
        return

    asset_key = _traffic_light_asset_key(det)

    obj = _place_asset(asset_key, [cam_x, cam_y, cam_z])
    if obj is None:
        return

    # Place all signal heads at the same canonical height.
    # _align_to_ground left bbox-bottom at z=0, centre at signal_h/2.
    # Shift so the centre sits at _TL_SIGNAL_CENTER_Z_M above the road.
    signal_h = ASSET_REAL_HEIGHT[asset_key]   # 0.80 m
    center_height = det.get("height_above_road_m", _TL_SIGNAL_CENTER_Z_M)
    obj.location.z += center_height - signal_h / 2
    bpy.context.view_layer.update()

    # TrafficSignal.blend has its face along +X; rotate −90° to face the ego car.
    _rotate_face_camera(obj)

    # The color-specific assets have emission baked into their materials.
    # For the generic fallback (unknown), apply a dim grey emission so it
    # is still visually distinct from unlit geometry.
    if asset_key == "traffic_light":
        rgb = TL_EMISSION["unknown"]
        _set_emission_on_tree(obj, rgb, strength=4.0)


def add_stop_sign(det: dict) -> None:
    cam_x, cam_y, cam_z = det["position_3d"]
    # Clamp implausible lateral spread.
    cam_x = max(-12.0, min(12.0, cam_x))

    obj = _place_asset("stop_sign", [cam_x, cam_y, cam_z])
    if obj is None:
        return

    # StopSign.blend has its face along +X (same convention as vehicles).
    # Rotate −90° around Z so the sign face points toward −Y (the ego car).
    _rotate_face_camera(obj)

    # Apply the provided stop sign image to the red (face) material.
    _apply_stop_sign_texture(obj)


def add_speed_sign(det: dict) -> None:
    cam_x, cam_y, cam_z = det["position_3d"]
    cam_x = max(-12.0, min(12.0, cam_x))
    obj = _place_asset("speed_sign", [cam_x, cam_y, cam_z])
    if obj is None:
        return
    _rotate_face_camera(obj)
    speed_val = det.get("speed_value", "")
    if speed_val:
        _apply_speed_text(obj, str(speed_val))


def add_road_arrow(det: dict) -> None:
    """Place a flat arrow decal on the road surface at *det*'s 3-D position."""
    cam_x, cam_y, cam_z = det["position_3d"]
    direction = det.get("direction", "straight")
    bv = cam_to_blender([cam_x, cam_y, cam_z])

    if not (1.0 < bv.y < 80.0):
        return

    # Procedural arrow mesh (head triangle + shaft rectangle), lying flat
    # on the road at z = 0.015 (just above the surface to avoid z-fighting).
    z = 0.015
    shaft_w, shaft_h = 0.30, 1.2
    head_w, head_h = 0.80, 0.70

    verts = [
        # shaft (4 verts)
        (-shaft_w / 2, -shaft_h / 2, z),
        ( shaft_w / 2, -shaft_h / 2, z),
        ( shaft_w / 2,  shaft_h / 2, z),
        (-shaft_w / 2,  shaft_h / 2, z),
        # head triangle (3 verts)
        (-head_w / 2,  shaft_h / 2, z),
        ( head_w / 2,  shaft_h / 2, z),
        ( 0.0,         shaft_h / 2 + head_h, z),
    ]
    faces = [
        (0, 1, 2, 3),   # shaft quad
        (4, 5, 6),       # head triangle
    ]

    mesh = bpy.data.meshes.new("ArrowMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("RoadArrow", mesh)
    bpy.context.scene.collection.objects.link(obj)

    obj.location = (bv.x, bv.y, 0.0)

    # Rotate based on direction — the mesh is authored pointing +Y (forward)
    if direction == "left":
        obj.rotation_euler = (0.0, 0.0, math.pi / 2)
    elif direction == "right":
        obj.rotation_euler = (0.0, 0.0, -math.pi / 2)

    mat = bpy.data.materials.new("ArrowMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value       = (0.95, 0.95, 0.95, 1.0)
        bsdf.inputs["Emission Color"].default_value    = (0.80, 0.90, 1.0, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 2.0
        bsdf.inputs["Roughness"].default_value         = 0.3
    obj.data.materials.append(mat)


def _apply_speed_text(sign_obj: bpy.types.Object, speed_str: str) -> None:
    bpy.ops.object.text_add()
    txt = bpy.context.active_object
    txt.data.body = speed_str
    txt.data.align_x = "CENTER"
    txt.data.align_y = "CENTER"
    txt.data.size = 0.35
    mat = bpy.data.materials.new("SpeedText")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    txt.data.materials.append(mat)
    txt.parent = sign_obj
    txt.location = (0.0, -0.05, 0.0)
    txt.rotation_euler = (math.pi / 2, 0.0, 0.0)


# Maps canonical roadside type → asset key and tint colour (R, G, B) for
# fallback primitives.
_ROADSIDE_ASSET: dict[str, tuple[str, tuple[float, float, float]]] = {
    "traffic_cone": ("traffic_cone", (1.0, 0.40, 0.05)),   # orange
    "bollard":      ("bollard",      (0.60, 0.05, 0.80)),   # purple
    "dustbin":      ("dustbin",      (0.25, 0.55, 0.25)),   # muted green
}

_KNOWN_ROADSIDE_LABELS: frozenset[str] = frozenset(_ROADSIDE_ASSET.keys())


def add_roadside_object(det: dict) -> None:
    """Place a roadside object (cone / bollard / dustbin) in the scene."""
    rtype = det.get("label", "traffic_cone")
    if rtype not in _KNOWN_ROADSIDE_LABELS:
        return
    asset_key, tint = _ROADSIDE_ASSET[rtype]

    cam_x, cam_y, cam_z = det["position_3d"]
    # Clamp to a plausible lateral range
    cam_x = max(-15.0, min(15.0, cam_x))

    obj = _place_asset(asset_key, [cam_x, cam_y, cam_z])
    if obj is not None:
        return

    # _place_asset returned None (blend file missing) — build a primitive.
    bv = cam_to_blender([cam_x, cam_y, cam_z])
    _roadside_fallback(asset_key, bv, tint)


def _roadside_fallback(
    asset_key: str,
    bv: "mathutils.Vector",
    tint: tuple[float, float, float],
) -> bpy.types.Object:
    """Create a simple primitive that visually represents a roadside object."""
    if asset_key == "traffic_cone":
        # Cone shape: narrower at top
        bpy.ops.mesh.primitive_cone_add(
            radius1=0.20, radius2=0.02, depth=0.70,
            location=(bv.x, bv.y, 0.35),
        )
    elif asset_key == "bollard":
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.10, depth=0.90,
            location=(bv.x, bv.y, 0.45),
        )
    elif asset_key == "dustbin":
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.235, depth=0.91,
            location=(bv.x, bv.y, 0.455),
        )
    else:
        bpy.ops.mesh.primitive_cube_add(
            size=0.50, location=(bv.x, bv.y, 0.25),
        )

    obj = bpy.context.active_object
    obj.name = f"roadside_{asset_key}"
    _tint_objects_in_tree(obj, tint)
    return obj


def _set_emission_on_tree(root: bpy.types.Object, rgb: tuple, strength: float = 5.0) -> None:
    """Set the emission input on all Principled BSDF nodes in the object tree."""
    stack = [root]
    while stack:
        o = stack.pop()
        if o.data and hasattr(o.data, "materials"):
            for mat in o.data.materials:
                if mat is None:
                    continue
                mat.use_nodes = True
                for node in mat.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        node.inputs["Emission Color"].default_value   = (*rgb, 1.0)
                        node.inputs["Emission Strength"].default_value = strength
        stack.extend(o.children)


def _tint_objects_in_tree(root: bpy.types.Object, rgb: tuple[float, float, float]) -> None:
    """Blend the base color of all mesh objects in a hierarchy toward rgb at 30 %."""
    stack = [root]
    while stack:
        o = stack.pop()
        if o.data and hasattr(o.data, "materials"):
            for i, mat in enumerate(o.data.materials):
                if mat is None:
                    continue
                mat = mat.copy()
                o.data.materials[i] = mat
                mat.use_nodes = True
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                if bsdf:
                    orig = list(bsdf.inputs["Base Color"].default_value)
                    blended = [orig[c] * 0.7 + rgb[c] * 0.3 for c in range(3)]
                    bsdf.inputs["Base Color"].default_value = (*blended, 1.0)
        stack.extend(o.children)


def _apply_stop_sign_texture(root: bpy.types.Object) -> None:
    """
    Replace the base-color input of the reddest material in the stop sign
    hierarchy with the StopSignImage.png image texture.  Grey/pole materials
    (R ≈ G ≈ B) are left untouched so the post stays metallic.
    """
    if not STOP_SIGN_TEXTURE.exists():
        print(f"[build_scene] Stop sign texture not found: {STOP_SIGN_TEXTURE}")
        return

    img = bpy.data.images.get(STOP_SIGN_TEXTURE.name)
    if img is None:
        img = bpy.data.images.load(str(STOP_SIGN_TEXTURE))

    stack = [root]
    while stack:
        o = stack.pop()
        if o.data and hasattr(o.data, "materials"):
            for i, mat in enumerate(o.data.materials):
                if mat is None:
                    continue

                mat = mat.copy()
                o.data.materials[i] = mat
                mat.use_nodes = True
                nt = mat.node_tree

                bsdf = next(
                    (n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None
                )
                if bsdf is None:
                    continue

                # Remove any existing link into Base Color
                for lnk in list(nt.links):
                    if lnk.to_node == bsdf and lnk.to_socket.name == "Base Color":
                        nt.links.remove(lnk)

                # UV coords → Image Texture → Base Color
                uv_node  = nt.nodes.new("ShaderNodeTexCoord")
                uv_node.location = (-500, 300)
                tex_node = nt.nodes.new("ShaderNodeTexImage")
                tex_node.image    = img
                tex_node.location = (-280, 300)
                nt.links.new(uv_node.outputs["UV"], tex_node.inputs["Vector"])
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

                # Make the sign face double-sided so both sides show the image
                mat.use_backface_culling = False

        stack.extend(o.children)


def _fallback_primitive(asset_key: str, bv: mathutils.Vector) -> bpy.types.Object:
    shapes = {
        "vehicle_position": ((1.3, 1.3, 0.4), (0.65, 0.65, 0.65)),
        "vehicle":       ((1.0, 2.2, 0.75),  (0.8, 0.2, 0.2)),
        "suv":           ((1.1, 2.3, 0.85),  (0.7, 0.25, 0.35)),
        "pickup":        ((1.05, 2.4, 0.80), (0.6, 0.3, 0.5)),
        "truck":         ((1.2, 3.2, 1.10),  (0.5, 0.25, 0.7)),
        "bicycle":       ((0.35, 1.1, 1.15), (0.2, 0.8, 0.6)),
        "motorcycle":    ((0.40, 1.05, 1.05),(0.9, 0.8, 0.1)),
        "pedestrian":    ((0.35, 0.35, 1.8), (0.2, 0.8, 0.2)),
        "traffic_light": ((0.25, 0.25, 1.2), (0.8, 0.4, 0.0)),
        "stop_sign":     ((0.8, 0.05, 0.8),  (0.9, 0.1, 0.1)),
        "speed_sign":    ((0.8, 0.05, 0.8),  (1.0, 1.0, 1.0)),
        # Roadside objects — handled via _roadside_fallback in add_roadside_object,
        # but listed here in case _place_asset is called directly.
        "traffic_cone":  ((0.20, 0.20, 0.70), (1.0, 0.40, 0.05)),
        "bollard":       ((0.20, 0.20, 0.90), (0.60, 0.05, 0.80)),
        "dustbin":       ((0.44, 0.44, 0.85), (0.25, 0.55, 0.25)),
    }
    scale, color = shapes.get(asset_key, ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    bpy.ops.mesh.primitive_cube_add(size=1, location=(bv.x, bv.y, scale[2] / 2))
    obj = bpy.context.active_object
    obj.scale = scale
    obj.name  = f"fallback_{asset_key}"
    _tint_objects_in_tree(obj, color)
    return obj


def cam_to_blender(cam_xyz: list[float]) -> mathutils.Vector:
    """Convert camera-frame [X, Y, Z] to Blender world frame."""
    x, y, z = cam_xyz
    return mathutils.Vector((x, z, -y))   # right → +X, forward → +Y, up → +Z


# ===========================================================================
# Render
# ===========================================================================

def _enable_gpu_rendering() -> str:
    """
    Enable CUDA / OptiX GPU rendering in Cycles and return the device type
    string that was activated ("OPTIX", "CUDA", or "NONE").

    Works in Blender 4.x / 5.x headless mode; silently falls back to CPU
    if no compatible GPU is found.
    """
    prefs = bpy.context.preferences
    cycles_prefs = prefs.addons.get("cycles")
    if cycles_prefs is None:
        return "NONE"
    cprefs = cycles_prefs.preferences

    # Try OptiX first (RTX cards), then CUDA, then HIP (AMD)
    for device_type in ("OPTIX", "CUDA", "HIP"):
        try:
            cprefs.compute_device_type = device_type
            # Refresh device list
            cprefs.get_devices()
            gpu_found = False
            for dev in cprefs.devices:
                if dev.type != "CPU":
                    dev.use = True
                    gpu_found = True
                else:
                    dev.use = False      # exclude CPU when GPU is present
            if gpu_found:
                print(f"[build_scene] GPU rendering enabled ({device_type})")
                return device_type
        except Exception:
            continue

    print("[build_scene] No compatible GPU found — using CPU")
    return "NONE"


def do_render(out_png: Path, samples: int = 32, resolution_pct: int = 100) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    samples = max(1, int(samples))
    resolution_pct = max(10, min(100, int(resolution_pct)))

    scene.render.engine  = "CYCLES"

    # GPU acceleration — OptiX for RTX, CUDA otherwise
    gpu_type = _enable_gpu_rendering()
    if gpu_type != "NONE":
        scene.cycles.device = "GPU"
    else:
        scene.cycles.device = "CPU"

    # Caller controls sample count for quality/speed trade-off.
    scene.cycles.samples = samples
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = True
    # Adaptive sampling further cuts render time on areas of uniform colour
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling  = True
        scene.cycles.adaptive_threshold     = 0.01

    # View transform: Filmic gives richer highlights and avoids the washed-out
    # look of Standard; "Medium High Contrast" punches up the cars vs background.
    try:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look           = "Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look           = "None"
    scene.view_settings.exposure       = 0.3

    scene.render.resolution_x            = 1920
    scene.render.resolution_y            = 1080
    scene.render.resolution_percentage   = resolution_pct
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath                = str(out_png)

    bpy.ops.render.render(write_still=True)
    print(f"[build_scene] Rendered -> {out_png} "
          f"(samples={samples}, res_pct={resolution_pct})")


# ===========================================================================
if __name__ == "__main__":
    main()
