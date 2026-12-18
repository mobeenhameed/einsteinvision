"""Project road users and markings onto a shared camera-relative ground plane."""
import numpy as np


class SceneProjection:
    def __init__(self, estimator, depth_map, intrinsics, detections, lanes, image_shape):
        self.estimator = estimator
        self.depth_map = depth_map
        self.K = intrinsics
        self.fy, self.cy = float(intrinsics[1, 1]), float(intrinsics[1, 2])
        h, w = image_shape[:2]
        self.bounds = (w, h)
        scales = []
        for det in detections:
            if det["label"] not in {"sedan", "suv", "hatchback", "pickup_truck", "truck", "pedestrian"}:
                continue
            if self.clipped(det):
                continue
            scale = estimator.get_scale_from_detection(depth_map, det, intrinsics)
            if np.isfinite(scale) and 0.05 < scale < 500:
                scales.append(scale)
        self.scale = float(np.median(scales)) if scales else 1.0
        heights = []
        for lane in lanes:
            if len(lane["points_image"]) == 0:
                continue
            u, v = max(lane["points_image"], key=lambda point: point[1])
            height = self.image_depth(u, v) * (v - self.cy) / self.fy
            if 0.7 <= height <= 2.8:
                heights.append(height)
        self.camera_height = float(np.median(heights)) if heights else 1.5

    def clipped(self, det):
        x1, y1, x2, y2 = det["bbox_xyxy"]
        w, h = self.bounds
        return x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2

    def image_depth(self, u, v):
        depth = self.scale * self.estimator.depth_at_point(self.depth_map, u, v)
        return float(np.clip(depth, 1.0, 200.0)) if np.isfinite(depth) else 200.0

    def ground_point(self, u, v):
        ray_y = (v - self.cy) / self.fy
        if ray_y <= 0:
            return None
        z = self.camera_height / ray_y
        if not 1.0 <= z <= 200.0:
            return None
        return self.estimator.unproject(u, v, z, self.K).tolist()

    def object_point(self, det):
        u, v = det["bottom_uv"]
        ground = self.ground_point(u, v)
        if ground is not None and not self.clipped(det):
            return ground
        return self.estimator.unproject(u, v, self.image_depth(u, v), self.K).tolist()

    def signal(self, det):
        x1, y1, x2, y2 = det["bbox_xyxy"]
        u, v = (x1 + x2) / 2, (y1 + y2) / 2
        depth = self.image_depth(u, v)
        # Infer range from the signal's elevation when the image depth would
        # put an overhead head outside the plausible mounting-height range.
        rise = (self.cy - v) / self.fy
        height = self.camera_height + depth * rise
        if rise > 0.01 and not 3.0 <= height <= 8.0:
            depth = float(np.clip((5.0 - self.camera_height) / rise, 1.0, 200.0))
            height = self.camera_height + depth * rise
        return self.estimator.unproject(u, v, depth, self.K).tolist(), float(np.clip(height, 2.0, 8.0))

    def lanes(self, lanes):
        output = []
        for lane in lanes:
            points = [p for u, v in lane["points_image"]
                      if (p := self.ground_point(u, v)) is not None and p[2] <= 80]
            points.sort(key=lambda p: p[2])
            for prior in output:
                other = np.asarray(prior["world_pts"])
                overlap = [(i, p) for i, p in enumerate(points) if other[0, 2] <= p[2] <= other[-1, 2]]
                if len(overlap) < 2:
                    continue
                anchor = overlap[0][1]
                side = np.sign(anchor[0] - np.interp(anchor[2], other[:, 2], other[:, 0]))
                for i, point in overlap[1:]:
                    delta = point[0] - np.interp(point[2], other[:, 2], other[:, 0])
                    if side * delta < -0.15:
                        points = points[:i]
                        break
            if len(points) >= 2:
                output.append({**lane, "world_pts": points})
        return output

    def arrow_point(self, det, lanes):
        u, v = det["bottom_uv"]
        x1, y1, x2, y2 = det["bbox_xyxy"]
        if x2 - x1 > 3 * (y2 - y1):
            return None
        boundaries = []
        for lane in lanes:
            points = np.asarray(lane["points_image"])
            if len(points) < 2:
                continue
            points = points[np.argsort(points[:, 1])]
            if points[0, 1] <= v <= points[-1, 1]:
                boundaries.append(np.interp(v, points[:, 1], points[:, 0]))
        if len(boundaries) >= 2 and not min(boundaries) - 8 <= u <= max(boundaries) + 8:
            return None
        return self.ground_point(u, v)


class VehicleDepthHistory:
    """Suppress brief depth jumps while a vehicle keeps the same track ID."""

    def __init__(self):
        self.tracks = {}

    def update(self, vehicles, frame_idx):
        self.tracks = {key: value for key, value in self.tracks.items()
                       if 0 < frame_idx - value[0] <= 24}
        for vehicle in vehicles:
            track_id = vehicle.get("track_id")
            if track_id is None:
                continue
            position = vehicle["position_3d"]
            previous = self.tracks.get(track_id)
            if previous:
                last_frame, last_depth = previous
                weight = 0.65 ** ((frame_idx - last_frame) / 3)
                depth = weight * last_depth + (1 - weight) * position[2]
                position[0] *= depth / position[2]
                position[2] = depth
            self.tracks[track_id] = (frame_idx, position[2])

