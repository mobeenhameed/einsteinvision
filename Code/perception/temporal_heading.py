"""
Temporal heading stabilization for MonoDETR yaw estimates.

MonoDETR predicts ``heading_ry_rad`` (global yaw in camera frame) independently
per frame.  Small model uncertainty can cause random ~180-degree flips (the
car appears to reverse direction) and high-frequency jitter even when the true
yaw is stable.

This module implements a **track-wise temporal filter** that:
  1. Detects near-180-degree flip candidates via hysteresis (must persist for
     N consecutive frames before being accepted).
  2. Rejects high-innovation measurements when MonoDETR confidence is low
     (innovation gate in circular angle space).
  3. Smooths accepted measurements with a confidence-adaptive exponential
     moving average on the unit circle (via sin/cos components) to avoid
     wrap-around artefacts.
  4. Carries the last known heading forward for short-lived gaps (occlusion
     / missed MonoDETR detection), with growing uncertainty.

All smoothing is done in sin/cos space so the estimate is always well-defined
near ±π.

Phase-2 Extension Hooks
-----------------------
``TemporalHeadingFilter`` has a slot for a ``FlowAdapter`` that can provide a
per-track *motion-consistency score* used to further gate updates.  Pass
``flow_adapter=None`` (default) to keep Phase 1 behaviour.  Implement the
``FlowAdapter`` interface documented at the bottom of this file to add optical
flow support without changing any call sites.

Usage (minimal)
---------------
    from perception.temporal_heading import TemporalHeadingFilter

    filt = TemporalHeadingFilter()          # created once per run

    # After YOLO + MonoDETR fusion, for every frame:
    filt.update(detections)                 # mutates dets in-place
    filt.advance_frame()                    # increment internal frame counter

    filt.reset()                            # call between unrelated sequences

Output fields added / modified on each detection dict:
    heading_ry_rad              – stabilized heading (overwritten in-place)
    heading_temporal_source     – 'meas', 'blended', 'flip_delayed', 'prior'
    heading_temporal_innovation – shortest angular distance from prior (rad)
    heading_temporal_flip_votes – consecutive flip-candidate frames so far
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Constants and defaults
# ---------------------------------------------------------------------------

# Minimum angular difference (rad) for a candidate to be treated as a flip
_FLIP_THRESHOLD_RAD: float = math.pi - 0.35     # ~2.79 rad

# Half-width of flip tolerance band (rad)
_FLIP_BAND_RAD: float = 0.35

# Max innovation (rad) before a low-confidence measurement is rejected
_INNOVATION_MAX_RAD: float = 0.55

# MonoDETR confidence below which measurements are treated as low-confidence
_CONF_LOW_CUTOFF: float = 0.30

# Confidence below which we ALWAYS reject if innovation is large
_CONF_VERY_LOW: float = 0.15

# Base EMA alpha (weight on new measurement) for moderate confidence
_ALPHA_BASE: float = 0.45

# Maximum alpha (high confidence, short horizon smoothing)
_ALPHA_MAX: float = 0.80

# Minimum alpha (low confidence, mostly carry prior)
_ALPHA_MIN: float = 0.15

# How many consecutive frames a flip must persist before it is accepted
_FLIP_CONFIRM_FRAMES: int = 3

# How many frames a track can be unseen before its state is cleared
_TRACK_TTL_FRAMES: int = 30


# ---------------------------------------------------------------------------
# Per-track state
# ---------------------------------------------------------------------------

@dataclass
class _TrackState:
    """Internal per-track state maintained by TemporalHeadingFilter."""

    # Running sin/cos averages (unit-circle EMA)
    sin_avg: float = 0.0
    cos_avg: float = 1.0          # initial: heading = 0 rad (forward)

    # Frame at which this track was last updated
    last_frame: int = -1

    # Initialised flag: False until first accepted measurement
    initialised: bool = False

    # Number of consecutive frames where a ~π flip was detected
    flip_votes: int = 0

    # Confidence history (last few frames, for adaptive alpha)
    conf_history: list[float] = field(default_factory=list)

    def heading(self) -> float:
        """Return current estimate from the sin/cos average."""
        return math.atan2(self.sin_avg, self.cos_avg)

    def update_ema(self, new_ry: float, alpha: float) -> None:
        """Apply circular EMA with weight ``alpha`` on the new measurement."""
        new_sin = math.sin(new_ry)
        new_cos = math.cos(new_ry)
        self.sin_avg = alpha * new_sin + (1.0 - alpha) * self.sin_avg
        self.cos_avg = alpha * new_cos + (1.0 - alpha) * self.cos_avg
        # Re-normalise to avoid drift (unit circle)
        mag = math.sqrt(self.sin_avg ** 2 + self.cos_avg ** 2)
        if mag > 1e-8:
            self.sin_avg /= mag
            self.cos_avg /= mag

    def push_conf(self, conf: float, maxlen: int = 5) -> None:
        self.conf_history.append(conf)
        if len(self.conf_history) > maxlen:
            self.conf_history.pop(0)

    def recent_avg_conf(self) -> float:
        if not self.conf_history:
            return 0.0
        return sum(self.conf_history) / len(self.conf_history)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class TemporalHeadingFilter:
    """
    Track-wise temporal filter for MonoDETR ``heading_ry_rad``.

    Parameters
    ----------
    innovation_max_rad : float
        Maximum acceptable angular innovation (measured – predicted, in
        circular sense) before a low-confidence measurement is rejected.
    flip_confirm_frames : int
        Number of consecutive frames a near-180° flip must appear before it is
        accepted as genuine.  Higher values = more robustness, more latency.
    track_ttl_frames : int
        Stale tracks are purged after this many frames without an update.
    alpha_base : float
        Base EMA weight on new measurement (moderate confidence).
    add_debug_fields : bool
        When True, write ``heading_temporal_*`` diagnostic fields to each
        detection dict that has a ``heading_ry_rad`` field.
    flow_adapter : FlowAdapter | None
        Optional Phase-2 adapter providing motion-consistency gating.
        Pass None to disable (Phase 1).
    """

    def __init__(
        self,
        innovation_max_rad: float  = _INNOVATION_MAX_RAD,
        flip_confirm_frames: int   = _FLIP_CONFIRM_FRAMES,
        track_ttl_frames: int      = _TRACK_TTL_FRAMES,
        alpha_base: float          = _ALPHA_BASE,
        add_debug_fields: bool     = False,
        flow_adapter: "FlowAdapter | None" = None,
    ) -> None:
        self.innovation_max_rad  = innovation_max_rad
        self.flip_confirm_frames = flip_confirm_frames
        self.track_ttl_frames    = track_ttl_frames
        self.alpha_base          = alpha_base
        self.add_debug_fields    = add_debug_fields
        self.flow_adapter        = flow_adapter

        self._tracks: dict[int, _TrackState] = {}
        self._frame: int = 0

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Clear all track state. Call between unrelated sequences/scenes."""
        self._tracks.clear()
        self._frame = 0

    def advance_frame(self) -> None:
        """Increment internal frame counter. Call once after each frame."""
        self._frame += 1
        self._purge_stale_tracks()

    # ------------------------------------------------------------------
    def update(
        self,
        detections: list[dict],
        frame_bgr: "Any | None" = None,
        prev_frame_bgr: "Any | None" = None,
    ) -> list[dict]:
        """
        Apply temporal heading stabilization to a list of detection dicts.

        Only detections that have **both** ``heading_ry_rad`` and ``track_id``
        are processed.  Others are passed through unchanged.

        The method mutates ``heading_ry_rad`` in-place and optionally adds
        ``heading_temporal_*`` debug fields.

        Parameters
        ----------
        detections : list[dict]
            Combined vehicle + pedestrian detection dicts from the pipeline.
            Each dict may contain ``track_id``, ``heading_ry_rad``, and
            ``monodetr_confidence``.
        frame_bgr, prev_frame_bgr : np.ndarray | None
            Current and previous BGR frames, passed to ``flow_adapter`` when
            set (Phase 2).  Not used in Phase 1.

        Returns
        -------
        Same list (mutated in-place), for convenient chaining.
        """
        # Optional flow consistency scores: track_id → score ∈ [0, 1]
        flow_scores: dict[int, float] = {}
        if self.flow_adapter is not None and frame_bgr is not None and prev_frame_bgr is not None:
            flow_scores = self.flow_adapter.compute_motion_scores(
                prev_frame_bgr, frame_bgr, detections
            )

        for det in detections:
            if "heading_ry_rad" not in det:
                continue
            if "track_id" not in det:
                # No track ID — cannot apply temporal filter; leave unchanged
                continue

            track_id = det["track_id"]
            meas_ry  = float(det["heading_ry_rad"])
            conf     = float(det.get("monodetr_confidence", 0.5))
            flow_score = float(flow_scores.get(track_id, 1.0))

            state = self._get_or_create(track_id)
            state.push_conf(conf)
            state.last_frame = self._frame

            if not state.initialised:
                # First measurement: accept immediately, seed EMA
                state.update_ema(meas_ry, alpha=1.0)
                state.initialised = True
                state.flip_votes  = 0
                source = "meas"
                innovation = 0.0
            else:
                prior_ry  = state.heading()
                innovation = _angular_diff(meas_ry, prior_ry)
                source, _ = self._gate_and_smooth(
                    state, meas_ry, prior_ry, innovation, conf, flow_score
                )

            # Write stabilized heading back into the detection
            det["heading_ry_rad"] = state.heading()

            if self.add_debug_fields:
                det["heading_temporal_source"]     = source
                det["heading_temporal_innovation"] = round(innovation, 4)
                det["heading_temporal_flip_votes"] = state.flip_votes

        return detections

    # ------------------------------------------------------------------
    def _gate_and_smooth(
        self,
        state: _TrackState,
        meas_ry: float,
        prior_ry: float,
        innovation: float,
        conf: float,
        flow_score: float,
    ) -> tuple[str, float]:
        """
        Decide whether to accept, delay (flip hysteresis), or reject measurement.

        Returns (source_tag, accepted_heading).
        The state's EMA is updated in-place as a side effect.
        """
        abs_innov = abs(innovation)

        # --- Detect a candidate flip (innovation ≈ ±π) ------------------
        is_flip_candidate = abs(abs_innov - math.pi) < _FLIP_BAND_RAD

        if is_flip_candidate:
            state.flip_votes += 1
            if state.flip_votes >= self.flip_confirm_frames:
                # Accepted genuine flip after hysteresis
                alpha = self._compute_alpha(conf, flow_score)
                state.update_ema(meas_ry, alpha)
                state.flip_votes = 0
                return "meas", meas_ry
            else:
                # Not confirmed yet: hold prior
                return "flip_delayed", prior_ry
        else:
            state.flip_votes = 0   # reset flip counter on non-flip frame

        # --- Innovation gate: reject if too noisy and low confidence -----
        effective_conf = conf * flow_score
        is_low_conf = effective_conf < _CONF_LOW_CUTOFF

        if is_low_conf and abs_innov > self.innovation_max_rad:
            # Reject this measurement entirely; hold prior
            return "prior", prior_ry

        if effective_conf < _CONF_VERY_LOW:
            # Very uncertain: only tiny nudge
            alpha = _ALPHA_MIN
        else:
            alpha = self._compute_alpha(conf, flow_score)

        state.update_ema(meas_ry, alpha)
        source = "meas" if alpha >= _ALPHA_BASE else "blended"
        return source, meas_ry

    # ------------------------------------------------------------------
    def _compute_alpha(self, conf: float, flow_score: float) -> float:
        """Return EMA alpha (measurement weight) based on confidence & flow."""
        # Linearly interpolate from ALPHA_MIN to ALPHA_MAX across [0, 1] conf
        raw = _ALPHA_MIN + (conf * flow_score) * (_ALPHA_MAX - _ALPHA_MIN)
        return float(max(_ALPHA_MIN, min(_ALPHA_MAX, raw)))

    # ------------------------------------------------------------------
    def _get_or_create(self, track_id: int) -> _TrackState:
        if track_id not in self._tracks:
            self._tracks[track_id] = _TrackState()
        return self._tracks[track_id]

    def _purge_stale_tracks(self) -> None:
        stale = [
            tid for tid, st in self._tracks.items()
            if (self._frame - st.last_frame) > self.track_ttl_frames
        ]
        for tid in stale:
            del self._tracks[tid]

    def __repr__(self) -> str:
        return (
            f"TemporalHeadingFilter("
            f"tracks={len(self._tracks)}, frame={self._frame}, "
            f"innovation_max={self.innovation_max_rad:.2f}rad, "
            f"flip_confirm={self.flip_confirm_frames})"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _angular_diff(a: float, b: float) -> float:
    """Signed shortest angular distance a - b, result in (-π, π]."""
    d = a - b
    while d >  math.pi: d -= 2.0 * math.pi
    while d < -math.pi: d += 2.0 * math.pi
    return d


# ---------------------------------------------------------------------------
# Phase-2 Extension Interface
# ---------------------------------------------------------------------------

class FlowAdapter:
    """
    Interface for Phase-2 optical-flow motion-consistency gating.

    Subclass this and pass an instance to ``TemporalHeadingFilter`` to enable
    flow-based gating.  The default (``None``) in Phase 1 means all
    ``flow_score`` values default to 1.0 (no gating).

    Method contract
    ---------------
    ``compute_motion_scores`` receives the previous and current BGR frames
    plus the list of current detection dicts (which contain ``track_id``
    and ``bbox_xyxy``).

    It must return a dict mapping ``track_id`` → float in [0, 1]:
      - 1.0  = motion is fully consistent with detected heading (trust model)
      - 0.0  = motion directly contradicts heading (gate heavily)
      - intermediate values scale confidence proportionally

    The ``TemporalHeadingFilter`` multiplies ``monodetr_confidence`` by this
    score, so a score of 0.5 halves the effective confidence.

    Example implementation skeletons below:
        - ``LucasKanadeFlowAdapter``   (sparse feature tracking, cv2.calcOpticalFlowPyrLK)
        - ``FarnebackFlowAdapter``     (dense flow, cv2.calcOpticalFlowFarneback)
        - ``RAFTFlowAdapter``          (deep flow — RAFT model)
    """

    def compute_motion_scores(
        self,
        prev_bgr: "Any",
        curr_bgr: "Any",
        detections: list[dict],
    ) -> dict[int, float]:
        """
        Compute per-track motion-consistency scores.

        Parameters
        ----------
        prev_bgr : np.ndarray  Previous BGR frame (H, W, 3).
        curr_bgr : np.ndarray  Current BGR frame (H, W, 3).
        detections : list[dict]  Current detection dicts with ``track_id`` and ``bbox_xyxy``.

        Returns
        -------
        dict mapping track_id (int) → score (float in [0, 1]).
        """
        raise NotImplementedError(
            "Subclass FlowAdapter and implement compute_motion_scores()"
        )


class ClassicFlowAdapter(FlowAdapter):
    """
    Phase-2 skeleton: Farneback dense optical flow adapter (not active in Phase 1).

    This is a placeholder that demonstrates the interface.  Call
    ``TemporalHeadingFilter(flow_adapter=ClassicFlowAdapter())`` to activate
    it once Phase-2 is developed.

    The score is computed by:
      1. Computing dense flow (Farneback) between prev and curr frame.
      2. For each tracked detection box, averaging flow vectors inside box.
      3. Comparing the flow direction with the current heading.
      4. Returning a consistency score ∈ [0, 1] based on directional agreement.
    """

    def compute_motion_scores(
        self,
        prev_bgr: "Any",
        curr_bgr: "Any",
        detections: list[dict],
    ) -> dict[int, float]:
        # Placeholder — always trust model (equivalent to Phase-1 behaviour)
        return {
            det["track_id"]: 1.0
            for det in detections
            if "track_id" in det
        }
