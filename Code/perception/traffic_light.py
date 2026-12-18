"""
Traffic light color and indicator-shape classifier.

Color classification (``TrafficLightClassifier.classify``):
  Crops a detected traffic-light bounding box and returns the active color:
  "red", "yellow", "green", or "unknown".

Indicator shape classification (``TrafficLightClassifier.classify_indicator``):
  Given the same bounding-box crop (and optionally the already-inferred color),
  returns the active lamp's indicator shape — one of:
  "circle", "straight", "straight_short",
  "down_arrow", "down_arrow_short",
  "right_arrow", "left_arrow",
  "down_chevron", "up_chevron", "left_chevron", "right_chevron",
  or "unknown".

Design rationale – color
------------------------
In real dashcam footage, colors are unreliable:
  - The lit bulb is over-exposed → HSV saturation drops to ~15-40 even
    though the hue is technically "yellow" or "red".
  - Camera white balance and atmospheric haze shift hues unpredictably.

The most reliable signal is POSITION: the active bulb is brighter than the
two inactive ones, and its vertical location in the housing tells us the
color (top = red, middle = yellow, bottom = green).

Algorithm – color
-----------------
1. Resize crop to a standard 60 px height.
2. Split into top / middle / bottom thirds.
3. Compute mean brightness (V channel) of each third.
4. The third with the highest mean brightness is the active light.
5. If the winning margin is too small (ambiguous), break the tie with a
   coarse HSV hue score using low saturation thresholds.
6. Require a minimum absolute brightness in the winning third to avoid
   calling a uniformly dark crop (e.g. off / occluded light).

Algorithm – indicator shape
----------------------------
1. Infer (or accept) active color to know which third is the active lamp.
2. Vertical band search: try N_BAND_POSITIONS overlapping windows of
   one-third height, centered at the nominal color position, and pick the
   one with the strongest color-mask mass × brightness signal.  This
   compensates for misaligned housings (risk 3) without requiring scale
   alone.
3. Color-conditioned HSV mask + morphological open/close to isolate the
   lit shape.
4. Extract the largest connected component, pad to square, resize to S×S
   binary silhouette.
5. Compare against programmatic shape templates plus class templates under
   ``Code/data/tl_templates_labeled/`` (built via ``build_tl_templates_from_labels.py``),
   over TEMPLATE_SCALES (multi-scale distant/close lights).
6. Accept the best NCC score when it clears SCORE_FLOOR and exceeds the
   runner-up by SCORE_MARGIN; otherwise return "unknown".

Known failure modes:
  - Bloom / glare: saturated lamp washes out to a solid disk → "circle".
  - Tiny distant lights: arrow detail is lost → "unknown".
  - Non-vertical housings: top/mid/bot split is wrong → "unknown" / wrong color.
  - Misalignment beyond search range: still possible but mitigated.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_THIS_FILE = Path(__file__).resolve()
# …/Code/perception/traffic_light.py
_CODE_DIR = _THIS_FILE.parent.parent
_PROJ_ROOT = _CODE_DIR.parent

# ---------------------------------------------------------------------------
# HSV colour ranges – used as tiebreaker for color AND as primary mask for
# indicator-shape extraction.  Saturation floors are intentionally low (15)
# to handle washed-out / over-exposed bulbs.
# ---------------------------------------------------------------------------
_COLOR_RANGES: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
    "red": [
        (np.array([0,   15, 80]), np.array([15,  255, 255])),
        (np.array([155, 15, 80]), np.array([179, 255, 255])),
    ],
    "yellow": [
        (np.array([14, 15, 80]), np.array([40, 255, 255])),
    ],
    "green": [
        (np.array([36, 15, 60]), np.array([100, 255, 255])),
    ],
}

# ---------------------------------------------------------------------------
# Color classifier tuning constants
# ---------------------------------------------------------------------------
# Winning-margin threshold for the brightness approach (0-255 scale).
MARGIN_THRESHOLD = 8

# The winning third must have at least this mean brightness to count as "lit".
MIN_WIN_BRIGHTNESS = 70

# Standard crop height (pixels) used for all computations.
STANDARD_H = 60

# ---------------------------------------------------------------------------
# Indicator-shape classifier tuning constants
# ---------------------------------------------------------------------------
# Fixed side length (pixels) of normalized blob and templates.
SHAPE_S = 32

# Minimum original bbox height (pixels) to attempt shape classification.
# Below this, arrow detail is lost.
MIN_BBOX_H = 20

# If the active third mean brightness exceeds this, glare may mask shape.
BLOOM_THRESHOLD = 230

# Vertical band search: number of overlapping candidate windows (odd → symmetric).
N_BAND_POSITIONS = 5
# Each step shifts the window by this fraction of one-third height.
BAND_STRIDE_FRAC = 0.25

# Template scales to try (relative to template's canonical size S×S).
TEMPLATE_SCALES = (0.8, 1.0, 1.2)

# NCC score must exceed this to report any non-unknown label.
# Real-world blobs vs programmatic templates give lower absolute NCC than
# synthetic pairs; empirically ~0.15 is safe for edge NCC with the expanded
# template set (chevrons give good matches to the V-shaped blobs common in
# lane-turn arrow signals).
SCORE_FLOOR = 0.15
# Best-to-runner-up NCC margin required to accept the winner.
# The extended template bank makes false positives more likely, so the margin
# requirement guards against coincidental wins.
SCORE_MARGIN = 0.06

# ``circle`` templates often edge-match arrow blobs.  Scale
# their NCC when the foreground contour is not disk-like (4πA/P² below this gate).
CIRCLE_BLOB_CIRCULARITY_GATE = 0.58
NONDSK_DATADRIVEN_SCORE_FACTOR = 0.38
# Looser gates for elongated blobs (arrows): absolute NCC is weaker than for disks.
ARROWLIKE_SCORE_FLOOR = 0.088
ARROWLIKE_SCORE_MARGIN = 0.012
# Disk-like blobs matching ``circle``: edge NCC is often ~0.06–0.10 on real lenses.
DISK_CIRCLE_SCORE_FLOOR = 0.062
DISK_CIRCLE_SCORE_MARGIN = 0.018

# Programmatic indicator keys merged in ``_build_templates`` (protos/labeled add more).
_INDICATOR_TEMPLATE_LABELS = frozenset({
    "circle",
    "straight", "straight_short",
    "down_arrow", "down_arrow_short",
    "right_arrow", "left_arrow",
    "down_chevron", "up_chevron", "left_chevron", "right_chevron",
})

# Shapes that differ only by stem length — compare margin vs *other* directions.
_UP_ARROW_MARGIN_GROUP   = frozenset({"straight", "straight_short"})
_DOWN_ARROW_MARGIN_GROUP = frozenset({"down_arrow", "down_arrow_short"})


def _same_indicator_margin_bucket(a: str, b: str) -> bool:
    if a == b:
        return True
    if a in _UP_ARROW_MARGIN_GROUP and b in _UP_ARROW_MARGIN_GROUP:
        return True
    if a in _DOWN_ARROW_MARGIN_GROUP and b in _DOWN_ARROW_MARGIN_GROUP:
        return True
    return False


def _best_ncc_excluding_template_key(
    records: list[tuple[float, int, str, float, str]], skip_key: str
) -> float:
    """Best NCC among rows whose ``template_key`` is not *skip_key* (other scales excluded)."""
    cand = [r[0] for r in records if r[2] != skip_key]
    return max(cand) if cand else -np.inf


# Committed UI-built templates (``build_tl_templates_from_labels.py`` writes here).
LABELED_TEMPLATE_DIR = _CODE_DIR / "data" / "tl_templates_labeled"
# Default labels file for the labeling UI / template builder (paths inside are repo-relative).
TL_LABELING_LABELS_JSON = _CODE_DIR / "data" / "tl_labeling" / "labels.json"


class TrafficLightClassifier:
    """Classifies the active color and indicator shape of a traffic light crop."""

    # Lazily-built template cache: S → {label: binary ndarray}
    _templates: dict[int, dict[str, np.ndarray]] = {}
    # Invalidates when S or any labeled PNG on disk changes.
    _template_cache_key: dict[int, tuple[int, tuple[tuple[str, int], ...]]] = {}
    @staticmethod
    def _template_priority(template_key: str) -> int:
        """Lower = preferred when NCC scores tie (UI-labeled samples beat programmatic)."""
        if template_key.startswith("labeled__"):
            return 0
        return 1

    @staticmethod
    def _canonical_template_label(template_key: str) -> str:
        """
        Convert internal template keys to canonical indicator labels.

        Labeled sample templates are loaded as keys:
            labeled__<class>__<sample>
        and class prototypes are loaded as:
            labeled__<class>
        This function maps those back to ``<class>``.
        """
        if template_key.startswith("labeled__"):
            tail = template_key[len("labeled__"):]
            if "__" in tail:
                return tail.split("__", 1)[0]
            return tail
        return template_key


    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, crop_bgr: np.ndarray) -> str:
        """
        Parameters
        ----------
        crop_bgr : BGR image crop of the traffic light bounding box.

        Returns
        -------
        "red" | "yellow" | "green" | "unknown"
        """
        color, _ = self._classify_internal(crop_bgr)
        return color

    def classify_indicator(
        self,
        crop_bgr: np.ndarray,
        color: str | None = None,
    ) -> str:
        """
        Classify the indicator shape of the active lamp.

        Parameters
        ----------
        crop_bgr : BGR image crop of the traffic light bounding box.
        color    : Pre-computed color string.  If None, inferred internally.
                   Passing the already-computed color avoids a second resize.

        Returns
        -------
        "circle" | "left_arrow" | "right_arrow" | "straight" | "down_arrow"
        | "unknown"

        ``straight`` is an upward-pointing arrow; ``down_arrow`` matches
        lane signals with a downward chevron (common for green “go” lanes).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return "unknown"

        orig_h, orig_w = crop_bgr.shape[:2]
        if orig_h < MIN_BBOX_H or orig_w < 4:
            return "unknown"

        # Infer color (and get resized crop) if not provided.
        inferred_color, resized = self._classify_internal(crop_bgr)
        if color is None:
            color = inferred_color
        if color == "unknown" or resized is None:
            return "unknown"

        # Find the best active-region band via vertical search.
        active_patch = self._extract_active_region(resized, color)
        if active_patch is None:
            return "unknown"

        # Bloom guard: heavily saturated region likely masks arrow shape.
        gray_patch = cv2.cvtColor(active_patch, cv2.COLOR_BGR2GRAY)
        if float(gray_patch.mean()) > BLOOM_THRESHOLD:
            return "unknown"

        binary, _ = _shape_binary_mask(active_patch, gray_patch, color)
        if binary is None:
            return "unknown"

        # Largest connected component → normalized S×S binary blob.
        blob = _largest_cc_normalized(binary, SHAPE_S)
        if blob is None:
            return "unknown"

        # Edge-NCC matching: compare Canny outlines of blob vs templates.
        # Outline comparison is more discriminative for arrow direction than
        # matching filled binary areas.
        return self._match_templates(blob, SHAPE_S)

    def classify_indicator_debug(
        self,
        crop_bgr: np.ndarray,
        color: str | None = None,
    ) -> dict:
        """
        Run the full indicator pipeline and return a JSON-serializable dict
        with per-template NCC scores, band-search diagnostics, mask choice,
        and threshold gates — for ``--debug_tl`` tuning.

        Keys always include ``indicator`` (final label) and ``tuning_constants``.
        On early exit, ``early_exit`` explains why ``indicator`` is ``unknown``.
        """
        base: dict = {
            "indicator": "unknown",
            "tuning_constants": {
                "SHAPE_S":              SHAPE_S,
                "MIN_BBOX_H":           MIN_BBOX_H,
                "BLOOM_THRESHOLD":      BLOOM_THRESHOLD,
                "N_BAND_POSITIONS":     N_BAND_POSITIONS,
                "BAND_STRIDE_FRAC":     BAND_STRIDE_FRAC,
                "TEMPLATE_SCALES":      list(TEMPLATE_SCALES),
                "SCORE_FLOOR":          SCORE_FLOOR,
                "SCORE_MARGIN":         SCORE_MARGIN,
                "canny_on_blob":        (50, 150),
                "CIRCLE_BLOB_CIRCULARITY_GATE": CIRCLE_BLOB_CIRCULARITY_GATE,
                "NONDSK_DATADRIVEN_SCORE_FACTOR": NONDSK_DATADRIVEN_SCORE_FACTOR,
                "ARROWLIKE_SCORE_FLOOR": ARROWLIKE_SCORE_FLOOR,
                "ARROWLIKE_SCORE_MARGIN": ARROWLIKE_SCORE_MARGIN,
                "DISK_CIRCLE_SCORE_FLOOR": DISK_CIRCLE_SCORE_FLOOR,
                "DISK_CIRCLE_SCORE_MARGIN": DISK_CIRCLE_SCORE_MARGIN,
            },
        }

        if crop_bgr is None or crop_bgr.size == 0:
            base["early_exit"] = "empty_or_invalid_crop"
            return base

        orig_h, orig_w = crop_bgr.shape[:2]
        base["bbox_hw"] = [int(orig_h), int(orig_w)]
        if orig_h < MIN_BBOX_H or orig_w < 4:
            base["early_exit"] = "bbox_too_small_for_shape"
            return base

        inferred_color, resized = self._classify_internal(crop_bgr)
        base["color_inferred"] = inferred_color
        if color is None:
            color = inferred_color
        base["color_used"] = color

        if resized is not None:
            base["resized_shape_hw"] = [int(resized.shape[0]), int(resized.shape[1])]

        if color == "unknown" or resized is None:
            base["early_exit"] = "color_unknown"
            return base

        active_patch, band_candidates = self._extract_active_region_with_bands(
            resized, color
        )
        base["vertical_band_search"] = band_candidates
        if active_patch is None:
            base["early_exit"] = "no_active_region_band"
            return base

        base["active_patch_hw"] = [int(active_patch.shape[0]), int(active_patch.shape[1])]
        gray_patch = cv2.cvtColor(active_patch, cv2.COLOR_BGR2GRAY)
        gmean = float(gray_patch.mean())
        base["active_gray_mean"] = round(gmean, 2)
        if gmean > BLOOM_THRESHOLD:
            base["early_exit"] = "bloom_guard_mean_above_threshold"
            return base

        binary, mask_method = _shape_binary_mask(active_patch, gray_patch, color)
        if binary is None:
            mask_method = "none"
            base["early_exit"] = "no_binary_mask"
            return base

        base["mask_method"] = mask_method
        base["mask_foreground_frac"] = round(
            float(np.count_nonzero(binary)) / max(binary.size, 1), 4
        )

        blob = _largest_cc_normalized(binary, SHAPE_S)
        if blob is None:
            base["early_exit"] = "no_connected_component_blob"
            return base

        base["blob_nonzero_frac"] = round(
            float(np.count_nonzero(blob)) / max(blob.size, 1), 4
        )

        final, match_debug = self._match_templates_detailed(blob, SHAPE_S)
        base["indicator"] = final
        base["match"] = match_debug
        return base

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _classify_internal(
        self, crop_bgr: np.ndarray
    ) -> tuple[str, np.ndarray | None]:
        """
        Shared resize + split path used by both classify() and
        classify_indicator().

        Returns
        -------
        (color_str, resized_bgr)  where resized_bgr has height STANDARD_H,
        or (``"unknown"``, None) on degenerate input.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return "unknown", None

        h, w = crop_bgr.shape[:2]
        if h < 10 or w < 4:
            return "unknown", None

        scale   = STANDARD_H / h
        new_w   = max(4, int(w * scale))
        resized = cv2.resize(crop_bgr, (new_w, STANDARD_H),
                             interpolation=cv2.INTER_LINEAR)

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        t    = STANDARD_H // 3
        thirds = {
            "red":    gray[:t],
            "yellow": gray[t: 2 * t],
            "green":  gray[2 * t:],
        }
        means = {c: float(r.mean()) for c, r in thirds.items()}

        sorted_colors = sorted(means, key=means.__getitem__, reverse=True)
        winner = sorted_colors[0]
        runner = sorted_colors[1]
        margin = means[winner] - means[runner]

        if means[winner] < MIN_WIN_BRIGHTNESS:
            return "unknown", resized

        if margin >= MARGIN_THRESHOLD:
            return winner, resized

        # Ambiguous brightness → HSV hue tie-break.
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        region_map = {
            "red":    hsv[:t],
            "yellow": hsv[t: 2 * t],
            "green":  hsv[2 * t:],
        }
        hue_scores = {c: _score_color(region_map[c], c) for c in ("red", "yellow", "green")}
        combined   = {c: means[c] + 255 * hue_scores[c] for c in ("red", "yellow", "green")}
        return max(combined, key=combined.__getitem__), resized

    @staticmethod
    def _extract_active_region(
        resized: np.ndarray, color: str
    ) -> np.ndarray | None:
        """
        Return the best active-lamp sub-patch from the resized crop.

        Tries N_BAND_POSITIONS overlapping windows of one-third height,
        centered at the nominal color position (top/mid/bot third), and
        returns the window with the highest combined score:
          score = (fraction of color-matching pixels) × (mean brightness).

        This compensates for housings that are not perfectly centered or
        front-facing.
        """
        patch, _ = TrafficLightClassifier._extract_active_region_with_bands(
            resized, color
        )
        return patch

    @staticmethod
    def _extract_active_region_with_bands(
        resized: np.ndarray, color: str
    ) -> tuple[np.ndarray | None, list[dict]]:
        """
        Same as ``_extract_active_region``, but also returns a list of per-band
        diagnostics for each vertical search candidate.
        """
        _color_to_third = {"red": 0, "yellow": 1, "green": 2}
        band_idx   = _color_to_third.get(color, 1)
        t          = STANDARD_H // 3
        nominal_y  = band_idx * t
        step_px    = max(1, int(t * BAND_STRIDE_FRAC))
        h_total    = resized.shape[0]

        hsv_full = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        ranges   = _COLOR_RANGES.get(color, [])

        best_score = -1.0
        best_patch: np.ndarray | None = None
        candidates: list[dict] = []

        half = N_BAND_POSITIONS // 2
        for i in range(-half, half + 1):
            y0 = int(np.clip(nominal_y + i * step_px, 0, h_total - t))
            y1 = y0 + t
            patch_bgr = resized[y0:y1]
            patch_hsv = hsv_full[y0:y1]

            mask = np.zeros(patch_hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(patch_hsv, lo, hi)

            frac      = float(np.count_nonzero(mask)) / max(mask.size, 1)
            gray_mean = float(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).mean())
            score     = frac * gray_mean

            candidates.append({
                "band_index":      i,
                "y0":              y0,
                "y1":              y1,
                "color_mask_frac": round(frac, 4),
                "gray_mean":       round(gray_mean, 2),
                "band_score":      round(score, 2),
            })

            if score > best_score:
                best_score = score
                best_patch = patch_bgr.copy()

        if candidates:
            mx = max(c["band_score"] for c in candidates)
            first = True
            for c in candidates:
                if c["band_score"] == mx and first:
                    c["selected"] = True
                    first = False
                else:
                    c["selected"] = False

        return best_patch, candidates

    @classmethod
    def _get_templates(cls, S: int) -> dict[str, np.ndarray]:
        """Return (and cache) binary templates at size S×S."""
        fs_id = _indicator_template_fs_identity()
        key = (S, fs_id)
        if cls._templates.get(S) is None or cls._template_cache_key.get(S) != key:
            cls._templates[S] = _build_templates(S)
            cls._template_cache_key[S] = key
        return cls._templates[S]

    def _match_templates_detailed(
        self, blob: np.ndarray, S: int
    ) -> tuple[str, dict]:
        """
        Match blob to templates; return ``(indicator, debug_dict)``.

        ``debug_dict`` includes every ``(label, scale)`` NCC score, gates,
        and whether edge-NCC or binary-NCC was used.
        """
        templates = self._get_templates(S)

        blob_edges = cv2.Canny(blob, 50, 150)
        n_edge_px  = int(np.count_nonzero(blob_edges))
        use_edges  = n_edge_px > 4
        blob_f     = (blob_edges if use_edges else blob).astype(np.float32) / 255.0
        blob_circ  = _blob_contour_circularity(blob)

        combos: list[dict] = []
        # (ncc, priority, template_key, scale, canonical) — sorted later for winner + margin
        records: list[tuple[float, int, str, float, str]] = []

        for label, tmpl in templates.items():
            for scale in TEMPLATE_SCALES:
                new_side = max(4, int(S * scale))
                t_scaled = cv2.resize(tmpl, (new_side, new_side),
                                      interpolation=cv2.INTER_NEAREST)
                t_norm   = cv2.resize(t_scaled, (S, S),
                                      interpolation=cv2.INTER_NEAREST)

                if use_edges:
                    t_cmp = cv2.Canny(t_norm, 50, 150).astype(np.float32) / 255.0
                else:
                    t_cmp = t_norm.astype(np.float32) / 255.0

                score_raw = float(_ncc(blob_f, t_cmp))
                canonical = self._canonical_template_label(label)
                score = score_raw
                if blob_circ < CIRCLE_BLOB_CIRCULARITY_GATE and canonical == "circle":
                    score *= NONDSK_DATADRIVEN_SCORE_FACTOR
                prio = self._template_priority(label)
                entry = {
                    "label": canonical,
                    "template_key": label,
                    "scale": scale,
                    "ncc": round(score, 5),
                }
                if score != score_raw:
                    entry["ncc_raw"] = round(score_raw, 5)
                combos.append(entry)
                records.append((score, prio, label, scale, canonical))

        combos.sort(key=lambda x: -x["ncc"])
        # Highest NCC first; on ties prefer labeled templates over programmatic, then protos.
        records.sort(key=lambda r: (-r[0], r[1]))

        best_score = records[0][0]
        best_template_key = records[0][2]
        best_scale = records[0][3]
        best_label = records[0][4]
        # Another scale of the *same* template must not be the runner-up (ruins margin).
        second_score = _best_ncc_excluding_template_key(records, best_template_key)

        # Margin vs *other indicator classes* only.
        if best_label in _INDICATOR_TEMPLATE_LABELS:
            alt = [
                r[0] for r in records
                if r[4] in _INDICATOR_TEMPLATE_LABELS
                and not _same_indicator_margin_bucket(r[4], best_label)
            ]
            second_for_margin = max(alt) if alt else -np.inf
        else:
            second_for_margin = second_score

        if blob_circ < CIRCLE_BLOB_CIRCULARITY_GATE:
            eff_floor = min(SCORE_FLOOR, ARROWLIKE_SCORE_FLOOR)
            eff_margin_req = ARROWLIKE_SCORE_MARGIN
        else:
            eff_floor = SCORE_FLOOR
            eff_margin_req = SCORE_MARGIN

        if (
            blob_circ >= CIRCLE_BLOB_CIRCULARITY_GATE
            and best_label == "circle"
        ):
            eff_floor = min(eff_floor, DISK_CIRCLE_SCORE_FLOOR)
            eff_margin_req = min(eff_margin_req, DISK_CIRCLE_SCORE_MARGIN)

        pass_floor  = best_score >= eff_floor
        margin      = best_score - second_for_margin
        pass_margin = margin >= eff_margin_req
        final = (
            best_label
            if pass_floor and pass_margin and best_label != "unknown"
            else "unknown"
        )

        debug: dict = {
            "canny_low_high":       (50, 150),
            "match_mode":           "edge_ncc" if use_edges else "binary_ncc",
            "blob_edge_pixels":     n_edge_px,
            "blob_contour_circularity": round(float(blob_circ), 4),
            "SCORE_FLOOR":          SCORE_FLOOR,
            "SCORE_MARGIN":         SCORE_MARGIN,
            "score_floor_effective": eff_floor,
            "score_margin_effective": eff_margin_req,
            "best_raw_label":       best_label,
            "best_template_key":    best_template_key,
            "best_scale":           best_scale,
            "best_ncc":             round(float(best_score), 5),
            "second_best_ncc":      round(float(second_score), 5),
            "second_best_semantic_ncc": round(float(second_for_margin), 5),
            "margin":               round(float(margin), 5),
            "pass_floor":           pass_floor,
            "pass_margin":          pass_margin,
            "final_after_gates":    final,
            "template_combinations": combos,
        }
        return final, debug

    def _match_templates(self, blob: np.ndarray, S: int) -> str:
        """
        Match a normalized S×S binary blob against all templates at multiple
        scales using **edge NCC**: Canny outlines of the blob are compared
        against Canny outlines of each template.

        Comparing outlines is far more discriminative for arrow direction
        than matching filled binary areas where any large solid region can
        accidentally correlate with a filled arrow template.

        Falls back to binary NCC if the blob's edge map is empty (too small
        or fully saturated crop).
        """
        label, _ = self._match_templates_detailed(blob, S)
        return label


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _score_color(hsv: np.ndarray, color: str) -> float:
    """Fraction of pixels in the HSV region matching the given colour."""
    if hsv.size == 0:
        return 0.0
    total = hsv.shape[0] * hsv.shape[1]
    mask  = np.zeros((hsv.shape[0], hsv.shape[1]), dtype=np.uint8)
    for lo, hi in _COLOR_RANGES[color]:
        mask |= cv2.inRange(hsv, lo, hi)
    return float(np.count_nonzero(mask)) / total


def _brightness_mask(gray: np.ndarray) -> np.ndarray | None:
    """
    Build a binary (0/255) mask using Otsu thresholding on a grayscale patch.

    Preferred over ``_color_mask`` for shape extraction on the already-
    isolated active region: the active patch IS the bright lamp, so Otsu
    naturally thresholds background glow from the lamp core without needing
    colour knowledge, and avoids over-filling with wide HSV ranges.

    Returns None when the patch lacks sufficient contrast (e.g. fully
    saturated / uniform white) or yields an empty mask after open/close.
    """
    if gray is None or gray.size == 0:
        return None
    contrast = int(gray.max()) - int(gray.min())
    if contrast < 20:
        return None

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Gentle morphology. On small active-lamp patches, MORPH_OPEN often deletes a
    # dimmer vertical stem while keeping the bright chevron; close-only preserves
    # thin structure better before largest-CC normalization.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    h, w = gray.shape[:2]
    if h * w <= 2600:
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    else:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    if np.count_nonzero(binary) == 0:
        return None
    return binary


def _shape_binary_mask(
    patch_bgr: np.ndarray, gray: np.ndarray, color: str
) -> tuple[np.ndarray | None, str]:
    """
    Otsu on gray, optionally gated by HSV color on the active patch.

    When Otsu foreground covers a large fraction of the patch, it often includes
    housing, reflections, or a second unlit lens (common on red/yellow crops).
    ``cv2.bitwise_and`` with the lamp color keeps the mask on the lit bulb.
    For compact arrow blobs (small Otsu area), Otsu alone is kept so stems/chevrons
    are not stripped by a coarse color mask.
    """
    bm = _brightness_mask(gray)
    if bm is None:
        cm = _color_mask(patch_bgr, color)
        return cm, "color"
    cm = _color_mask(patch_bgr, color)
    if cm is None:
        return bm, "otsu"
    n_b = int(np.count_nonzero(bm))
    n_c = int(np.count_nonzero(cm))
    otsu_frac = n_b / max(bm.size, 1)
    if otsu_frac <= 0.22:
        return bm, "otsu"
    inter = cv2.bitwise_and(bm, cm)
    n_i = int(np.count_nonzero(inter))
    min_px = max(12, int(0.02 * bm.size))
    if n_i < min_px:
        return bm, "otsu"
    frac_of_otsu = n_i / max(n_b, 1)
    frac_of_color = n_i / max(n_c, 1)
    if frac_of_otsu >= 0.06 or frac_of_color >= 0.25:
        return inter, "otsu_color"
    return bm, "otsu"


def _color_mask(patch_bgr: np.ndarray, color: str) -> np.ndarray | None:
    """
    Build a binary (0/255) mask by color-thresholding the patch in HSV,
    then clean it with morphological open → close.

    Used only as a fallback when ``_brightness_mask`` fails (e.g. highly
    monochromatic / desaturated lamp).  The wide HSV saturation floors
    that make this good for colour tiebreaking also cause it to over-fill
    the halo around small lamps, erasing arrow detail.

    Returns None if the mask is effectively empty after morphology.
    """
    if patch_bgr is None or patch_bgr.size == 0:
        return None

    hsv  = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in _COLOR_RANGES.get(color, []):
        mask |= cv2.inRange(hsv, lo, hi)

    # Kernel size proportional to patch width (gentler than //8 so arrow
    # tips are less swallowed by open/close on small crops).
    ksize  = max(3, patch_bgr.shape[1] // 12) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    if np.count_nonzero(mask) == 0:
        return None
    return mask


def _largest_cc_normalized(binary: np.ndarray, S: int) -> np.ndarray | None:
    """
    Find the largest connected component in *binary*, crop to its tight
    bounding box, pad to a square, resize to S×S.

    Returns a uint8 binary image (0/255) of size S×S, or None if the mask
    is empty or the largest CC is too small.
    """
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if n_labels < 2:
        return None

    # Label 0 is background; find largest foreground label.
    areas   = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1   # +1 to account for background offset

    if areas[largest - 1] < 4:
        return None

    cc_mask = (labels == largest).astype(np.uint8) * 255

    x  = stats[largest, cv2.CC_STAT_LEFT]
    y  = stats[largest, cv2.CC_STAT_TOP]
    bw = stats[largest, cv2.CC_STAT_WIDTH]
    bh = stats[largest, cv2.CC_STAT_HEIGHT]

    if bw < 2 or bh < 2:
        return None

    roi  = cc_mask[y: y + bh, x: x + bw]
    side = max(bw, bh)

    # Centre the CC in a square canvas.
    padded   = np.zeros((side, side), dtype=np.uint8)
    pad_top  = (side - bh) // 2
    pad_left = (side - bw) // 2
    padded[pad_top: pad_top + bh, pad_left: pad_left + bw] = roi

    return cv2.resize(padded, (S, S), interpolation=cv2.INTER_NEAREST)


def _fit_to_square(img: np.ndarray, S: int) -> np.ndarray:
    """Centre-pad or centre-crop *img* to exactly S×S."""
    h, w = img.shape[:2]
    if h == S and w == S:
        return img

    out = np.zeros((S, S), dtype=img.dtype)
    y0  = max(0, (h - S) // 2)
    x0  = max(0, (w - S) // 2)
    src = img[y0: y0 + min(S, h), x0: x0 + min(S, w)]
    dy  = (S - src.shape[0]) // 2
    dx  = (S - src.shape[1]) // 2
    out[dy: dy + src.shape[0], dx: dx + src.shape[1]] = src
    return out


def _blob_contour_circularity(blob_u8: np.ndarray) -> float:
    """
    Isoperimetric ratio :math:`4\pi A / P^2` for the largest foreground contour.

    ~1 for a filled disk, lower for spiky / elongated arrow silhouettes.  Used to
    avoid ``circle`` templates winning on arrow-like blobs via weak edge NCC.
    """
    if blob_u8 is None or blob_u8.size == 0:
        return 0.0
    b = (blob_u8 > 0).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    a = abs(cv2.contourArea(c))
    p = cv2.arcLength(c, True)
    if p < 1e-6:
        return 0.0
    return float(4.0 * np.pi * a / (p * p))


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized cross-correlation between two float arrays, result in [-1, 1]."""
    a_flat = a.ravel()
    b_flat = b.ravel()
    a_m    = a_flat - a_flat.mean()
    b_m    = b_flat - b_flat.mean()
    denom  = np.linalg.norm(a_m) * np.linalg.norm(b_m)
    if denom < 1e-9:
        return 0.0
    return float(np.dot(a_m, b_m) / denom)


def _indicator_template_fs_identity() -> tuple[tuple[str, int], ...]:
    """
    Fingerprint of UI-labeled template PNGs (mtimes) for cache invalidation.

    Auto-built ``proto_*.png`` strips are not loaded; only
    ``Code/data/tl_templates_labeled`` is tracked here.
    """
    rows: list[tuple[str, int]] = []
    if LABELED_TEMPLATE_DIR.is_dir():
        for p in sorted(LABELED_TEMPLATE_DIR.rglob("*.png")):
            try:
                st = p.stat()
                rows.append((p.as_posix(), int(st.st_mtime_ns)))
            except OSError:
                continue
    return tuple(rows)


def _build_templates(S: int) -> dict[str, np.ndarray]:
    """
    Programmatically draw binary (0/255) S×S templates for each indicator shape.

    Template families:
      circle          – circular ring (ball signal)
      straight        – up-arrow with long shaft
      straight_short  – up-arrow with short shaft (more head relative to stem)
      down_arrow      – down-arrow with long shaft
      down_arrow_short– down-arrow with short shaft
      right_arrow     – horizontal arrow pointing right
      left_arrow      – horizontal arrow pointing left (mirror of right)
      down_chevron    – bare V-shape pointing down (no shaft); matches the
                        bold arrowhead-only signals common in lane lights
      up_chevron      – bare Λ-shape pointing up
      left_chevron    – bare < pointing left
      right_chevron   – bare > pointing right
    """
    templates: dict[str, np.ndarray] = {}
    margin     = max(2, S // 8)
    shaft_thick = max(2, S // 10)

    # ---- circle -------------------------------------------------------
    c_img     = np.zeros((S, S), dtype=np.uint8)
    cx, cy    = S // 2, S // 2
    r         = max(2, int(S * 0.38))
    cv2.circle(c_img, (cx, cy), r, 255, thickness=max(2, S // 8))
    templates["circle"] = c_img

    # ---- helper: vertical arrow up with configurable shaft fraction ----
    def _vert_up_arrow(head_frac: float) -> np.ndarray:
        """head_frac: fraction of S that the head occupies (0.25–0.6)."""
        img        = np.zeros((S, S), dtype=np.uint8)
        mid_x      = S // 2
        head_h     = max(4, int(S * head_frac))
        shaft_top  = margin + head_h
        shaft_bot  = S - margin
        if shaft_bot > shaft_top:
            cv2.line(img, (mid_x, shaft_bot), (mid_x, shaft_top),
                     255, thickness=shaft_thick)
        head_pts = np.array([
            [mid_x,            margin],
            [mid_x - S // 4,   margin + head_h],
            [mid_x + S // 4,   margin + head_h],
        ], dtype=np.int32)
        cv2.fillPoly(img, [head_pts], 255)
        return img

    templates["straight"]       = _vert_up_arrow(0.28)   # standard
    templates["straight_short"] = _vert_up_arrow(0.50)   # big head, short stem
    templates["down_arrow"]       = cv2.flip(templates["straight"],       0)
    templates["down_arrow_short"] = cv2.flip(templates["straight_short"], 0)

    # ---- helper: horizontal arrow right with configurable head frac ----
    def _horiz_right_arrow(head_frac: float) -> np.ndarray:
        img        = np.zeros((S, S), dtype=np.uint8)
        mid_y      = S // 2
        head_w     = max(4, int(S * head_frac))
        shaft_left = margin
        shaft_right = S - margin - head_w
        if shaft_right > shaft_left:
            cv2.line(img, (shaft_left, mid_y), (shaft_right, mid_y),
                     255, thickness=shaft_thick)
        head_pts = np.array([
            [S - margin,              mid_y],
            [S - margin - head_w,     mid_y - S // 4],
            [S - margin - head_w,     mid_y + S // 4],
        ], dtype=np.int32)
        cv2.fillPoly(img, [head_pts], 255)
        return img

    templates["right_arrow"] = _horiz_right_arrow(0.28)
    templates["left_arrow"]  = cv2.flip(templates["right_arrow"], 1)

    # ---- chevrons: bare arrowhead with no shaft ------------------------
    # These match real lane-turn signals where only the bold arrowhead is
    # visible in the active lamp region (the thin shaft is often not lit or
    # falls outside the active third).
    chev_thick = max(3, S // 6)   # thicker stroke for the bold V look
    chev_marg  = max(1, S // 10)

    dc_img = np.zeros((S, S), dtype=np.uint8)
    mid_x  = S // 2
    top_y  = chev_marg
    bot_y  = S - chev_marg
    cv2.line(dc_img, (chev_marg,   top_y), (mid_x, bot_y), 255, chev_thick)
    cv2.line(dc_img, (S - chev_marg, top_y), (mid_x, bot_y), 255, chev_thick)
    templates["down_chevron"]  = dc_img
    templates["up_chevron"]    = cv2.flip(dc_img, 0)
    templates["right_chevron"] = cv2.rotate(dc_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    templates["left_chevron"]  = cv2.rotate(dc_img, cv2.ROTATE_90_CLOCKWISE)

    # ---- class-labeled templates built from UI labels ---------------------
    # Folder structure:
    #   Code/data/tl_templates_labeled/
    #     <class>.png                          # class prototype
    #     <class>/<sample>.png                 # per-sample templates
    if LABELED_TEMPLATE_DIR.is_dir():
        # Class prototype files at root (exclude unknown/ignore classes).
        for class_png in sorted(LABELED_TEMPLATE_DIR.glob("*.png")):
            cls = class_png.stem
            if cls in ("ignore", "unknown"):
                continue
            img = cv2.imread(str(class_png), cv2.IMREAD_GRAYSCALE)
            if img is None or img.size == 0:
                continue
            img = cv2.resize(img, (S, S), interpolation=cv2.INTER_NEAREST)
            img = (img > 0).astype(np.uint8) * 255
            if np.count_nonzero(img) < 4:
                continue
            templates[f"labeled__{cls}"] = img

        # Per-sample templates nested under class folders.
        for class_dir in sorted(LABELED_TEMPLATE_DIR.iterdir()):
            if not class_dir.is_dir():
                continue
            cls = class_dir.name
            if cls in ("ignore", "unknown"):
                continue
            for sample_png in sorted(class_dir.glob("*.png")):
                img = cv2.imread(str(sample_png), cv2.IMREAD_GRAYSCALE)
                if img is None or img.size == 0:
                    continue
                img = cv2.resize(img, (S, S), interpolation=cv2.INTER_NEAREST)
                img = (img > 0).astype(np.uint8) * 255
                if np.count_nonzero(img) < 4:
                    continue
                templates[f"labeled__{cls}__{sample_png.stem}"] = img

    return templates
