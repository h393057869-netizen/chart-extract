"""CV geometry module for chart-extract.

Handles: circle detection, image normalization, planet dot detection,
zodiac ring calibration, and house boundary detection.
"""

import math
import os
import yaml
import numpy as np
import cv2


# --- Config loading ---
_config = None


def _load_config():
    global _config
    if _config is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "chart_extract_config.yaml",
        )
        with open(config_path) as f:
            _config = yaml.safe_load(f)
    return _config


# --- Preprocessing ---


def preprocess_image(image_path: str) -> tuple[np.ndarray, dict]:
    """Load, detect chart circle, crop and normalize to 2000x2000.

    Args:
        image_path: Path to JPEG or PNG natal chart screenshot.

    Returns:
        (normalized_img_bgr, info_dict) where info_dict contains:
          center_x, center_y, radius, original_size, crop_bounds
    """
    cfg = _load_config()
    target = cfg["image"]["target_size"]

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    original_h, original_w = img.shape[:2]

    # Detect chart circle
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=100,
        param1=cfg["preprocessing"]["hough"]["param1"],
        param2=cfg["preprocessing"]["hough"]["param2"],
        minRadius=cfg["preprocessing"]["hough"]["min_radius"],
        maxRadius=cfg["preprocessing"]["hough"]["max_radius"],
    )

    # Validate that a detected circle is plausible — center near image center
    def _circle_is_plausible(c, w, h):
        """Circle center should be within ~40% of image center."""
        icx, icy = w // 2, h // 2
        dx = abs(c[0] - icx) / w
        dy = abs(c[1] - icy) / h
        max_dev = cfg["preprocessing"]["hough"].get("center_max_deviation", 0.4)
        return dx <= max_dev and dy <= max_dev

    if circles is None or len(circles) == 0:
        # Fallback: assume chart fills most of the image
        cx, cy = original_w // 2, original_h // 2
        r = min(original_w, original_h) // 2
    else:
        # Take the largest *plausible* circle
        plausible = [c for c in circles[0] if _circle_is_plausible(c, original_w, original_h)]
        if not plausible:
            cx, cy = original_w // 2, original_h // 2
            r = min(original_w, original_h) // 2
        else:
            largest = max(plausible, key=lambda c: c[2])
            cx, cy, r = int(largest[0]), int(largest[1]), int(largest[2])

    # Crop square around circle
    margin = cfg["preprocessing"]["crop_margin"]
    side = int(r * 2 * margin)
    side = min(side, original_w, original_h)

    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(original_w, x1 + side)
    y2 = min(original_h, y1 + side)

    cropped = img[y1:y2, x1:x2]

    # Resize to target
    normalized = cv2.resize(cropped, (target, target), interpolation=cv2.INTER_CUBIC)

    # Recalculate center in normalized coordinates
    scale = target / (x2 - x1)
    norm_cx = int((cx - x1) * scale)
    norm_cy = int((cy - y1) * scale)
    norm_r = int(r * scale)

    info = {
        "center_x": norm_cx,
        "center_y": norm_cy,
        "radius": norm_r,
        "scale": scale,
        "original_size": (original_w, original_h),
        "crop_bounds": (x1, y1, x2, y2),
    }
    return normalized, info


# --- Planet dot detection ---


def detect_planet_dots(img: np.ndarray, info: dict) -> list[dict]:
    """Detect colored planet marker dots in the normalized chart image.

    Uses HSV color segmentation to find small colorful circles inside
    the planet ring zone (0.3R to 0.48R from center).

    Args:
        img: BGR image normalized to 2000x2000.
        info: Dict from preprocess_image with center_x, center_y, radius.

    Returns:
        List of dicts: [{x, y, pixel_angle, color_label, radius}]
        pixel_angle is degrees clockwise from 3-o'clock position (OpenCV convention).
    """
    cfg = _load_config()
    cx, cy = info["center_x"], info["center_y"]
    R = info["radius"]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    all_contours = []
    for h_range in cfg["planet_dots"]["hsv_ranges"]:
        lower = np.array(h_range[:3])
        upper = np.array(h_range[3:])
        mask = cv2.inRange(hsv, lower, upper)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        all_contours.extend(contours)

    dots = []
    inner = cfg["label_zones"]["planet"]["inner_ratio"] * R
    outer = cfg["label_zones"]["planet"]["outer_ratio"] * R
    min_r = cfg["planet_dots"]["min_radius"]
    max_r = cfg["planet_dots"]["max_radius"]
    min_area = cfg["planet_dots"].get("min_contour_area", 3)

    for cnt in all_contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        (px, py), pr = cv2.minEnclosingCircle(cnt)
        if pr < min_r or pr > max_r:
            continue

        # Check if dot is inside planet ring zone
        dist = math.sqrt((px - cx) ** 2 + (py - cy) ** 2)
        if dist < inner or dist > outer:
            continue

        # Compute pixel angle (0 = 3 o'clock, clockwise)
        pixel_angle = math.degrees(math.atan2(py - cy, px - cx)) % 360

        dots.append(
            {
                "x": int(px),
                "y": int(py),
                "pixel_angle": round(pixel_angle, 2),
                "radius": round(pr, 1),
                "distance_from_center": round(dist, 1),
            }
        )

    # Deduplicate: dots within 5px of each other -> keep the one with larger radius
    dots.sort(key=lambda d: d["pixel_angle"])
    deduped = []
    for dot in dots:
        if not deduped:
            deduped.append(dot)
            continue
        prev = deduped[-1]
        # Check angle proximity (handling 0/360 wrap)
        angle_diff = min(
            abs(dot["pixel_angle"] - prev["pixel_angle"]),
            360 - abs(dot["pixel_angle"] - prev["pixel_angle"]),
        )
        if angle_diff < 2.0:  # within ~2 degrees -> likely same dot
            # Keep the one with larger radius (more confident circle fit)
            if dot["radius"] > prev["radius"]:
                deduped[-1] = dot
        else:
            deduped.append(dot)

    return deduped


# --- Zodiac ring calibration ---


def calibrate_zodiac_ring(
    ocr_zodiac_labels: list[dict],
    info: dict,
) -> float:
    """Calibrate zodiac ring using OCR-extracted constellation labels.

    Given 8-12 zodiac labels with their pixel coordinates, fit a 30-degree
    equal-spacing model to determine the pixel angle corresponding to
    0 Aries (ecliptic origin).

    Args:
        ocr_zodiac_labels: List of dicts with keys: text (cn short form),
                           center_x, center_y (or x, y).
        info: Dict from preprocess_image.

    Returns:
        offset_angle: The pixel angle (degrees) that maps to 0 ecliptic
        longitude (start of Aries). Add this to convert pixel->ecliptic.
    """
    from astro_calc import SHORT_TO_FULL, SIGN_NAMES_CN

    cx, cy = info["center_x"], info["center_y"]

    # Build known order: Aries=0, Taurus=1, ..., Pisces=11
    # Map short form -> expected index
    offsets = []
    for label in ocr_zodiac_labels:
        text = label.get("text", "").strip()
        lx = label.get("center_x", label.get("x", 0))
        ly = label.get("center_y", label.get("y", 0))

        full_name = SHORT_TO_FULL.get(text, text)
        if full_name not in SIGN_NAMES_CN:
            continue

        expected_idx = SIGN_NAMES_CN.index(full_name)
        expected_angle = expected_idx * 30.0  # ecliptic angle for this sign start

        # Pixel angle of this label
        pixel_angle = math.degrees(math.atan2(ly - cy, lx - cx)) % 360

        # ecliptic_angle = (360 - pixel_angle + offset) % 360
        # Solve for offset when ecliptic_angle == expected_angle:
        #   expected = (360 - pixel_angle + offset) % 360
        #   offset = (expected + pixel_angle - 360) % 360
        #   offset = (pixel_angle + expected_angle) % 360
        offset = (pixel_angle + expected_angle) % 360
        offsets.append(offset)

    if len(offsets) < 8:
        raise ValueError(
            f"Need at least 8 zodiac labels for calibration, got {len(offsets)}"
        )

    # Circular mean for robust offset estimation
    offset_mean = _circular_mean(offsets)
    return round(offset_mean, 2)


def _circular_mean(angles_deg: list[float]) -> float:
    """Compute circular mean of angles in degrees."""
    radians = [math.radians(a) for a in angles_deg]
    sin_sum = sum(math.sin(r) for r in radians)
    cos_sum = sum(math.cos(r) for r in radians)
    mean = math.degrees(math.atan2(sin_sum, cos_sum)) % 360
    return mean


def pixel_angle_to_ecliptic(pixel_angle: float, zodiac_offset: float) -> float:
    """Convert a pixel angle to ecliptic longitude.

    Pixel angle: 0 = 3-o'clock, increases clockwise (OpenCV convention).
    Ecliptic: 0 = Aries, increases counter-clockwise.

    Transform: ecliptic = (360 - pixel_angle + zodiac_offset) % 360
    """
    return (360 - pixel_angle + zodiac_offset) % 360


# --- House detection ---


def detect_house_boundaries(
    ocr_house_labels: list[dict],
    info: dict,
    zodiac_offset: float = 0.0,
) -> list[float]:
    """Determine 12 house boundary angles in ecliptic longitude.

    Uses OCR-read house number labels (1-12) to determine where each
    house cusp falls. Pixel angles are converted to ecliptic longitudes
    via pixel_angle_to_ecliptic using the provided zodiac_offset.

    Args:
        ocr_house_labels: List of dicts with text (digit "1"-"12"),
                          center_x, center_y.
        info: Dict from preprocess_image.
        zodiac_offset: Calibrated offset from calibrate_zodiac_ring.

    Returns:
        List of 12 floats: ecliptic longitude of each house cusp (1-12).
    """
    cx, cy = info["center_x"], info["center_y"]

    house_angles = {}  # house_num -> pixel_angle
    for label in ocr_house_labels:
        text = label.get("text", "").strip()
        try:
            house_num = int(text)
        except ValueError:
            continue
        if house_num < 1 or house_num > 12:
            continue

        lx = label.get("center_x", label.get("x", 0))
        ly = label.get("center_y", label.get("y", 0))
        pixel_angle = math.degrees(math.atan2(ly - cy, lx - cx)) % 360
        house_angles[house_num] = pixel_angle

    if len(house_angles) < 8:
        # Not enough labels: assume equal houses starting from 0 (fallback)
        boundaries_pixel = [i * 30 for i in range(12)]
    elif 1 in house_angles:
        # When house 1 is known, use its position as ASC
        # and assume equal 30-degree intervals
        asc_pixel = house_angles[1]
        boundaries_pixel = [(asc_pixel - i * 30) % 360 for i in range(12)]
    else:
        # Fallback: equal from 0
        boundaries_pixel = [i * 30 for i in range(12)]

    # Convert pixel angles to ecliptic longitudes
    return [pixel_angle_to_ecliptic(b, zodiac_offset) for b in boundaries_pixel]


def assign_house(longitude: float, boundaries: list[float]) -> int:
    """Assign a planet to a house based on its ecliptic longitude.

    Args:
        longitude: Ecliptic longitude (0-360).
        boundaries: 12 house cusp longitudes (index 0 = cusp of house 1).

    Returns:
        House number (1-12).
    """
    for i in range(12):
        start = boundaries[i]
        end = boundaries[(i + 1) % 12]

        # Handle wrap-around
        if start <= end:
            if start <= longitude < end:
                return i + 1
        else:
            if longitude >= start or longitude < end:
                return i + 1

    return 1  # fallback
