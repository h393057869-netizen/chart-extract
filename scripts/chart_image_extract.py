#!/usr/bin/env python3
"""chart-extract: Extract aspect data from 测测 natal chart screenshots.

Usage:
    python3 scripts/chart_image_extract.py --input chart.png --output result.md

Main pipeline:
    preprocess → OCR labels → geometry (dots/zodiac/houses)
    → label matching → aspect calculation → Markdown assembly
"""

import argparse
import math
import os
import sys

# Ensure we can import sibling modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runtime_bootstrap import ensure_runtime_python
from chart_geometry import (
    preprocess_image,
    detect_planet_dots,
    calibrate_zodiac_ring,
    pixel_angle_to_ecliptic,
    detect_house_boundaries,
    assign_house,
)
from chart_ocr import (
    extract_labels_paddleocr,
    filter_and_classify_labels,
    vlm_fallback_missing,
)
from astro_calc import (
    PLANET_NAMES_CN,
    longitude_to_sign_degree,
    calculate_aspects,
)
from output_assembler import assemble_markdown


PLANET_CN_TO_KEY = {
    "日": "太阳", "月": "月亮", "水": "水星", "金": "金星", "火": "火星",
    "木": "木星", "土": "土星", "天": "天王星", "海": "海王星", "冥": "冥王星",
    "升": "上升",
}

# Axes that can be derived from Asc
AXIS_OFFSETS = {
    "下降": 180,
    "天顶": 270,
    "天底": 90,
}


def match_labels_to_dots(
    planet_labels: list[dict],
    planet_dots: list[dict],
    info: dict | None = None,  # reserved: chart geometry metadata
    max_dist: int = 40,
) -> dict[str, dict]:
    """Match planet text labels to detected marker dots.

    Rule: label should be in upper-right quadrant relative to its dot.
    For each label, find the nearest dot within max_dist pixels.

    Returns:
        {planet_name_cn: {x, y, pixel_angle}, ...}
    """
    matched = {}

    # For each dot, find the best label
    used_labels = set()
    for dot in planet_dots:
        dx, dy = dot["x"], dot["y"]
        best_label = None
        best_dist = float("inf")

        for i, label in enumerate(planet_labels):
            if i in used_labels:
                continue
            lx, ly = label["center_x"], label["center_y"]
            dist = math.sqrt((lx - dx)**2 + (ly - dy)**2)

            if dist <= max_dist and dist < best_dist:
                # Check upper-right quadrant
                if lx >= dx and ly <= dy:  # label is right-of and above dot
                    best_dist = dist
                    best_label = (i, label)

        if best_label is not None:
            i, label = best_label
            used_labels.add(i)
            planet_key = PLANET_CN_TO_KEY.get(label["text"], label["text"])
            matched[planet_key] = {
                "x": dx,
                "y": dy,
                "pixel_angle": dot["pixel_angle"],
                "label_text": label["text"],
                "label_confidence": label["confidence"],
            }

    return matched


def extract_chart(image_path: str, case_name: str = "未命名") -> str:
    """Run the full extraction pipeline.

    Args:
        image_path: Path to natal chart screenshot.
        case_name: Name for the output document.

    Returns:
        Complete Markdown string ready to write to file.
    """
    # Module 0: Preprocess
    img, info = preprocess_image(image_path)
    cx, cy, R = info["center_x"], info["center_y"], info["radius"]

    # Module 2: OCR labels
    raw_labels = extract_labels_paddleocr(img)
    classified = filter_and_classify_labels(raw_labels, info)

    planet_labels = classified["planets"]
    zodiac_labels = classified["zodiac"]
    house_labels = classified["houses"]

    # Module 1: Geometry
    # 1b. Zodiac calibration
    try:
        zodiac_offset = calibrate_zodiac_ring(zodiac_labels, info)
        zodiac_ok = len(zodiac_labels)
    except ValueError as e:
        print(f"WARNING: Zodiac calibration failed: {e}. Assuming offset=0.")
        zodiac_offset = 0.0
        zodiac_ok = 0

    # 1c. Planet dots
    planet_dots = detect_planet_dots(img, info)

    # Module 3: Label-dot matching
    matched = match_labels_to_dots(planet_labels, planet_dots, info)

    # Fallback: when few dots found, use label positions directly
    # (labels are ~3-5px from dots = ~1° error, within ±2° spec)
    if len(matched) < 5:
        print(f"INFO: Only {len(matched)} planet dots matched. "
              f"Falling back to OCR label positions for remaining planets.")
        for label in planet_labels:
            text = label.get("text", "")
            planet_cn = PLANET_CN_TO_KEY.get(text, text)
            if planet_cn not in matched and planet_cn in PLANET_NAMES_CN:
                matched[planet_cn] = {
                    "x": int(label["center_x"]),
                    "y": int(label["center_y"]),
                    "pixel_angle": label["pixel_angle"],
                    "label_text": text,
                    "label_confidence": label.get("confidence", 0),
                    "source": "ocr_label_fallback",
                }

    # If we have fewer than 8 matched planets, warn
    missing_planets = set(PLANET_NAMES_CN) - set(matched.keys())
    if len(matched) < 8 and missing_planets:
        print(f"WARNING: Only {len(matched)}/10 planets matched. "
              f"Missing: {missing_planets}")
        # Attempt VLM fallback for missing planets
        try:
            vlm_results = vlm_fallback_missing(img, list(missing_planets), info)
            if vlm_results:
                for planet_cn, vlm_data in vlm_results.items():
                    if planet_cn not in matched:
                        matched[planet_cn] = vlm_data
                        print(f"  VLM recovered: {planet_cn}")
        except Exception as e:
            print(f"  VLM fallback failed: {e}")

    # 1d. Convert pixel angles to ecliptic longitudes
    planet_longitudes = {}
    for planet_cn, dot_info in matched.items():
        pixel_angle = dot_info["pixel_angle"]
        longitude = pixel_angle_to_ecliptic(pixel_angle, zodiac_offset)
        planet_longitudes[planet_cn] = longitude

    # 1e. House detection (returns ecliptic longitudes already)
    try:
        house_boundaries_ecl = detect_house_boundaries(
            house_labels, info, zodiac_offset
        )
        house_ok = len(house_labels)
    except Exception as e:
        print(f"WARNING: House detection failed: {e}. Using equal houses.")
        house_boundaries_ecl = [i * 30 for i in range(12)]
        house_ok = 0

    # Module 4: Aspect calculation
    aspects = calculate_aspects(planet_longitudes)

    # Build planet rows for output
    planet_rows = []
    for planet_cn in PLANET_NAMES_CN:
        if planet_cn in planet_longitudes:
            lng = planet_longitudes[planet_cn]
            sign_cn, degree = longitude_to_sign_degree(lng)
            house = assign_house(lng, house_boundaries_ecl)
            planet_rows.append({
                "name": planet_cn,
                "sign_cn": sign_cn,
                "degree": degree,
                "house": house,
                "retrograde": "",  # v0.1: not detected
            })

    # Add Asc if detected
    if "上升" in matched:
        lng = planet_longitudes.get("上升")
        if lng is not None:
            sign_cn, degree = longitude_to_sign_degree(lng)
            planet_rows.append({
                "name": "Asc 上升点",
                "sign_cn": sign_cn,
                "degree": degree,
                "house": 1,
                "retrograde": "",
            })

            # Derived axes
            for axis_name, offset in AXIS_OFFSETS.items():
                axis_lng = (lng + offset) % 360
                as_sign, as_deg = longitude_to_sign_degree(axis_lng)
                planet_rows.append({
                    "name": f"{axis_name}",
                    "sign_cn": as_sign,
                    "degree": as_deg,
                    "house": None,
                    "retrograde": "",
                })

    # Module 5: Assemble
    meta = {
        "case_name": case_name,
        "extraction_method": f"chart-extract v0.1 (zodiac_offset={zodiac_offset:.1f}°)",
        "planet_confidence": f"{len(matched)}/10",
        "zodiac_confidence": f"{zodiac_ok}/12",
        "house_confidence": f"{house_ok}/12",
    }

    return assemble_markdown(planet_rows, aspects, meta)


def main():
    parser = argparse.ArgumentParser(
        description="chart-extract: 从测测星盘截图提取相位数据"
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="星盘截图路径 (JPEG/PNG)"
    )
    parser.add_argument(
        "--output", "-o", required=True,
        help="输出 Markdown 文件路径"
    )
    parser.add_argument(
        "--name", "-n", default="未命名",
        help="个案名称 (默认: 未命名)"
    )
    args = parser.parse_args()

    # Ensure runtime
    python_path = ensure_runtime_python()
    if python_path != sys.executable:
        # Re-exec inside runtime venv
        os.execv(python_path, [python_path] + sys.argv)

    print(f"Processing: {args.input}")
    markdown = extract_chart(args.input, args.name)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(markdown)

    print(f"Output: {args.output}")
    print(f"Done. Feed this file to zx-phase-hook.")


if __name__ == "__main__":
    main()
