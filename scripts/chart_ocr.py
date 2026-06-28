"""OCR module for chart-extract.

Handles text extraction via PaddleOCR (primary) and VLM (targeted fallback).
"""

from __future__ import annotations

import math
import yaml
import os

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


def extract_labels_paddleocr(img: np.ndarray) -> list[dict]:
    """Extract all text labels from image using PaddleOCR.

    Args:
        img: BGR image (normalized 2000x2000).

    Returns:
        List of dicts: [{text, confidence, bbox, center_x, center_y}, ...]
    """
    import logging
    from paddleocr import PaddleOCR

    cfg = _load_config()
    ocr_cfg = cfg["ocr"]["paddleocr"]

    # Suppress PaddleOCR's verbose model-download and creation output
    for _logger_name in ("paddleocr", "ppocr", "paddlex", "modelscope"):
        logging.getLogger(_logger_name).setLevel(logging.WARNING)

    ocr = PaddleOCR(lang=ocr_cfg["lang"])
    results = ocr.predict(img)

    labels = []
    if results and len(results) > 0:
        ocr_result = results[0]  # OCRResult (dict-like)
        rec_texts = ocr_result.get("rec_texts", [])
        rec_scores = ocr_result.get("rec_scores", [])
        dt_polys = ocr_result.get("dt_polys", [])

        for i in range(len(rec_texts)):
            text = rec_texts[i]
            confidence = rec_scores[i]
            bbox = dt_polys[i]  # numpy array shape (4,2)

            # Compute bbox center
            xs = [float(p[0]) for p in bbox]
            ys = [float(p[1]) for p in bbox]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)

            labels.append(
                {
                    "text": text.strip(),
                    "confidence": round(float(confidence), 3),
                    "bbox": bbox,
                    "center_x": round(cx, 1),
                    "center_y": round(cy, 1),
                }
            )

    return labels


def route_by_confidence(labels, info):
    """Assign a confidence tier to each classified label.

    Tiers:
      - ≥0.9 → status="adopted"
      - 0.6–0.9 → status="verify"
      - <0.6  → status="vlm_fallback"

    Args:
        labels: List of classified label dicts (must have "confidence").
        info: Dict from preprocess_image (reserved for future use).

    Returns:
        The same list with a "status" key added to each label dict.
        Callers should collect labels whose status is "vlm_fallback" and
        pass them to vlm_fallback_missing().
    """
    for label in labels:
        conf = label.get("confidence", 0)
        if conf >= 0.9:
            label["status"] = "adopted"
        elif conf >= 0.6:
            label["status"] = "verify"
        else:
            label["status"] = "vlm_fallback"
    return labels


def _split_merged_labels(raw_labels: list[dict]) -> list[dict]:
    """Split multi-character labels where each char is a valid planet/zodiac symbol.

    PaddleOCR sometimes merges adjacent single-char labels (e.g. "顶冥", "火土").
    When each character is independently valid, create separate label entries
    with approximate positions derived from the bbox split.
    """
    valid_planet_chars = set("日月水金火木土天海冥升降顶底北交")
    valid_zodiac_chars = set("羊牛双蟹狮处秤蝎射摩瓶鱼")
    valid_all = valid_planet_chars | valid_zodiac_chars

    expanded = []
    for label in raw_labels:
        text = label.get("text", "")
        if len(text) <= 1:
            expanded.append(label)
            continue

        # Check if all chars are valid astro symbols
        if not all(c in valid_all for c in text):
            expanded.append(label)
            continue

        # Split: duplicate the label for each char, adjusting x position
        bbox = label.get("bbox", None)
        n = len(text)
        for i, ch in enumerate(text):
            sub = dict(label)
            sub["text"] = ch
            # Estimate x position for this character
            if bbox is not None and hasattr(bbox, '__len__') and len(bbox) >= 4:
                # Distribute characters evenly across bbox width
                xs = [p[0] for p in bbox]
                x_min, x_max = min(xs), max(xs)
                char_width = (x_max - x_min) / n
                sub["center_x"] = round(x_min + char_width * (i + 0.5), 1)
            expanded.append(sub)

    return expanded


def filter_and_classify_labels(
    raw_labels: list[dict],
    info: dict,
) -> dict[str, list]:
    """Filter raw OCR results and classify into planet/zodiac/house labels.

    Uses radial distance from chart center to determine label type:
    - Planet zone: 0.64R - 0.80R
    - House zone:  0.78R - 0.96R
    - Zodiac zone: 0.95R - 1.18R

    Also filters out UI text outside any chart zone.

    .. warning::
       This function MUTATES each label dict in ``raw_labels``: it adds
       ``pixel_angle``, ``radial_ratio``, and ``status`` fields in-place.
       Pass copies if the caller needs the original dicts unchanged.

    Args:
        raw_labels: List from extract_labels_paddleocr (mutated in-place).
        info: Dict from preprocess_image.

    Returns:
        {
            "planets": [{text, confidence, center_x, center_y, pixel_angle,
                         radial_ratio, status}, ...],
            "zodiac":  [{...}, ...],
            "houses":  [{...}, ...],
            "ignored": [{text, reason}, ...]
        }
    """
    cfg = _load_config()
    cx, cy = info["center_x"], info["center_y"]
    R = info["radius"]

    zones = cfg["label_zones"]
    classified = {"planets": [], "zodiac": [], "houses": [], "ignored": []}

    # Split OCR-merged labels before classification
    labels = _split_merged_labels(raw_labels)

    for label in labels:
        lx, ly = label["center_x"], label["center_y"]
        dist = math.sqrt((lx - cx) ** 2 + (ly - cy) ** 2)
        ratio = dist / R if R > 0 else 0

        pixel_angle = math.degrees(math.atan2(ly - cy, lx - cx)) % 360
        label["pixel_angle"] = round(pixel_angle, 2)
        label["radial_ratio"] = round(ratio, 3)

        # Zodiac: outermost ring
        if zones["zodiac"]["inner_ratio"] <= ratio <= zones["zodiac"]["outer_ratio"]:
            text = label["text"]
            # Filter: zodiac labels are short Chinese chars or abbreviations
            valid_zodiac_chars = set("羊牛双蟹狮处秤蝎射摩瓶鱼")
            if any(c in valid_zodiac_chars for c in text):
                classified["zodiac"].append(label)
            else:
                classified["ignored"].append({**label, "reason": "not_zodiac_char"})

        # Planet: inner ring
        elif zones["planet"]["inner_ratio"] <= ratio <= zones["planet"]["outer_ratio"]:
            text = label["text"]
            valid_planet_chars = set("日月水金火木土天海冥升降顶底北交")
            if any(c in valid_planet_chars for c in text):
                classified["planets"].append(label)
            else:
                classified["ignored"].append({**label, "reason": "not_planet_char"})

        # House: middle ring
        elif zones["house"]["inner_ratio"] <= ratio <= zones["house"]["outer_ratio"]:
            text = label["text"]
            if text.isdigit() and 1 <= int(text) <= 12:
                classified["houses"].append(label)
            else:
                classified["ignored"].append({**label, "reason": "not_house_digit"})

        else:
            classified["ignored"].append(
                {**label, "reason": f"out_of_zone_ratio={ratio:.2f}"}
            )

    # Sort by angle within each category
    for key in ["planets", "zodiac", "houses"]:
        classified[key].sort(key=lambda l: l.get("pixel_angle", 0))

    # Apply confidence-tier routing to each classified category
    for key in ["planets", "zodiac", "houses"]:
        route_by_confidence(classified[key], info)

    return classified


def vlm_fallback_missing(img, missing: list, info) -> list[dict]:
    """Use Claude Vision to read labels at a batch of missing positions.

    Accepts a list of positions where PaddleOCR confidence was insufficient
    and returns a list of results (one per position, or fewer on failure).

    This is a STUB that logs the fallback request. Real implementation
    requires a Claude API key and the anthropic SDK. Hook this up when
    PaddleOCR confidence is insufficient.

    Args:
        img: Normalized chart image (BGR numpy array).
        missing: List of dicts, each with:
            - label_type: "planet", "zodiac", or "house"
            - pixel_angle: expected angular position in degrees
            - radial_ratio: expected radial distance / radius
        info: Dict from preprocess_image.

    Returns:
        List of dicts [{text, confidence, method: "vlm"}, ...].
        Positions that could not be read are omitted from the list.
    """
    import warnings

    if not missing:
        return []

    warnings.warn(
        f"VLM fallback requested for {len(missing)} missing label(s). "
        "VLM integration requires API key setup. Returning []."
    )
    return []

    # --- Real implementation (requires anthropic SDK) ---
    #
    # import anthropic
    #
    # cfg = _load_config()
    # crop_size = cfg["ocr"]["fallback"]["crop_size"]
    # cx, cy = info["center_x"], info["center_y"]
    # R = info["radius"]
    #
    # # Compute expected label center from pixel_angle and radial_ratio
    # angle_rad = math.radians(expected_position["pixel_angle"])
    # dist = expected_position["radial_ratio"] * R
    # lx = int(cx + dist * math.cos(angle_rad))
    # ly = int(cy + dist * math.sin(angle_rad))
    #
    # # Crop region
    # half = crop_size // 2
    # x1 = max(0, lx - half)
    # y1 = max(0, ly - half)
    # x2 = min(img.shape[1], lx + half)
    # y2 = min(img.shape[0], ly + half)
    # crop = img[y1:y2, x1:x2]
    #
    # # Encode as base64
    # _, encoded = cv2.imencode('.png', crop)
    # b64 = base64.b64encode(encoded).decode()
    #
    # # Prompt
    # if label_type == "planet":
    #     prompt = (
    #         "这个天文星盘图中的单个中文字是什么？"
    #         "候选：日、月、水、金、火、木、土、天、海、冥、升。"
    #         "只返回一个字，不要解释。"
    #     )
    # elif label_type == "zodiac":
    #     prompt = (
    #         "这个星盘外圈的一个中文星座缩写是什么？"
    #         "候选：羊、牛、双、蟹、狮、处、秤、蝎、射、摩、瓶、鱼。"
    #         "只返回一个字，不要解释。"
    #     )
    # else:
    #     prompt = "这个数字是什么？只返回数字，不要解释。"
    #
    # client = anthropic.Anthropic()
    # response = client.messages.create(
    #     model="claude-opus-4-8",
    #     max_tokens=10,
    #     messages=[{
    #         "role": "user",
    #         "content": [
    #             {"type": "image", "source": {
    #                 "type": "base64",
    #                 "media_type": "image/png",
    #                 "data": b64
    #             }},
    #             {"type": "text", "text": prompt}
    #         ]
    #     }]
    # )
    # text = response.content[0].text.strip()
    # return {"text": text, "confidence": 0.95, "method": "vlm"}
