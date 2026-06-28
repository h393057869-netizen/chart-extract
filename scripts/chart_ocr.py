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


def filter_and_classify_labels(
    raw_labels: list[dict],
    info: dict,
) -> dict[str, list]:
    """Filter raw OCR results and classify into planet/zodiac/house labels.

    Uses radial distance from chart center to determine label type:
    - Planet zone: 0.30R - 0.48R
    - House zone:  0.50R - 0.78R
    - Zodiac zone: 0.82R - 0.98R

    Also filters out UI text outside any chart zone.

    Args:
        raw_labels: List from extract_labels_paddleocr.
        info: Dict from preprocess_image.

    Returns:
        {
            "planets": [{text, confidence, center_x, center_y, pixel_angle}, ...],
            "zodiac":  [{text, confidence, center_x, center_y, pixel_angle}, ...],
            "houses":  [{text, confidence, center_x, center_y, pixel_angle}, ...],
            "ignored": [{text, reason}, ...]
        }
    """
    cfg = _load_config()
    cx, cy = info["center_x"], info["center_y"]
    R = info["radius"]

    zones = cfg["label_zones"]
    classified = {"planets": [], "zodiac": [], "houses": [], "ignored": []}

    for label in raw_labels:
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

    return classified


def vlm_fallback_label(
    img: np.ndarray,
    info: dict,
    label_type: str,
    expected_position: dict,
) -> dict | None:
    """Use Claude Vision to read a single label at an expected position.

    This is a STUB that logs the fallback request. Real implementation
    requires a Claude API key and the anthropic SDK. Hook this up when
    PaddleOCR confidence is insufficient.

    Args:
        img: Normalized chart image.
        info: Dict from preprocess_image.
        label_type: "planet", "zodiac", or "house".
        expected_position: {pixel_angle, radial_ratio} where the label
                          should be.

    Returns:
        Dict with {text, confidence, method: "vlm"} or None if failed.
    """
    import warnings

    warnings.warn(
        f"VLM fallback requested for {label_type} at "
        f"angle={expected_position.get('pixel_angle', '?')}deg. "
        "VLM integration requires API key setup. Returning None."
    )
    return None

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
