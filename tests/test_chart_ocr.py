"""Tests for chart_ocr module — label filtering and classification."""
import pytest
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from chart_ocr import filter_and_classify_labels, route_by_confidence


class TestFilterAndClassify:
    @pytest.fixture
    def mock_info(self):
        return {"center_x": 1000, "center_y": 1000, "radius": 800}

    def make_label(self, text, x, y, conf=0.95):
        cx = x + 15  # center offset from bbox
        cy = y + 10
        return {"text": text, "confidence": conf, "center_x": cx, "center_y": cy}

    # --- Zone classification ---

    def test_planet_in_zone(self, mock_info):
        # Planet ring: 0.65-0.80 * 800 = 520-640px from center
        # At x=1560, y=1000 → cx=1575, cy=1010 → dist≈575 → ratio≈0.719 ✓
        labels = [self.make_label("日", 1560, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["planets"]) == 1
        assert result["planets"][0]["text"] == "日"

    def test_zodiac_in_zone(self, mock_info):
        # Zodiac ring: 0.92-0.98 * 800 = 736-784px
        # At x=1745, y=1000 → cx=1760, cy=1010 → dist≈760 → ratio≈0.950 ✓
        labels = [self.make_label("蝎", 1745, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["zodiac"]) == 1
        assert result["zodiac"][0]["text"] == "蝎"

    def test_house_digit_in_zone(self, mock_info):
        # House ring: 0.80-0.92 * 800 = 640-736px
        # At x=1670, y=1000 → cx=1685, cy=1010 → dist≈685 → ratio≈0.856 ✓
        labels = [self.make_label("5", 1670, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["houses"]) == 1

    def test_out_of_zone_ignored(self, mock_info):
        # Far outside any valid zone
        labels = [self.make_label("测", 100, 100)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["ignored"]) == 1

    def test_wrong_char_in_zone_ignored(self, mock_info):
        # In planet zone but wrong character
        labels = [self.make_label("X", 1560, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["ignored"]) == 1

    def test_multiple_labels(self, mock_info):
        labels = [
            self.make_label("日", 1560, 1000),   # planet  ratio ~0.719
            self.make_label("月", 1530, 1000),   # planet  ratio ~0.681
            self.make_label("蝎", 1745, 1000),   # zodiac  ratio ~0.950
            self.make_label("1", 1670, 1000),    # house   ratio ~0.856
            self.make_label("测", 100, 100),     # ignored
        ]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["planets"]) == 2
        assert len(result["zodiac"]) == 1
        assert len(result["houses"]) == 1
        assert len(result["ignored"]) == 1

    # --- Edge cases ---

    def test_empty_input(self, mock_info):
        result = filter_and_classify_labels([], mock_info)
        assert result["planets"] == []
        assert result["zodiac"] == []
        assert result["houses"] == []
        assert result["ignored"] == []

    def test_all_ignored(self, mock_info):
        labels = [
            self.make_label("测", 100, 100),
            self.make_label("试", 200, 200),
        ]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["ignored"]) == 2
        assert len(result["planets"]) == 0
        assert len(result["zodiac"]) == 0
        assert len(result["houses"]) == 0

    def test_planet_wrong_char_in_planet_zone(self, mock_info):
        # Non-planet character at planet radial distance → ignored
        labels = [self.make_label("测", 1560, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["planets"]) == 0
        assert len(result["ignored"]) == 1
        assert result["ignored"][0]["reason"] == "not_planet_char"

    def test_house_not_a_digit(self, mock_info):
        # Text in house zone that is not a digit 1–12 → ignored
        labels = [self.make_label("A", 1670, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["houses"]) == 0
        assert len(result["ignored"]) == 1
        assert result["ignored"][0]["reason"] == "not_house_digit"

    def test_house_digit_out_of_range(self, mock_info):
        # Digit 13 in house zone → ignored (not 1–12)
        labels = [self.make_label("13", 1670, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["houses"]) == 0
        assert len(result["ignored"]) == 1

    def test_zodiac_wrong_char_in_zodiac_zone(self, mock_info):
        # Non-zodiac character at zodiac radial distance → ignored
        labels = [self.make_label("测", 1745, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["zodiac"]) == 0
        assert len(result["ignored"]) == 1
        assert result["ignored"][0]["reason"] == "not_zodiac_char"

    def test_pixel_angle_computed(self, mock_info):
        """Labels in any zone get pixel_angle and radial_ratio attached."""
        labels = [self.make_label("日", 1560, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        p = result["planets"][0]
        assert "pixel_angle" in p
        assert "radial_ratio" in p

    def test_planets_sorted_by_angle(self, mock_info):
        # 日 at right (small positive angle), 月 at left (angle ~180°)
        # Right: x=1560, y=1000 → cx=1575, cy=1010 → angle ≈ 0.7°
        # Left:  x=440,  y=1000 → cx=455,  cy=1010 → angle ≈ 179.0°
        labels = [
            self.make_label("日", 1560, 1000),  # right-ish, small angle
            self.make_label("月", 440, 1000),   # left-ish, angle ~180
        ]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["planets"]) == 2
        # Sorted ascending by pixel_angle
        assert result["planets"][0]["pixel_angle"] < result["planets"][1]["pixel_angle"]

    def test_house_boundary_values(self, mock_info):
        """houses 1 and 12 are both valid digits."""
        labels = [
            self.make_label("1", 1670, 1000),
            self.make_label("12", 1680, 1000),
        ]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["houses"]) == 2
        house_texts = {h["text"] for h in result["houses"]}
        assert house_texts == {"1", "12"}

    # --- Confidence-routing integration ---

    def test_classified_labels_get_status(self, mock_info):
        """filter_and_classify_labels applies route_by_confidence,
        adding a 'status' key to every classified (non-ignored) label."""
        labels = [self.make_label("日", 1560, 1000, conf=0.95)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["planets"]) == 1
        assert result["planets"][0]["status"] == "adopted"


class TestRouteByConfidence:
    """Unit tests for the confidence-tier routing function."""

    @pytest.fixture
    def mock_info(self):
        return {"center_x": 1000, "center_y": 1000, "radius": 800}

    def test_high_confidence_adopted(self, mock_info):
        labels = [{"text": "日", "confidence": 0.95}]
        result = route_by_confidence(labels, mock_info)
        assert result[0]["status"] == "adopted"

    def test_mid_confidence_verify(self, mock_info):
        labels = [{"text": "月", "confidence": 0.75}]
        result = route_by_confidence(labels, mock_info)
        assert result[0]["status"] == "verify"

    def test_mid_confidence_boundary_low(self, mock_info):
        """0.6 exactly is 'verify' (≥0.6)."""
        labels = [{"text": "火", "confidence": 0.6}]
        result = route_by_confidence(labels, mock_info)
        assert result[0]["status"] == "verify"

    def test_mid_confidence_boundary_high(self, mock_info):
        """0.9 exactly is 'adopted' (≥0.9)."""
        labels = [{"text": "水", "confidence": 0.9}]
        result = route_by_confidence(labels, mock_info)
        assert result[0]["status"] == "adopted"

    def test_low_confidence_fallback(self, mock_info):
        labels = [{"text": "金", "confidence": 0.45}]
        result = route_by_confidence(labels, mock_info)
        assert result[0]["status"] == "vlm_fallback"

    def test_zero_confidence_fallback(self, mock_info):
        labels = [{"text": "土", "confidence": 0.0}]
        result = route_by_confidence(labels, mock_info)
        assert result[0]["status"] == "vlm_fallback"

    def test_missing_confidence_defaults_fallback(self, mock_info):
        """Label without 'confidence' key defaults to 0 → fallback."""
        labels = [{"text": "木"}]
        result = route_by_confidence(labels, mock_info)
        assert result[0]["status"] == "vlm_fallback"

    def test_multiple_tiers(self, mock_info):
        labels = [
            {"text": "日", "confidence": 0.95},
            {"text": "月", "confidence": 0.72},
            {"text": "水", "confidence": 0.30},
        ]
        result = route_by_confidence(labels, mock_info)
        assert result[0]["status"] == "adopted"
        assert result[1]["status"] == "verify"
        assert result[2]["status"] == "vlm_fallback"

    def test_returns_same_list_reference(self, mock_info):
        labels = [{"text": "日", "confidence": 0.95}]
        result = route_by_confidence(labels, mock_info)
        assert result is labels
