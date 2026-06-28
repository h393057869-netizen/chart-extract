"""Tests for chart_ocr module — label filtering and classification."""
import pytest
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from chart_ocr import filter_and_classify_labels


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
        # Planet ring: 0.30-0.48 * 800 = 240-384px from center
        # At x=1300, y=1000 → cx=1315, cy=1010 → dist≈315 → ratio≈0.394 ✓
        labels = [self.make_label("日", 1300, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["planets"]) == 1
        assert result["planets"][0]["text"] == "日"

    def test_zodiac_in_zone(self, mock_info):
        # Zodiac ring: 0.82-0.98 * 800 = 656-784px
        # At x=1700, y=1000 → cx=1715, cy=1010 → dist≈715 → ratio≈0.894 ✓
        labels = [self.make_label("蝎", 1700, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["zodiac"]) == 1
        assert result["zodiac"][0]["text"] == "蝎"

    def test_house_digit_in_zone(self, mock_info):
        # House ring: 0.50-0.78 * 800 = 400-624px
        labels = [self.make_label("5", 1500, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["houses"]) == 1

    def test_out_of_zone_ignored(self, mock_info):
        # Far outside any valid zone
        labels = [self.make_label("测", 100, 100)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["ignored"]) == 1

    def test_wrong_char_in_zone_ignored(self, mock_info):
        # In planet zone but wrong character
        labels = [self.make_label("X", 1300, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["ignored"]) == 1

    def test_multiple_labels(self, mock_info):
        labels = [
            self.make_label("日", 1300, 1000),   # planet
            self.make_label("月", 1250, 1000),   # planet
            self.make_label("蝎", 1700, 1000),   # zodiac
            self.make_label("1", 1500, 1000),    # house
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
        labels = [self.make_label("测", 1300, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["planets"]) == 0
        assert len(result["ignored"]) == 1
        assert result["ignored"][0]["reason"] == "not_planet_char"

    def test_house_not_a_digit(self, mock_info):
        # Text in house zone that is not a digit 1–12 → ignored
        labels = [self.make_label("A", 1500, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["houses"]) == 0
        assert len(result["ignored"]) == 1
        assert result["ignored"][0]["reason"] == "not_house_digit"

    def test_house_digit_out_of_range(self, mock_info):
        # Digit 13 in house zone → ignored (not 1–12)
        labels = [self.make_label("13", 1500, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["houses"]) == 0
        assert len(result["ignored"]) == 1

    def test_zodiac_wrong_char_in_zodiac_zone(self, mock_info):
        # Non-zodiac character at zodiac radial distance → ignored
        labels = [self.make_label("测", 1700, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["zodiac"]) == 0
        assert len(result["ignored"]) == 1
        assert result["ignored"][0]["reason"] == "not_zodiac_char"

    def test_pixel_angle_computed(self, mock_info):
        """Labels in any zone get pixel_angle and radial_ratio attached."""
        labels = [self.make_label("日", 1300, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        p = result["planets"][0]
        assert "pixel_angle" in p
        assert "radial_ratio" in p

    def test_planets_sorted_by_angle(self, mock_info):
        # 月 at angle 0°, 日 at angle 180° (approximately)
        # Bottom center: x=1000, y=1300 → cx=1015, cy=1310
        # angle = atan2(310, 15) ≈ 87.2°
        # Top center: x=1000, y=700 → cx=1015, cy=710
        # angle = atan2(-290, 15) ≈ 273.0°
        labels = [
            self.make_label("日", 1300, 1000),  # right-ish, small angle
            self.make_label("月", 700, 1000),   # left-ish, angle ~180
        ]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["planets"]) == 2
        # Sorted ascending by pixel_angle
        assert result["planets"][0]["pixel_angle"] < result["planets"][1]["pixel_angle"]

    def test_house_boundary_values(self, mock_info):
        """houses 1 and 12 are both valid digits."""
        labels = [
            self.make_label("1", 1500, 1000),
            self.make_label("12", 1550, 1000),
        ]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["houses"]) == 2
        house_texts = {h["text"] for h in result["houses"]}
        assert house_texts == {"1", "12"}
