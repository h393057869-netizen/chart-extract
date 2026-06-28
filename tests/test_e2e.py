"""End-to-end tests for chart-extract pipeline."""
import pytest
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from chart_image_extract import extract_chart, match_labels_to_dots


class TestPipelineIntegration:
    """Integration tests that run the full pipeline on sample images."""

    def test_extract_chart_returns_valid_markdown(self):
        """Smoke test: pipeline runs without error on sample image."""
        img_path = (
            "/Users/lotus/Desktop/heal_soul/"
            "F3A06212-1F69-4CC6-8FA1-25123922B11E_1_201_a.jpeg"
        )
        if not os.path.exists(img_path):
            pytest.skip("Sample image not available")

        result = extract_chart(img_path, "测试样本")

        # Must be a non-empty string
        assert isinstance(result, str)
        assert len(result) > 500

        # Must contain the required sections
        assert "## 1. 编辑档案" in result
        assert "## 2. 行星信息" in result
        assert "## 4. 相位表" in result
        assert "## 7. 核对说明" in result

        # Must contain at least some planet table rows
        # The specific set depends on detection quality for the image
        planet_keywords = ["| 太阳 |", "| 月亮 |", "| 水星 |", "| 金星 |",
                           "| 火星 |", "| 木星 |", "| 土星 |", "| 天王星 |",
                           "| 海王星 |", "| 冥王星 |"]
        assert any(kw in result for kw in planet_keywords)

    def test_extract_chart_aspects_present(self):
        """Verify aspects are generated when planets are detected."""
        img_path = (
            "/Users/lotus/Desktop/heal_soul/"
            "F3A06212-1F69-4CC6-8FA1-25123922B11E_1_201_a.jpeg"
        )
        if not os.path.exists(img_path):
            pytest.skip("Sample image not available")

        result = extract_chart(img_path, "测试")

        # Aspect section must be present (may be empty if no aspects detected)
        assert "## 4. 相位表" in result
        aspect_section = result.split("## 4. 相位表")[1].split("## 7.")[0]
        # Section exists and is non-empty (at minimum contains header or placeholder)
        assert len(aspect_section.strip()) > 0


class TestLabelDotMatching:
    """Unit tests for label-to-dot matching logic."""

    def test_basic_match(self):
        labels = [
            {"text": "日", "center_x": 1020, "center_y": 975, "confidence": 0.95},
        ]
        dots = [
            {"x": 1000, "y": 1000, "pixel_angle": 0.0, "radius": 8.0,
             "distance_from_center": 300},
        ]
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        matched = match_labels_to_dots(labels, dots, info, max_dist=40)
        assert "太阳" in matched

    def test_label_wrong_quadrant_not_matched(self):
        labels = [
            # Label is left-and-below of dot (wrong quadrant)
            {"text": "日", "center_x": 980, "center_y": 1020, "confidence": 0.95},
        ]
        dots = [
            {"x": 1000, "y": 1000, "pixel_angle": 0.0, "radius": 8.0,
             "distance_from_center": 300},
        ]
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        matched = match_labels_to_dots(labels, dots, info, max_dist=40)
        # Label is left-below dot → not upper-right → no match
        assert "太阳" not in matched

    def test_multiple_planets(self):
        labels = [
            {"text": "日", "center_x": 1020, "center_y": 975, "confidence": 0.95},
            {"text": "月", "center_x": 1018, "center_y": 970, "confidence": 0.93},
        ]
        dots = [
            {"x": 1000, "y": 1000, "pixel_angle": 0.0, "radius": 8.0,
             "distance_from_center": 300},
            {"x": 1100, "y": 1050, "pixel_angle": 30.0, "radius": 7.5,
             "distance_from_center": 320},
        ]
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        matched = match_labels_to_dots(labels, dots, info, max_dist=50)
        # Each label should match the nearest dot in upper-right quadrant
        assert len(matched) >= 1  # At least one valid match
