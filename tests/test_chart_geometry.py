"""Tests for chart_geometry module — pure logic functions only.

CV-heavy functions (preprocess_image, detect_planet_dots) are tested
manually against the sample image; see task-3-brief.md Step 5.
"""

import pytest
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from chart_geometry import (
    pixel_angle_to_ecliptic,
    assign_house,
    calibrate_zodiac_ring,
    detect_house_boundaries,
)


class TestPixelAngleToEcliptic:
    """pixel_angle_to_ecliptic: convert pixel angle to ecliptic longitude."""

    def test_zero_offset_zero_angle(self):
        """Pixel 0° (3-o'clock) with offset 0 → ecliptic 0° (Aries start)."""
        result = pixel_angle_to_ecliptic(0.0, 0.0)
        assert result == pytest.approx(0.0)

    def test_zero_offset_90_degrees(self):
        """Pixel 90° (6-o'clock) with offset 0 → ecliptic 270°."""
        result = pixel_angle_to_ecliptic(90.0, 0.0)
        assert result == pytest.approx(270.0)

    def test_zero_offset_180_degrees(self):
        """Pixel 180° (9-o'clock) with offset 0 → ecliptic 180°."""
        result = pixel_angle_to_ecliptic(180.0, 0.0)
        assert result == pytest.approx(180.0)

    def test_zero_offset_270_degrees(self):
        """Pixel 270° (12-o'clock) with offset 0 → ecliptic 90°."""
        result = pixel_angle_to_ecliptic(270.0, 0.0)
        assert result == pytest.approx(90.0)

    def test_with_offset(self):
        """Pixel 45° + offset 30° → ecliptic = (360-45+30) % 360 = 345°."""
        result = pixel_angle_to_ecliptic(45.0, 30.0)
        assert result == pytest.approx(345.0)

    def test_wraps_at_360(self):
        """Pixel 10° + offset 350° → (360-10+350) % 360 = 700 % 360 = 340°."""
        result = pixel_angle_to_ecliptic(10.0, 350.0)
        assert result == pytest.approx(340.0)

    def test_large_offset_wraps(self):
        """Pixel 200° + offset 300° → (360-200+300) % 360 = 460 % 360 = 100°."""
        result = pixel_angle_to_ecliptic(200.0, 300.0)
        assert result == pytest.approx(100.0)

    def test_offset_at_360_is_zero(self):
        """Offset of exactly 360° is treated as 0°."""
        result = pixel_angle_to_ecliptic(90.0, 360.0)
        assert result == pytest.approx(270.0)


class TestAssignHouse:
    """assign_house: map ecliptic longitude to house number 1-12."""

    def test_equal_houses_simple(self):
        boundaries = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
        assert assign_house(15.0, boundaries) == 1   # in 0-30
        assert assign_house(45.0, boundaries) == 2   # in 30-60
        assert assign_house(355.0, boundaries) == 12  # in 330-0
        assert assign_house(0.0, boundaries) == 1     # on cusp → house 1

    def test_equal_houses_mid_sign(self):
        boundaries = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
        assert assign_house(75.0, boundaries) == 3
        assert assign_house(135.0, boundaries) == 5
        assert assign_house(255.0, boundaries) == 9

    def test_wrap_around(self):
        """House 11 wraps 330→0, house 12 is 0→30."""
        boundaries = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 0]
        assert assign_house(350.0, boundaries) == 11  # 350 >= 330, < 0 → h11
        assert assign_house(15.0, boundaries) == 12    # 15 in [0, 30) → h12
        assert assign_house(30.0, boundaries) == 1     # on cusp of house 1

    def test_wrap_around_h12_wraps(self):
        """House 12 wraps: ASC at 30°, so h12 is 0→30."""
        boundaries = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 0]
        assert assign_house(0.0, boundaries) == 12     # exactly on h12 cusp
        assert assign_house(29.0, boundaries) == 12    # 29 in [0, 30)

    def test_boundary_edges(self):
        """On exact boundary → assigned to the house starting there."""
        boundaries = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
        assert assign_house(30.0, boundaries) == 2
        assert assign_house(90.0, boundaries) == 4
        assert assign_house(330.0, boundaries) == 12

    def test_asc_not_at_zero(self):
        """ASC at 45° → houses start from there."""
        boundaries = [45, 75, 105, 135, 165, 195, 225, 255, 285, 315, 345, 15]
        assert assign_house(46.0, boundaries) == 1   # [45, 75) → h1
        assert assign_house(10.0, boundaries) == 11   # [345, 15) wrap → h11
        assert assign_house(15.0, boundaries) == 12   # [15, 45) → h12
        assert assign_house(45.0, boundaries) == 1    # on cusp


class TestCalibrateZodiacRing:
    """calibrate_zodiac_ring: compute zodiac offset from OCR labels."""

    def test_circular_mean_helper(self):
        """Test _circular_mean via calibrate_zodiac_ring."""
        from chart_geometry import _circular_mean

        # Mean of two angles
        assert _circular_mean([10.0, 20.0]) == pytest.approx(15.0)
        # Mean across 0°/360° boundary
        result = _circular_mean([350.0, 10.0])
        assert result == pytest.approx(0.0) or result == pytest.approx(360.0)
        # Single angle returns itself
        assert _circular_mean([42.0]) == pytest.approx(42.0)
        # Equal distribution around circle
        mean = _circular_mean([0.0, 120.0, 240.0])
        # Circular mean of evenly-spaced points is undefined (0 vector);
        # atan2(0,0) → 0.0 in Python
        assert 0.0 <= mean <= 360.0

    def test_detects_aries_offset(self):
        """Label for Aries (羊) at pixel 90° → offset should be ~90°."""
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        # Place "羊" at pixel 90° (directly below center)
        labels = [
            {"text": "羊", "center_x": 1000, "center_y": 1800},
        ]
        # With only 1 label, this isn't enough for calibration
        # (needs >= 3), but we can test with 3+
        pass

    def test_perfect_eight_labels(self):
        """Eight labels at exact positions produce a clean offset."""
        import math
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        r = 800
        # Place labels at exactly known pixel angles on a circle of radius r
        def pos(deg):
            rad = math.radians(deg)
            return (1000 + r * math.cos(rad), 1000 + r * math.sin(rad))

        # Offset formula: offset = (pixel_angle + expected_angle) % 360
        # Each pair (px, expected): offset = (px + expected) % 360
        # Aries (羊) expected ecliptic  0° → at pixel 270° → offset 270
        # Taurus (牛) expected ecliptic 30° → at pixel 240° → offset 270
        # Gemini (双) expected ecliptic 60° → at pixel 210° → offset 270
        # Cancer (蟹) expected ecliptic 90° → at pixel 180° → offset 270
        # Leo   (狮) expected ecliptic 120° → at pixel 150° → offset 270
        # Virgo (处) expected ecliptic 150° → at pixel 120° → offset 270
        # Libra (秤) expected ecliptic 180° → at pixel  90° → offset 270
        # Scorpio (蝎) expected ecliptic 210° → at pixel  60° → offset 270
        aries_x, aries_y = pos(270)
        taurus_x, taurus_y = pos(240)
        gemini_x, gemini_y = pos(210)
        cancer_x, cancer_y = pos(180)
        leo_x, leo_y = pos(150)
        virgo_x, virgo_y = pos(120)
        libra_x, libra_y = pos(90)
        scorpio_x, scorpio_y = pos(60)

        labels = [
            {"text": "羊", "center_x": aries_x, "center_y": aries_y},
            {"text": "牛", "center_x": taurus_x, "center_y": taurus_y},
            {"text": "双", "center_x": gemini_x, "center_y": gemini_y},
            {"text": "蟹", "center_x": cancer_x, "center_y": cancer_y},
            {"text": "狮", "center_x": leo_x, "center_y": leo_y},
            {"text": "处", "center_x": virgo_x, "center_y": virgo_y},
            {"text": "秤", "center_x": libra_x, "center_y": libra_y},
            {"text": "蝎", "center_x": scorpio_x, "center_y": scorpio_y},
        ]

        offset = calibrate_zodiac_ring(labels, info)
        # All 8 labels give offset = (px + expected) % 360 = 270
        # Circular mean of 8 identical 270° values = 270°
        assert offset == pytest.approx(270.0, abs=1.0)

    def test_integration_roundtrip(self):
        """Verify that calibrated offset correctly maps pixel → ecliptic."""
        import math
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        r = 800

        def pos(deg):
            rad = math.radians(deg)
            return (1000 + r * math.cos(rad), 1000 + r * math.sin(rad))

        # Place 8 labels at known pixel → ecliptic mappings
        labels = []
        expected_mappings = [
            ("羊", 270, 0),
            ("牛", 240, 30),
            ("双", 210, 60),
            ("蟹", 180, 90),
            ("狮", 150, 120),
            ("处", 120, 150),
            ("秤", 90, 180),
            ("蝎", 60, 210),
        ]
        for text, px_deg, _ in expected_mappings:
            x, y = pos(px_deg)
            labels.append({"text": text, "center_x": x, "center_y": y})

        offset = calibrate_zodiac_ring(labels, info)
        assert offset == pytest.approx(270.0, abs=1.0)

        # Verify round-trip: each label's pixel angle maps to the
        # expected ecliptic longitude via the calibrated offset
        for _, px_deg, expected_ecl in expected_mappings:
            ecl = pixel_angle_to_ecliptic(px_deg, offset)
            assert ecl == pytest.approx(expected_ecl, abs=1.0), (
                f"pixel {px_deg}° + offset {offset}° → ecl {ecl}°, "
                f"expected {expected_ecl}°"
            )

    def test_insufficient_labels_raises(self):
        """Fewer than 8 labels should raise ValueError."""
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        # 7 valid labels — one short of the 8-label minimum
        labels = [
            {"text": "羊", "center_x": 1000, "center_y": 1800},
            {"text": "牛", "center_x": 500, "center_y": 134},
            {"text": "双", "center_x": 293, "center_y": 500},
            {"text": "蟹", "center_x": 500, "center_y": 1868},
            {"text": "狮", "center_x": 1708, "center_y": 500},
            {"text": "处", "center_x": 800, "center_y": 1868},
            {"text": "秤", "center_x": 1200, "center_y": 1868},
        ]
        with pytest.raises(ValueError, match="at least 8"):
            calibrate_zodiac_ring(labels, info)

    def test_unknown_text_skipped(self):
        """Labels with unrecognized zodiac text are silently skipped."""
        import math
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        r = 800

        def pos(deg):
            rad = math.radians(deg)
            return (1000 + r * math.cos(rad), 1000 + r * math.sin(rad))

        # 8 valid labels at known positions + 1 garbage label
        px_expected = [
            ("羊", 270, 0), ("牛", 240, 30), ("双", 210, 60), ("蟹", 180, 90),
            ("狮", 150, 120), ("处", 120, 150), ("秤", 90, 180), ("蝎", 60, 210),
        ]
        labels = []
        for text, px_deg, _ in px_expected:
            x, y = pos(px_deg)
            labels.append({"text": text, "center_x": x, "center_y": y})
        labels.append({"text": "garbage", "center_x": 700, "center_y": 1000})

        offset = calibrate_zodiac_ring(labels, info)
        # 8 valid labels all give offset=270; garbage skipped
        assert offset == pytest.approx(270.0, abs=1.0)

    def test_labels_with_x_y_keys(self):
        """Labels can use 'x'/'y' keys instead of 'center_x'/'center_y'."""
        import math
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        r = 800

        def pos(deg):
            rad = math.radians(deg)
            return (1000 + r * math.cos(rad), 1000 + r * math.sin(rad))

        px_expected = [
            ("羊", 270, 0), ("牛", 240, 30), ("双", 210, 60), ("蟹", 180, 90),
            ("狮", 150, 120), ("处", 120, 150), ("秤", 90, 180), ("蝎", 60, 210),
        ]
        labels = []
        for text, px_deg, _ in px_expected:
            x, y = pos(px_deg)
            labels.append({"text": text, "x": x, "y": y})

        offset = calibrate_zodiac_ring(labels, info)
        # All 8 labels give offset = (px + expected) % 360 = 270
        assert offset == pytest.approx(270.0, abs=1.0)


class TestDetectHouseBoundaries:
    """detect_house_boundaries: determine house cusp positions."""

    def test_exactly_12_equal_labels(self):
        """All 12 house labels placed at 30° intervals (now returns ecliptic)."""
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        # Place labels at 30° pixel angle intervals starting from 15°
        labels = []
        for h in range(1, 13):
            angle_rad = math.radians(h * 30 - 15)  # stagger
            lx = 1000 + 600 * math.cos(angle_rad)
            ly = 1000 + 600 * math.sin(angle_rad)
            labels.append({"text": str(h), "center_x": lx, "center_y": ly})

        boundaries = detect_house_boundaries(labels, info, zodiac_offset=0.0)
        assert len(boundaries) == 12
        assert all(0 <= b < 360 for b in boundaries)

    def test_fallback_with_few_labels(self):
        """Less than 8 labels → fallback to equal houses from 0° (ecliptic)."""
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        labels = [
            {"text": "1", "center_x": 1600, "center_y": 1000},
            {"text": "7", "center_x": 400, "center_y": 1000},
        ]
        boundaries = detect_house_boundaries(labels, info, zodiac_offset=0.0)
        # Fallback pixel angles [0, 30, 60, ...] converted to ecliptic:
        # pixel_angle_to_ecliptic(i*30, 0) = (360 - i*30) % 360
        expected = [(360 - i * 30) % 360 for i in range(12)]
        # = [0, 330, 300, 270, 240, 210, 180, 150, 120, 90, 60, 30]
        assert boundaries == expected

    def test_house_1_label_sets_asc(self):
        """When house 1 is known, boundaries start from its ecliptic longitude."""
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        # Place house 1 at pixel 45°
        lx = 1000 + 600 * math.cos(math.radians(45))
        ly = 1000 + 600 * math.sin(math.radians(45))
        labels = [
            {"text": "1", "center_x": lx, "center_y": ly},
            {"text": "2", "center_x": lx - 200, "center_y": ly + 200},
            {"text": "3", "center_x": lx - 400, "center_y": ly + 100},
            {"text": "4", "center_x": lx - 500, "center_y": ly - 100},
            {"text": "5", "center_x": lx - 200, "center_y": ly - 300},
            {"text": "6", "center_x": lx + 100, "center_y": ly - 400},
            {"text": "7", "center_x": lx + 300, "center_y": ly - 300},
            {"text": "8", "center_x": lx + 500, "center_y": ly - 100},
        ]
        boundaries = detect_house_boundaries(labels, info, zodiac_offset=0.0)
        assert len(boundaries) == 12
        # House 1 at pixel 45° → ecliptic = (360 - 45 + 0) % 360 = 315°
        assert boundaries[0] == pytest.approx(315.0, abs=5.0)

    def test_invalid_house_numbers_ignored(self):
        """Labels with non-numeric text or out-of-range numbers are skipped."""
        info = {"center_x": 1000, "center_y": 1000, "radius": 800}
        labels = [
            {"text": "abc", "center_x": 1000, "center_y": 400},
            {"text": "13", "center_x": 1000, "center_y": 500},
            {"text": "0", "center_x": 1000, "center_y": 600},
            {"text": "1", "center_x": 1600, "center_y": 1000},
            {"text": "7", "center_x": 400, "center_y": 1000},
        ]
        # Only 2 valid house labels → fallback (now ecliptic)
        boundaries = detect_house_boundaries(labels, info, zodiac_offset=0.0)
        expected = [(360 - i * 30) % 360 for i in range(12)]
        assert boundaries == expected
