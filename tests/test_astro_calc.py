"""Tests for astro_calc module."""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from astro_calc import (
    SIGN_NAMES_CN,
    longitude_to_sign_degree,
    calculate_aspects,
)


class TestLongitudeToSign:
    def test_aries_0_degrees(self):
        sign, deg = longitude_to_sign_degree(0.0)
        assert sign == "白羊"
        assert deg == pytest.approx(0.0)

    def test_aries_29_degrees(self):
        sign, deg = longitude_to_sign_degree(29.5)
        assert sign == "白羊"
        assert deg == pytest.approx(29.5)

    def test_taurus_boundary(self):
        sign, deg = longitude_to_sign_degree(30.0)
        assert sign == "金牛"
        assert deg == pytest.approx(0.0)

    def test_scorpio_mid(self):
        sign, deg = longitude_to_sign_degree(223.5)
        assert sign == "天蝎"
        assert deg == pytest.approx(13.5)

    def test_pisces_end(self):
        sign, deg = longitude_to_sign_degree(359.9)
        assert sign == "双鱼"
        assert deg == pytest.approx(29.9)

    def test_360_wraps_to_aries(self):
        sign, deg = longitude_to_sign_degree(360.0)
        assert sign == "白羊"
        assert deg == pytest.approx(0.0)

    def test_negative_longitude(self):
        sign, deg = longitude_to_sign_degree(-10.0)
        assert sign == "双鱼"
        assert deg == pytest.approx(20.0)


class TestCalculateAspects:
    def test_conjunction(self):
        lngs = {"太阳": 100.0, "月亮": 101.5}
        aspects = calculate_aspects(lngs)
        assert len(aspects) == 1
        assert aspects[0]["pair"] == "太阳 - 月亮" or aspects[0]["pair"] == "月亮 - 太阳"
        assert aspects[0]["aspect"] == "合"
        assert aspects[0]["orb"] == pytest.approx(1.5)

    def test_opposition(self):
        lngs = {"太阳": 0.0, "月亮": 180.0}
        aspects = calculate_aspects(lngs)
        assert aspects[0]["aspect"] == "冲"
        assert aspects[0]["orb"] == pytest.approx(0.0)

    def test_trine_near(self):
        lngs = {"火星": 10.0, "木星": 128.0}
        aspects = calculate_aspects(lngs)
        assert aspects[0]["aspect"] == "拱"
        assert aspects[0]["orb"] == pytest.approx(2.0)

    def test_square_exact(self):
        lngs = {"金星": 50.0, "土星": 140.0}
        aspects = calculate_aspects(lngs)
        assert aspects[0]["aspect"] == "刑"
        assert aspects[0]["orb"] == pytest.approx(0.0)

    def test_sextile(self):
        lngs = {"水星": 0.0, "天王星": 62.0}
        aspects = calculate_aspects(lngs)
        assert aspects[0]["aspect"] == "六合"
        assert aspects[0]["orb"] == pytest.approx(2.0)

    def test_no_aspect_beyond_orb(self):
        lngs = {"太阳": 0.0, "月亮": 50.0}
        aspects = calculate_aspects(lngs)
        # 50° diff doesn't match any aspect within orb
        # nearest: sextile=60° orb=5, so |50-60|=10 > 5 → no match
        # semi-square=45° orb=2, so |50-45|=5 > 2 → no match
        assert len(aspects) == 0

    def test_multiple_aspects_sorted_by_orb(self):
        lngs = {"太阳": 0, "月亮": 90, "火星": 120, "金星": 30}
        aspects = calculate_aspects(lngs)
        # Should be sorted by orb ascending
        assert len(aspects) > 0
        orbs = [a["orb"] for a in aspects]
        assert orbs == sorted(orbs)

    def test_multi_planet_bundle(self, sample_planet_longitudes):
        aspects = calculate_aspects(sample_planet_longitudes)
        # Sun(223.5) conj Moon(218.2) orb=5.3
        # Sun(223.5) conj Pluto(218.8) orb=4.7
        # Moon(218.2) conj Pluto(218.8) orb=0.6
        # Note: Jupiter(95.2)-Saturn(320.1) sesquiquadrate orb=0.1
        #   sorts before Moon-Pluto conjunction orb=0.6
        assert len(aspects) > 0
        # Verify Moon-Pluto conjunction exists with correct orb
        mp_asp = [a for a in aspects
                  if "月亮" in a["pair"] and "冥王星" in a["pair"]]
        assert len(mp_asp) == 1
        assert mp_asp[0]["aspect"] == "合"
        assert mp_asp[0]["orb"] == pytest.approx(0.6)
        # Verify sorted by orb ascending
        orbs = [a["orb"] for a in aspects]
        assert orbs == sorted(orbs)

    def test_pairs_sorted(self):
        lngs = {"太阳": 0, "月亮": 0, "水星": 0}
        aspects = calculate_aspects(lngs)
        # All three pairs: 太阳-月亮, 太阳-水星, 月亮-水星
        pairs = [a["pair"] for a in aspects]
        assert len(pairs) == 3
        # Within same orb, sorted by pair name
        assert pairs == sorted(pairs)
