"""Shared test fixtures for chart-extract."""

import os
import pytest
import yaml


@pytest.fixture(scope="session")
def project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def config():
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "chart_extract_config.yaml"
    )
    with open(config_path) as f:
        return yaml.safe_load(f)


@pytest.fixture
def sample_planet_longitudes():
    """Minimal valid input for aspect calculation."""
    return {
        "太阳": 223.5,   # Scorpio 13°30'
        "月亮": 218.2,   # Scorpio 8°12'
        "水星": 237.0,   # Scorpio 27°00'
        "金星": 174.3,   # Virgo 24°18'
        "火星": 245.8,   # Sagittarius 5°48'
        "木星": 95.2,    # Cancer 5°12'
        "土星": 320.1,   # Aquarius 20°06'
        "天王星": 190.5, # Libra 10°30'
        "海王星": 252.3, # Sagittarius 12°18'
        "冥王星": 218.8, # Scorpio 8°48'
    }


@pytest.fixture
def sample_planet_rows():
    """Expected planet table rows format — keys match assemble_markdown input schema."""
    return [
        {"name": "太阳", "sign_cn": "天蝎", "degree": 13.5, "house": 5, "retrograde": ""},
        {"name": "月亮", "sign_cn": "天蝎", "degree": 8.2, "house": 5, "retrograde": ""},
        {"name": "水星", "sign_cn": "天蝎", "degree": 27.0, "house": 6, "retrograde": ""},
        {"name": "金星", "sign_cn": "处女", "degree": 24.3, "house": 4, "retrograde": ""},
        {"name": "火星", "sign_cn": "射手", "degree": 5.8, "house": 6, "retrograde": ""},
        {"name": "木星", "sign_cn": "巨蟹", "degree": 5.2, "house": 1, "retrograde": ""},
        {"name": "土星", "sign_cn": "水瓶", "degree": 20.1, "house": 8, "retrograde": ""},
        {"name": "天王星", "sign_cn": "天秤", "degree": 10.5, "house": 3, "retrograde": ""},
        {"name": "海王星", "sign_cn": "射手", "degree": 12.3, "house": 6, "retrograde": ""},
        {"name": "冥王星", "sign_cn": "天蝎", "degree": 8.8, "house": 5, "retrograde": ""},
    ]
