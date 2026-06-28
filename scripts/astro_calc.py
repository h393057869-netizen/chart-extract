"""Phase calculation engine for chart-extract.

Pure logic module: no image dependencies.
Uses the same aspect definitions and zodiac mapping as zx-calc-benming.
"""

import yaml
import os


# Load config lazily
_config = None


def _load_config():
    global _config
    if _config is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "chart_extract_config.yaml"
        )
        with open(config_path) as f:
            _config = yaml.safe_load(f)
    return _config


SIGN_NAMES_CN = [
    "白羊", "金牛", "双子", "巨蟹", "狮子", "处女",
    "天秤", "天蝎", "射手", "摩羯", "水瓶", "双鱼",
]

# Map short form to full Chinese name
SHORT_TO_FULL = {
    "羊": "白羊", "牛": "金牛", "双": "双子",
    "蟹": "巨蟹", "狮": "狮子", "处": "处女",
    "秤": "天秤", "蝎": "天蝎", "射": "射手",
    "摩": "摩羯", "瓶": "水瓶", "鱼": "双鱼",
}

# 10 planets + Asc + North Node — matches zx-calc-benming ASPECT_FILTER_NAMES
PLANET_NAMES_CN = [
    "太阳", "月亮", "水星", "金星", "火星",
    "木星", "土星", "天王星", "海王星", "冥王星",
]

# Aspect definitions: (cn_name, en_name, target_angle, max_orb)
# Copied from zx-calc-benming natal_chart_engine.py ACTIVE_ASPECTS
ASPECT_DEFS = [
    ("合", "conjunction", 0, 8),
    ("冲", "opposition", 180, 8),
    ("拱", "trine", 120, 8),
    ("刑", "square", 90, 8),
    ("六合", "sextile", 60, 5),
    ("梅花", "quincunx", 150, 3),
    ("半合", "semi-sextile", 30, 2),
    ("半刑", "semi-square", 45, 2),
    ("八分之三刑", "sesquiquadrate", 135, 2),
    ("五分", "quintile", 72, 2),
    ("双五分", "biquintile", 144, 2),
]


def longitude_to_sign_degree(longitude: float) -> tuple[str, float]:
    """Convert ecliptic longitude (0-360°) to (sign_cn, degree_in_sign).

    >>> longitude_to_sign_degree(0.0)
    ('白羊', 0.0)
    >>> longitude_to_sign_degree(223.5)
    ('天蝎', 13.5)
    """
    lng = longitude % 360
    sign_idx = int(lng // 30)
    degree = lng % 30
    return (SIGN_NAMES_CN[sign_idx], round(degree, 2))


def _aspect_angle_diff(lng1: float, lng2: float) -> float:
    """Compute the smaller angular distance between two ecliptic longitudes."""
    diff = abs(lng1 - lng2) % 360
    if diff > 180:
        diff = 360 - diff
    return round(diff, 2)


def calculate_aspects(planet_longitudes: dict[str, float]) -> list[dict]:
    """Calculate all aspects for a set of planets.

    Args:
        planet_longitudes: {planet_name_cn: ecliptic_longitude_deg}

    Returns:
        List of dicts [{pair, aspect, orb}], sorted by orb ascending.
        Includes all 11 aspect types defined in ASPECT_DEFS.

    >>> lngs = {"太阳": 0.0, "月亮": 90.5}
    >>> aspects = calculate_aspects(lngs)
    >>> aspects[0]["pair"]
    '太阳 - 月亮'
    >>> aspects[0]["aspect"]
    '刑'
    """
    planet_names = sorted(planet_longitudes.keys())
    results = []

    for i in range(len(planet_names)):
        for j in range(i + 1, len(planet_names)):
            p1, p2 = planet_names[i], planet_names[j]
            diff = _aspect_angle_diff(
                planet_longitudes[p1], planet_longitudes[p2]
            )

            for cn_name, en_name, target_angle, max_orb in ASPECT_DEFS:
                delta = abs(diff - target_angle)
                if delta <= max_orb:
                    results.append({
                        "pair": f"{p1} - {p2}",
                        "aspect": cn_name,
                        "orb": round(delta, 2),
                    })

    results.sort(key=lambda r: (r["orb"], r["pair"]))
    return results
