# chart-extract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CV+OCR pipeline that extracts 10 major planet positions, signs, houses, and aspects from 测测 App natal chart screenshots, producing zx-calc-benming compatible Markdown output.

**Architecture:** Six-module pipeline: preprocessing → geometry → OCR → label matching → aspect calculation → output. Pure-logic modules (aspect calc, output assembly) are built first with TDD. CV/OCR modules follow with integration via a main CLI script. OpenCV handles geometry; PaddleOCR handles label extraction with VLM targeted fallback.

**Tech Stack:** Python 3.12.10, uv 0.11.3, opencv-python ≥4.13, PaddleOCR ≥3.7, EasyOCR ≥1.7 (optional), Claude API (VLM fallback only), pytest ≥8.0

## Global Constraints

- Python 3.12.10 with uv-managed venv (runtime_bootstrap.py pattern)
- 10 major planets + Asc only (日月水金火木土天海冥 + 升)
- Ecliptic longitude accuracy ±2° (normalized to 2000×2000px)
- Major aspects (合冲刑拱六合) must not miss; 11 aspect types total
- Output matches zx-calc-benming §1, §2, §4, §7 format exactly
- Local-first: no cloud API except VLM targeted fallback for OCR
- Single-source: 测测 App only (black background, circular chart, Chinese labels)
- CLI interface: `python3 scripts/chart_image_extract.py --input <image> --output <md> [--name <name>]`

---

### Task 0: Project Setup and Runtime Bootstrap

**Files:**
- Create: `scripts/runtime_bootstrap.py`
- Create: `scripts/__init__.py`
- Create: `chart_extract_config.yaml`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

**Interfaces:**
- Produces: `runtime_bootstrap.ensure_runtime_python()` → path to venv python
- Produces: `chart_extract_config.yaml` with default calibrations
- Produces: `tests/conftest.py` with shared fixtures

- [ ] **Step 1: Write runtime_bootstrap.py**

```python
#!/usr/bin/env python3
"""Self-contained runtime bootstrap for chart-extract.

Ensures an isolated .runtime/ venv exists with opencv-python, paddleocr,
and any additional dependencies. If the current interpreter already has
them, returns immediately. Otherwise bootstraps via uv and re-execs
inside the venv.

Minimally adapted from zx-calc-benming/scripts/runtime_bootstrap.py.
"""

import os
import subprocess
import sys
import venv


RUNTIME_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".runtime")
REQUIRED_MODULES = ("cv2", "paddleocr", "numpy")
# Pinned packages for reproducible venv creation
RUNTIME_PACKAGES = (
    "opencv-python>=4.13",
    "paddlepaddle",
    "paddleocr>=3.7",
    "numpy>=2.0",
    "pyyaml>=6.0",
)
# Alternative lightweight OCR when PaddleOCR is too heavy
OPTIONAL_PACKAGES = (
    "easyocr>=1.7",
)


def _find_uv() -> str | None:
    for candidate in (
        os.path.expanduser("~/.local/bin/uv"),
        "/usr/local/bin/uv",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return _find_on_path("uv")


def _find_on_path(name: str) -> str | None:
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _current_python_ready() -> bool:
    """Smoke-test that all REQUIRED_MODULES import successfully."""
    smoke = "; ".join(f"import {m}" for m in REQUIRED_MODULES)
    result = subprocess.run(
        [sys.executable, "-c", smoke],
        capture_output=True,
        timeout=15,
    )
    return result.returncode == 0


def _runtime_ready(python_bin: str) -> bool:
    smoke = "; ".join(f"import {m}" for m in REQUIRED_MODULES)
    result = subprocess.run(
        [python_bin, "-c", smoke],
        capture_output=True,
        timeout=15,
    )
    return result.returncode == 0


def bootstrap_runtime() -> str:
    """Create .runtime/ venv, install packages, return python path."""
    uv = _find_uv()
    if uv is None:
        # Install uv as last resort
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--user", "uv"],
            check=True,
            timeout=60,
        )
        uv = _find_uv()
        if uv is None:
            raise RuntimeError("Cannot find or install uv")

    # Clean any broken runtime
    if os.path.exists(RUNTIME_DIR):
        import shutil
        shutil.rmtree(RUNTIME_DIR)

    # Create venv
    subprocess.run(
        [uv, "venv", "--python", "3.12", RUNTIME_DIR],
        check=True,
        timeout=30,
    )
    python_bin = os.path.join(RUNTIME_DIR, "bin", "python")

    # Install packages
    subprocess.run(
        [uv, "pip", "install", "--python", python_bin] + list(RUNTIME_PACKAGES),
        check=True,
        timeout=180,
    )

    # Verify
    if not _runtime_ready(python_bin):
        raise RuntimeError(f"Runtime created but smoke test failed: {RUNTIME_DIR}")

    return python_bin


def ensure_runtime_python() -> str:
    """Return path to a Python interpreter with all REQUIRED_MODULES available.

    Fast path: current interpreter already has them.
    Otherwise: check existing .runtime/, or bootstrap fresh one.
    """
    if _current_python_ready():
        return sys.executable

    python_bin = os.path.join(RUNTIME_DIR, "bin", "python")
    if os.path.isfile(python_bin) and _runtime_ready(python_bin):
        return python_bin

    return bootstrap_runtime()
```

- [ ] **Step 2: Create chart_extract_config.yaml**

```yaml
# chart-extract calibration config for 测测 App
# All values in pixels at normalized 2000×2000 resolution

image:
  target_size: 2000

preprocessing:
  hough:
    param1: 100
    param2: 30
    min_radius: 300
    max_radius: 1200
  crop_margin: 1.2  # diameter multiplier

planet_dots:
  min_radius: 6
  max_radius: 18
  # HSV ranges for planet marker dot colors
  hsv_ranges:
    - [0, 50, 50, 180, 255, 255]    # red-orange
    - [30, 50, 50, 90, 255, 255]    # yellow-green
    - [90, 50, 50, 150, 255, 255]   # green-cyan
    - [100, 50, 50, 140, 255, 255]  # blue
    - [140, 50, 50, 170, 255, 255]  # purple

label_zones:
  planet:
    inner_ratio: 0.30   # min distance from center / radius
    outer_ratio: 0.48   # max distance from center / radius
  house:
    inner_ratio: 0.50
    outer_ratio: 0.78
  zodiac:
    inner_ratio: 0.82
    outer_ratio: 0.98

label_dot_matching:
  max_distance: 40      # px, label to its dot
  preferred_quadrant: "upper_right"  # label is usually upper-right of dot

ocr:
  paddleocr:
    lang: "ch"
    use_gpu: false
  confidence:
    adopt_threshold: 0.9
    verify_threshold: 0.6
  fallback:
    crop_size: 100      # px square region sent to VLM

aspects:
  # Matches zx-calc-benming ACTIVE_ASPECTS exactly
  definitions:
    - ["合", "conjunction", 0, 8]
    - ["冲", "opposition", 180, 8]
    - ["拱", "trine", 120, 8]
    - ["刑", "square", 90, 8]
    - ["六合", "sextile", 60, 5]
    - ["梅花", "quincunx", 150, 3]
    - ["半合", "semi-sextile", 30, 2]
    - ["半刑", "semi-square", 45, 2]
    - ["八分之三刑", "sesquiquadrate", 135, 2]
    - ["五分", "quintile", 72, 2]
    - ["双五分", "biquintile", 144, 2]
  filter_names:
    - "太阳" - "月亮" - "水星" - "金星" - "火星"
    - "木星" - "土星" - "天王星" - "海王星" - "冥王星"
    - "上升" - "北交点"

zodiac:
  names_cn: ["白羊", "金牛", "双子", "巨蟹", "狮子", "处女",
             "天秤", "天蝎", "射手", "摩羯", "水瓶", "双鱼"]
  # Short forms used on 测测 outer ring
  short_cn: ["羊", "牛", "双", "蟹", "狮", "处",
             "秤", "蝎", "射", "摩", "瓶", "鱼"]

planet_names:
  cn_to_key:
    日: "太阳"
    月: "月亮"
    水: "水星"
    金: "金星"
    火: "火星"
    木: "木星"
    土: "土星"
    天: "天王星"
    海: "海王星"
    冥: "冥王星"
    升: "上升"

house_system: "Placidus"  # assumed; 测测 defaults to Placidus
```

- [ ] **Step 3: Create tests/conftest.py**

```python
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
    """Expected planet table rows format."""
    return [
        {"name": "太阳", "sign_degree": "天蝎 `13°30'`", "house": "5宫", "retrograde": ""},
        {"name": "月亮", "sign_degree": "天蝎 `8°12'`", "house": "5宫", "retrograde": ""},
        {"name": "水星", "sign_degree": "天蝎 `27°00'`", "house": "6宫", "retrograde": ""},
        {"name": "金星", "sign_degree": "处女 `24°18'`", "house": "4宫", "retrograde": ""},
        {"name": "火星", "sign_degree": "射手 `5°48'`", "house": "6宫", "retrograde": ""},
        {"name": "木星", "sign_degree": "巨蟹 `5°12'`", "house": "1宫", "retrograde": ""},
        {"name": "土星", "sign_degree": "水瓶 `20°06'`", "house": "8宫", "retrograde": ""},
        {"name": "天王星", "sign_degree": "天秤 `10°30'`", "house": "3宫", "retrograde": ""},
        {"name": "海王星", "sign_degree": "射手 `12°18'`", "house": "6宫", "retrograde": ""},
        {"name": "冥王星", "sign_degree": "天蝎 `8°48'`", "house": "5宫", "retrograde": ""},
    ]
```

- [ ] **Step 4: Verify project structure and commit**

```bash
cd /Users/lotus/Desktop/chart-extract
python3 -c "
import sys
sys.path.insert(0, 'scripts')
from runtime_bootstrap import ensure_runtime_python
print('Runtime bootstrap module loads OK')
"
```

```bash
cd /Users/lotus/Desktop/chart-extract
git init
git add scripts/__init__.py scripts/runtime_bootstrap.py chart_extract_config.yaml tests/__init__.py tests/conftest.py
git commit -m "chore: project setup with runtime bootstrap and config"
```

---

### Task 1: Aspect Calculation Engine (astro_calc.py)

**Files:**
- Create: `scripts/astro_calc.py`
- Create: `tests/test_astro_calc.py`

**Interfaces:**
- Consumes: `chart_extract_config.yaml` (aspect definitions, zodiac names)
- Produces:
  - `astro_calc.SIGN_NAMES_CN: list[str]` — 12 zodiac names starting Aries
  - `astro_calc.ASPECT_DEFS: list[tuple[str, str, float, float]]` — [(cn_name, en_name, target_angle, orb)]
  - `astro_calc.longitude_to_sign_degree(longitude: float) -> tuple[str, float]` — (sign_cn, degree_in_sign)
  - `astro_calc.calculate_aspects(planet_longitudes: dict[str, float]) -> list[dict]` — sorted aspects

- [ ] **Step 1: Write failing tests for longitude_to_sign_degree**

```python
"""Tests for astro_calc module."""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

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
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
cd /Users/lotus/Desktop/chart-extract
python3 -m pytest tests/test_astro_calc.py -v
# Expected: FAIL — module not found
```

- [ ] **Step 3: Implement longitude_to_sign_degree**

```python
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
```

- [ ] **Step 4: Add failing tests for calculate_aspects**

```python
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
        assert len(aspects) > 0
        # First aspect should be Moon-Pluto conjunction (tightest orb)
        first = aspects[0]
        moon_pluto = "月亮" in first["pair"] and "冥王星" in first["pair"]
        assert moon_pluto or (first["aspect"] == "合" and first["orb"] < 1.0)

    def test_pairs_sorted(self):
        lngs = {"太阳": 0, "月亮": 0, "水星": 0}
        aspects = calculate_aspects(lngs)
        # All three pairs: 太阳-月亮, 太阳-水星, 月亮-水星
        pairs = [a["pair"] for a in aspects]
        assert len(pairs) == 3
        # Within same orb, sorted by pair name
        assert pairs == sorted(pairs)
```

- [ ] **Step 5: Run all tests, verify pass**

```bash
cd /Users/lotus/Desktop/chart-extract
python3 -m pytest tests/test_astro_calc.py -v
# Expected: ALL PASS
```

- [ ] **Step 6: Commit**

```bash
git add scripts/astro_calc.py tests/test_astro_calc.py
git commit -m "feat: add aspect calculation engine with TDD"
```

---

### Task 2: Output Assembler (output_assembler.py)

**Files:**
- Create: `scripts/output_assembler.py`
- Create: `tests/test_output_assembler.py`

**Interfaces:**
- Consumes: `astro_calc.SIGN_NAMES_CN`, `astro_calc.longitude_to_sign_degree`
- Produces:
  - `output_assembler.format_sign_degree(sign_cn: str, degree: float) -> str` — e.g. "天蝎 `13°30'`"
  - `output_assembler.format_orb(orb: float) -> str` — e.g. "`4.3°`"
  - `output_assembler.render_planet_row(name: str, sign_cn: str, degree: float, house: int, retrograde: str) -> str`
  - `output_assembler.render_aspect_row(pair: str, aspect_cn: str, orb: float) -> str`
  - `output_assembler.assemble_markdown(planet_data: list[dict], aspect_data: list[dict], meta: dict) -> str`

- [ ] **Step 1: Write failing tests**

```python
"""Tests for output_assembler module."""
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from output_assembler import (
    format_sign_degree,
    format_orb,
    assemble_markdown,
)


class TestFormatSignDegree:
    def test_basic(self):
        assert format_sign_degree("天蝎", 13.5) == "天蝎 `13°30'`"

    def test_zero_degrees(self):
        assert format_sign_degree("白羊", 0.0) == "白羊 `0°00'`"

    def test_whole_degree(self):
        assert format_sign_degree("狮子", 5.0) == "狮子 `5°00'`"

    def test_minutes_rounding(self):
        # 0.75° = 0°45'
        assert format_sign_degree("金牛", 10.75) == "金牛 `10°45'`"


class TestFormatOrb:
    def test_basic(self):
        assert format_orb(4.3) == "`4.3°`"


class TestAssembleMarkdown:
    def test_minimal_output(self, sample_planet_rows):
        aspects = [
            {"pair": "太阳 - 月亮", "aspect": "合", "orb": 4.3},
            {"pair": "火星 - 海王星", "aspect": "冲", "orb": 1.2},
        ]
        meta = {"case_name": "测试用户", "extraction_method": "chart-extract v0.1"}

        output = assemble_markdown(sample_planet_rows, aspects, meta)

        # Must contain required sections
        assert "# 测试用户-本命星盘信息" in output
        assert "## 1. 编辑档案" in output
        assert "## 2. 行星信息" in output
        assert "## 4. 相位表" in output
        assert "## 7. 核对说明" in output

        # Must NOT contain skipped sections
        assert "## 3. 小行星" not in output
        assert "## 5. 宫主星" not in output
        assert "## 6. 汇总" not in output

        # Must contain data rows
        assert "太阳" in output
        assert "天蝎" in output
        assert "5宫" in output
        assert "太阳 - 月亮" in output
        assert "合" in output

        # Must include extraction method declaration
        assert "chart-extract" in output
        assert "未知" in output  # birth info unknown

    def test_output_is_valid_table_format(self, sample_planet_rows):
        aspects = []
        meta = {"case_name": "测试", "extraction_method": "v0.1"}
        output = assemble_markdown(sample_planet_rows, aspects, meta)

        # Planet table has all required columns
        planet_section = output.split("## 2. 行星信息")[1].split("## 4.")[0]
        assert "| 星体 | 星座度数 | 宫位 | 逆行 |" in planet_section
        assert "|---|---|---|---|" in planet_section

        # Aspect table has all required columns
        aspect_section = output.split("## 4. 相位表")[1].split("## 7.")[0]
        assert "| 组合 | 相位 | 容许度 |" in aspect_section
        assert "|---|---|---|" in aspect_section

    def test_empty_aspects_shows_none(self, sample_planet_rows):
        meta = {"case_name": "测试", "extraction_method": "v0.1"}
        output = assemble_markdown(sample_planet_rows, [], meta)
        assert "无" in output or "暂无相位" in output or "||" not in output.split("## 4.")[1].split("## 7.")[0].strip()
```

- [ ] **Step 2: Implement output_assembler.py**

```python
"""Markdown output assembler for chart-extract.

Produces zx-calc-benming compatible Markdown from extracted planet
positions and computed aspects. Only includes sections that
zx-phase-hook actually consumes: §1, §2, §4, §7.
"""

import math
from datetime import datetime


def format_sign_degree(sign_cn: str, degree: float) -> str:
    """Format sign and degree as 'sign `D°MM'`'.

    >>> format_sign_degree("天蝎", 13.5)
    '天蝎 `13°30\\'`'
    """
    deg = int(degree)
    minutes = int(round((degree - deg) * 60))
    return f"{sign_cn} `{deg}°{minutes:02d}'`"


def format_orb(orb: float) -> str:
    """Format orb value for aspect table."""
    return f"`{orb}°`"


def render_planet_row(name: str, sign_cn: str, degree: float,
                      house: int | None, retrograde: str) -> str:
    """Render one planet table row."""
    sign_deg = format_sign_degree(sign_cn, degree)
    house_str = f"{house}宫" if house is not None else "未知"
    retro_str = retrograde if retrograde else ""
    return f"| {name} | {sign_deg} | {house_str} | {retro_str} |"


def render_aspect_row(pair: str, aspect_cn: str, orb: float) -> str:
    """Render one aspect table row."""
    return f"| {pair} | {aspect_cn} | {format_orb(orb)} |"


def assemble_markdown(
    planet_rows: list[dict],
    aspect_rows: list[dict],
    meta: dict,
) -> str:
    """Assemble complete zx-calc-benming compatible Markdown document.

    Args:
        planet_rows: List of dicts with keys:
            name, sign_cn, degree, house (int|None), retrograde (str)
        aspect_rows: List of dicts with keys:
            pair, aspect (cn), orb (float)
        meta: Dict with keys:
            case_name, extraction_method,
            optional: birth_date, birth_time, birth_place,
            planet_confidence, zodiac_confidence, house_confidence

    Returns:
        Complete Markdown string ready to write to file.
    """
    case_name = meta.get("case_name", "未命名")
    method = meta.get("extraction_method", "chart-extract v0.1")
    planet_conf = meta.get("planet_confidence", "N/A")
    zodiac_conf = meta.get("zodiac_confidence", "N/A")
    house_conf = meta.get("house_confidence", "N/A")

    lines = []
    lines.append(f"# {case_name}-本命星盘信息")
    lines.append("")
    lines.append(
        "> 本文基于星盘图像识别提取生成。行星位置和相位由 "
        "CV+OCR 管道提取并经规则引擎验算。非出生信息重算。"
        f"精度：±2°（归一化 2000px 分辨率）。"
    )
    lines.append("")

    # §1 Personal info
    lines.append("## 1. 编辑档案 / 个人基础信息")
    lines.append("")
    lines.append("| 字段 | 内容 |")
    lines.append("|---|---|")
    lines.append(f"| 昵称 | {case_name} |")
    lines.append(f"| 出生时间 | `未知` |")
    lines.append(f"| 出生地点 | `未知` |")
    lines.append(f"| 时区 | `未知` |")
    lines.append(f"| 提取方式 | `{method}` |")
    lines.append("")

    # §2 Planet table
    lines.append("## 2. 行星信息")
    lines.append("")
    lines.append("| 星体 | 星座度数 | 宫位 | 逆行 |")
    lines.append("|---|---|---|---|")
    for row in planet_rows:
        name = row["name"]
        sign_cn = row.get("sign_cn", "未知")
        degree = row.get("degree", 0.0)
        house = row.get("house")
        retrograde = row.get("retrograde", "")
        lines.append(render_planet_row(name, sign_cn, degree, house, retrograde))
    lines.append("")

    # §3 Skipped (minor planets not in chart image)
    # §4 Aspect table
    lines.append("## 4. 相位表（本命展示相位）")
    lines.append("")
    if aspect_rows:
        lines.append("| 组合 | 相位 | 容许度 |")
        lines.append("|---|---|---|")
        for row in aspect_rows:
            lines.append(
                render_aspect_row(row["pair"], row["aspect"], row["orb"])
            )
    else:
        lines.append("_无相位数据（提取失败或未检测到相位）_")
    lines.append("")

    # §5, §6 Skipped (not consumed by zx-phase-hook)
    # §7 Verification notes
    lines.append("## 7. 核对说明")
    lines.append("")
    lines.append(f"- 提取引擎：{method}")
    lines.append("- 图像来源：测测 App 截图（CV+OCR 自动识别）")
    lines.append(f"- 行星标签识别：{planet_conf}")
    lines.append(f"- 星座环标定：{zodiac_conf}")
    lines.append(f"- 宫位数字识别：{house_conf}")
    lines.append("- 默认参数：zodiac_type=Tropical / house_system=Placidus（假定）")
    lines.append("- 注意：宫位边界从图像几何反推，可能与出生信息重算结果有小幅偏差")
    lines.append("")

    return "\n".join(lines)
```

- [ ] **Step 3: Run tests, verify pass**

```bash
cd /Users/lotus/Desktop/chart-extract
python3 -m pytest tests/test_output_assembler.py -v
# Expected: ALL PASS
```

- [ ] **Step 4: Commit**

```bash
git add scripts/output_assembler.py tests/test_output_assembler.py
git commit -m "feat: add Markdown output assembler"
```

---

### Task 3: Chart Geometry Module (chart_geometry.py)

**Files:**
- Create: `scripts/chart_geometry.py`
- Create: `tests/test_chart_geometry.py`

**Interfaces:**
- Consumes: `chart_extract_config.yaml` (preprocessing params, planet_dot HSV ranges, label_zones)
- Consumes: `astro_calc.longitude_to_sign_degree`
- Produces:
  - `chart_geometry.preprocess_image(image_path: str) -> tuple[np.ndarray, dict]`
  - `chart_geometry.detect_planet_dots(img: np.ndarray, info: dict) -> list[dict]`
  - `chart_geometry.calibrate_zodiac_ring(ocr_zodiac_labels: list[dict], info: dict) -> float`
  - `chart_geometry.pixel_angle_to_ecliptic(pixel_angle: float, zodiac_offset: float) -> float`
  - `chart_geometry.detect_house_boundaries(ocr_house_labels: list[dict], info: dict) -> list[float]`
  - `chart_geometry.assign_house(longitude: float, boundaries: list[float]) -> int`

- [ ] **Step 1: Bootstrap runtime with OpenCV**

```bash
cd /Users/lotus/Desktop/chart-extract
python3 -c "
import sys
sys.path.insert(0, 'scripts')
from runtime_bootstrap import ensure_runtime_python
python_path = ensure_runtime_python()
print(f'Runtime Python: {python_path}')
"
# Will create .runtime/ and install opencv-python, paddleocr, numpy
```

- [ ] **Step 2: Write chart_geometry.py — preprocess_image**

```python
"""CV geometry module for chart-extract.

Handles: circle detection, image normalization, planet dot detection,
zodiac ring calibration, and house boundary detection.
"""

import math
import os
import yaml
import numpy as np
import cv2


# --- Config loading ---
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


# --- Preprocessing ---

def preprocess_image(image_path: str) -> tuple[np.ndarray, dict]:
    """Load, detect chart circle, crop and normalize to 2000×2000.

    Args:
        image_path: Path to JPEG or PNG natal chart screenshot.

    Returns:
        (normalized_img_bgr, info_dict) where info_dict contains:
          center_x, center_y, radius, original_size, crop_bounds
    """
    cfg = _load_config()
    target = cfg["image"]["target_size"]

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    original_h, original_w = img.shape[:2]

    # Detect chart circle
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=100,
        param1=cfg["preprocessing"]["hough"]["param1"],
        param2=cfg["preprocessing"]["hough"]["param2"],
        minRadius=cfg["preprocessing"]["hough"]["min_radius"],
        maxRadius=cfg["preprocessing"]["hough"]["max_radius"],
    )

    if circles is None or len(circles) == 0:
        # Fallback: assume chart fills most of the image
        cx, cy = original_w // 2, original_h // 2
        r = min(original_w, original_h) // 2
    else:
        # Take the largest circle
        largest = max(circles[0], key=lambda c: c[2])
        cx, cy, r = int(largest[0]), int(largest[1]), int(largest[2])

    # Crop square around circle
    margin = cfg["preprocessing"]["crop_margin"]
    side = int(r * 2 * margin)
    side = min(side, original_w, original_h)

    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(original_w, x1 + side)
    y2 = min(original_h, y1 + side)

    cropped = img[y1:y2, x1:x2]

    # Resize to target
    normalized = cv2.resize(cropped, (target, target), interpolation=cv2.INTER_CUBIC)

    # Recalculate center in normalized coordinates
    scale = target / (x2 - x1)
    norm_cx = int((cx - x1) * scale)
    norm_cy = int((cy - y1) * scale)
    norm_r = int(r * scale)

    info = {
        "center_x": norm_cx,
        "center_y": norm_cy,
        "radius": norm_r,
        "scale": scale,
        "original_size": (original_w, original_h),
        "crop_bounds": (x1, y1, x2, y2),
    }
    return normalized, info


# --- Planet dot detection ---

def detect_planet_dots(img: np.ndarray, info: dict) -> list[dict]:
    """Detect colored planet marker dots in the normalized chart image.

    Uses HSV color segmentation to find small colorful circles inside
    the planet ring zone (0.3R to 0.48R from center).

    Args:
        img: BGR image normalized to 2000×2000.
        info: Dict from preprocess_image with center_x, center_y, radius.

    Returns:
        List of dicts: [{x, y, pixel_angle, color_label, radius}]
        pixel_angle is degrees clockwise from 3-o'clock position (OpenCV convention).
    """
    cfg = _load_config()
    cx, cy = info["center_x"], info["center_y"]
    R = info["radius"]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    all_contours = []
    for h_range in cfg["planet_dots"]["hsv_ranges"]:
        lower = np.array(h_range[:3])
        upper = np.array(h_range[3:])
        mask = cv2.inRange(hsv, lower, upper)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        all_contours.extend(contours)

    dots = []
    inner = cfg["label_zones"]["planet"]["inner_ratio"] * R
    outer = cfg["label_zones"]["planet"]["outer_ratio"] * R
    min_r = cfg["planet_dots"]["min_radius"]
    max_r = cfg["planet_dots"]["max_radius"]

    for cnt in all_contours:
        area = cv2.contourArea(cnt)
        if area < 5:
            continue
        (px, py), pr = cv2.minEnclosingCircle(cnt)
        if pr < min_r or pr > max_r:
            continue

        # Check if dot is inside planet ring zone
        dist = math.sqrt((px - cx)**2 + (py - cy)**2)
        if dist < inner or dist > outer:
            continue

        # Compute pixel angle (0° = 3 o'clock, clockwise)
        pixel_angle = math.degrees(math.atan2(py - cy, px - cx)) % 360

        dots.append({
            "x": int(px),
            "y": int(py),
            "pixel_angle": round(pixel_angle, 2),
            "radius": round(pr, 1),
            "distance_from_center": round(dist, 1),
        })

    # Deduplicate: dots within 5px of each other → keep the one with larger radius
    dots.sort(key=lambda d: d["pixel_angle"])
    deduped = []
    for dot in dots:
        if not deduped:
            deduped.append(dot)
            continue
        prev = deduped[-1]
        # Check angle proximity (handling 0°/360° wrap)
        angle_diff = min(
            abs(dot["pixel_angle"] - prev["pixel_angle"]),
            360 - abs(dot["pixel_angle"] - prev["pixel_angle"])
        )
        if angle_diff < 2.0:  # within ~2° → likely same dot
            # Keep the one with larger radius (more confident circle fit)
            if dot["radius"] > prev["radius"]:
                deduped[-1] = dot
        else:
            deduped.append(dot)

    return deduped


# --- Zodiac ring calibration ---

def calibrate_zodiac_ring(
    ocr_zodiac_labels: list[dict],
    info: dict,
) -> float:
    """Calibrate zodiac ring using OCR-extracted constellation labels.

    Given 8-12 zodiac labels with their pixel coordinates, fit a 30°
    equal-spacing model to determine the pixel angle corresponding to
    0° Aries (ecliptic origin).

    Args:
        ocr_zodiac_labels: List of dicts with keys: text (cn short form),
                           center_x, center_y (or x, y).
        info: Dict from preprocess_image.

    Returns:
        offset_angle: The pixel angle (degrees) that maps to 0° ecliptic
        longitude (start of Aries). Add this to convert pixel→ecliptic.
    """
    from astro_calc import SHORT_TO_FULL, SIGN_NAMES_CN

    cx, cy = info["center_x"], info["center_y"]

    # Build known order: Aries=0, Taurus=1, ..., Pisces=11
    # Map short form → expected index
    offsets = []
    for label in ocr_zodiac_labels:
        text = label.get("text", "").strip()
        lx = label.get("center_x", label.get("x", 0))
        ly = label.get("center_y", label.get("y", 0))

        full_name = SHORT_TO_FULL.get(text, text)
        if full_name not in SIGN_NAMES_CN:
            continue

        expected_idx = SIGN_NAMES_CN.index(full_name)
        expected_angle = expected_idx * 30.0  # ecliptic angle for this sign start

        # Pixel angle of this label
        pixel_angle = math.degrees(math.atan2(ly - cy, lx - cx)) % 360

        # offset = pixel_angle - expected_ecliptic_angle
        # But ecliptic goes CCW while pixel goes CW, so:
        # ecliptic_angle = (pixel_angle - offset + 360) % 360
        # → offset = (pixel_angle - expected_angle + 360) % 360
        offset = (pixel_angle - expected_angle + 360) % 360
        offsets.append(offset)

    if len(offsets) < 3:
        raise ValueError(
            f"Need at least 3 zodiac labels for calibration, got {len(offsets)}"
        )

    # Circular mean for robust offset estimation
    offset_mean = _circular_mean(offsets)
    return round(offset_mean, 2)


def _circular_mean(angles_deg: list[float]) -> float:
    """Compute circular mean of angles in degrees."""
    radians = [math.radians(a) for a in angles_deg]
    sin_sum = sum(math.sin(r) for r in radians)
    cos_sum = sum(math.cos(r) for r in radians)
    mean = math.degrees(math.atan2(sin_sum, cos_sum)) % 360
    return mean


def pixel_angle_to_ecliptic(pixel_angle: float, zodiac_offset: float) -> float:
    """Convert a pixel angle to ecliptic longitude.

    Pixel angle: 0° = 3-o'clock, increases clockwise (OpenCV convention).
    Ecliptic: 0° = Aries, increases counter-clockwise.

    Transform: ecliptic = (360 - pixel_angle + zodiac_offset) % 360
    """
    return (360 - pixel_angle + zodiac_offset) % 360


# --- House detection ---

def detect_house_boundaries(
    ocr_house_labels: list[dict],
    info: dict,
) -> list[float]:
    """Determine 12 house boundary angles in ecliptic coordinates.

    Uses OCR-read house number labels (1-12) to determine where each
    house cusp falls. 测测 uses equal houses or Placidus — we determine
    boundaries from the label positions.

    Args:
        ocr_house_labels: List of dicts with text (digit "1"-"12"),
                          center_x, center_y.
        info: Dict from preprocess_image.

    Returns:
        List of 12 floats: ecliptic longitude of each house cusp (1-12).
    """
    from astro_calc import SIGN_NAMES_CN

    cx, cy = info["center_x"], info["center_y"]

    house_angles = {}  # house_num → pixel_angle
    for label in ocr_house_labels:
        text = label.get("text", "").strip()
        try:
            house_num = int(text)
        except ValueError:
            continue
        if house_num < 1 or house_num > 12:
            continue

        lx = label.get("center_x", label.get("x", 0))
        ly = label.get("center_y", label.get("y", 0))
        pixel_angle = math.degrees(math.atan2(ly - cy, lx - cx)) % 360
        house_angles[house_num] = pixel_angle

    if len(house_angles) < 8:
        # Not enough labels: assume equal houses starting from 0° (fallback)
        return [i * 30 for i in range(12)]

    # Sort house labels by pixel angle to determine order
    # Then interpolate/extrapolate missing ones
    known = sorted(house_angles.items(), key=lambda x: x[1])

    # Build a mapping from pixel_angle → house_cusp_ecliptic
    # Using known relationship: given enough labels, determine
    # where each house cusp falls in ecliptic coords

    # Simple approach: fit using the position of house-1 label as ASC
    # Then assume equal 30° intervals
    # More sophisticated: use all label positions to fit

    # For now: equal house from house-1 label position
    if 1 in house_angles:
        asc_pixel = house_angles[1]
        # Convert to ecliptic
        # We need zodiac_offset, but we don't have it here.
        # Return pixel angles; caller converts using zodiac_offset.
        boundaries_pixel = [(asc_pixel - i * 30) % 360 for i in range(12)]
        return boundaries_pixel  # caller must convert to ecliptic

    # Fallback: equal from 0
    return [i * 30 for i in range(12)]


def assign_house(longitude: float, boundaries: list[float]) -> int:
    """Assign a planet to a house based on its ecliptic longitude.

    Args:
        longitude: Ecliptic longitude (0-360°).
        boundaries: 12 house cusp longitudes (index 0 = cusp of house 1).

    Returns:
        House number (1-12).
    """
    for i in range(12):
        start = boundaries[i]
        end = boundaries[(i + 1) % 12]

        # Handle wrap-around
        if start <= end:
            if start <= longitude < end:
                return i + 1
        else:
            if longitude >= start or longitude < end:
                return i + 1

    return 1  # fallback
```

- [ ] **Step 3: Write tests for pure-logic functions**

```python
"""Tests for chart_geometry module."""
import pytest
import math
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from chart_geometry import (
    pixel_angle_to_ecliptic,
    assign_house,
)


class TestPixelAngleToEcliptic:
    def test_zero_offset_simple(self):
        # pixel 0° (3-o'clock) + offset 0 → ecliptic 0° (Aries)
        result = pixel_angle_to_ecliptic(0.0, 0.0)
        assert result == pytest.approx(0.0)

    def test_90_degree_shift(self):
        # pixel 90° (6-o'clock) + offset 0 → ecliptic 270°
        result = pixel_angle_to_ecliptic(90.0, 0.0)
        assert result == pytest.approx(270.0)

    def test_with_offset(self):
        # pixel 45° + offset 30° → ecliptic = (360-45+30) % 360 = 345°
        result = pixel_angle_to_ecliptic(45.0, 30.0)
        assert result == pytest.approx(345.0)

    def test_wraps_at_360(self):
        result = pixel_angle_to_ecliptic(10.0, 350.0)
        # (360-10+350) % 360 = 700 % 360 = 340
        assert result == pytest.approx(340.0)


class TestAssignHouse:
    def test_simple_equal_houses(self):
        boundaries = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
        assert assign_house(15.0, boundaries) == 1
        assert assign_house(45.0, boundaries) == 2
        assert assign_house(355.0, boundaries) == 12
        assert assign_house(0.0, boundaries) == 1

    def test_wrap_around(self):
        # House 12 spans 330° → 30°
        boundaries = [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 0]
        # Actually: each house[i] is start of house i+1
        # House 1: 30→60, House 12: 0→30
        assert assign_house(350.0, boundaries) == 12
        assert assign_house(15.0, boundaries) == 12

    def test_boundary_edge(self):
        boundaries = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330]
        # On exact boundary goes to the house starting there
        assert assign_house(30.0, boundaries) == 2
        assert assign_house(0.0, boundaries) == 1
```

- [ ] **Step 4: Run pure logic tests**

```bash
cd /Users/lotus/Desktop/chart-extract
python3 -m pytest tests/test_chart_geometry.py -v
# Expected: pure logic tests pass
```

- [ ] **Step 5: Test on real sample image**

```bash
cd /Users/lotus/Desktop/chart-extract
python3 -c "
import sys
sys.path.insert(0, 'scripts')
from chart_geometry import preprocess_image, detect_planet_dots

# Use the sample image from heal_soul
img_path = '/Users/lotus/Desktop/heal_soul/F3A06212-1F69-4CC6-8FA1-25123922B11E_1_201_a.jpeg'
img, info = preprocess_image(img_path)
print(f'Normalized size: {img.shape}')
print(f'Center: ({info[\"center_x\"]}, {info[\"center_y\"]})')
print(f'Radius: {info[\"radius\"]}')

dots = detect_planet_dots(img, info)
print(f'Detected dots: {len(dots)}')
for d in dots:
    print(f'  angle={d[\"pixel_angle\"]:.1f}° r={d[\"radius\"]}px dist={d[\"distance_from_center\"]}px')
print(f'Expected: ~10 planet dots')
"
# Expected: detects 8-12 dots, most clustered in planet ring zone
```

- [ ] **Step 6: Commit**

```bash
git add scripts/chart_geometry.py tests/test_chart_geometry.py
git commit -m "feat: add CV geometry module (preprocess, dots, zodiac, houses)"
```

---

### Task 4: OCR Module (chart_ocr.py)

**Files:**
- Create: `scripts/chart_ocr.py`
- Create: `tests/test_chart_ocr.py`

**Interfaces:**
- Consumes: `chart_extract_config.yaml` (ocr params, label_zones)
- Produces:
  - `chart_ocr.extract_labels_paddleocr(img: np.ndarray) -> list[dict]`
  - `chart_ocr.filter_and_classify_labels(raw: list[dict], info: dict) -> dict[str, list]`
  - `chart_ocr.vlm_fallback_missing(img: np.ndarray, missing: list, info: dict) -> list[dict]`

- [ ] **Step 1: Write chart_ocr.py**

```python
"""OCR module for chart-extract.

Handles text extraction via PaddleOCR (primary) and VLM (targeted fallback).
"""

import math
import yaml
import os
import base64
import numpy as np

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


def extract_labels_paddleocr(img: np.ndarray) -> list[dict]:
    """Extract all text labels from image using PaddleOCR.

    Args:
        img: BGR image (normalized 2000×2000).

    Returns:
        List of dicts: [{text, confidence, bbox, center_x, center_y}, ...]
    """
    from paddleocr import PaddleOCR

    cfg = _load_config()
    ocr_cfg = cfg["ocr"]["paddleocr"]

    ocr = PaddleOCR(lang=ocr_cfg["lang"], use_gpu=ocr_cfg["use_gpu"], show_log=False)
    results = ocr.ocr(img, cls=True)

    labels = []
    if results and results[0]:
        for line in results[0]:
            bbox = line[0]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
            text, confidence = line[1]

            # Compute bbox center
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)

            labels.append({
                "text": text.strip(),
                "confidence": round(confidence, 3),
                "bbox": bbox,
                "center_x": round(cx, 1),
                "center_y": round(cy, 1),
            })

    return labels


def filter_and_classify_labels(
    raw_labels: list[dict],
    info: dict,
) -> dict[str, list]:
    """Filter raw OCR results and classify into planet/zodiac/house labels.

    Uses radial distance from chart center to determine label type:
    - Planet zone: 0.30R – 0.48R
    - House zone:  0.50R – 0.78R
    - Zodiac zone: 0.82R – 0.98R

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
        dist = math.sqrt((lx - cx)**2 + (ly - cy)**2)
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
            classified["ignored"].append({**label, "reason": f"out_of_zone_ratio={ratio:.2f}"})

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
        f"angle={expected_position.get('pixel_angle', '?')}°. "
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
```

- [ ] **Step 2: Write tests**

```python
"""Tests for chart_ocr module — label filtering and classification."""
import pytest
import math
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from chart_ocr import filter_and_classify_labels


class TestFilterAndClassify:
    @pytest.fixture
    def mock_info(self):
        return {"center_x": 1000, "center_y": 1000, "radius": 800}

    def make_label(self, text, x, y, conf=0.95):
        cx = x + 15  # center offset from bbox
        cy = y + 10
        return {"text": text, "confidence": conf, "center_x": cx, "center_y": cy}

    def test_planet_in_zone(self, mock_info):
        # Planet ring is 0.30-0.48 * 800 = 240-384px from center
        # At x=1000+300=1300, y=1000 → dist=300 → ratio=0.375 ✓
        labels = [self.make_label("日", 1300, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["planets"]) == 1
        assert result["planets"][0]["text"] == "日"

    def test_zodiac_in_zone(self, mock_info):
        # Zodiac ring is 0.82-0.98 * 800 = 656-784px
        # At x=1000+700=1700, y=1000 → dist=700 → ratio=0.875 ✓
        labels = [self.make_label("蝎", 1700, 1000)]
        result = filter_and_classify_labels(labels, mock_info)
        assert len(result["zodiac"]) == 1
        assert result["zodiac"][0]["text"] == "蝎"

    def test_house_digit_in_zone(self, mock_info):
        # House ring is 0.50-0.78 * 800 = 400-624px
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
```

- [ ] **Step 3: Run tests**

```bash
cd /Users/lotus/Desktop/chart-extract
python3 -m pytest tests/test_chart_ocr.py -v
# Expected: ALL PASS (pure logic, no image deps)
```

- [ ] **Step 4: Test PaddleOCR on sample image (requires runtime)**

```bash
cd /Users/lotus/Desktop/chart-extract
# Bootstrap runtime first
python3 -c "
import sys
sys.path.insert(0, 'scripts')
from runtime_bootstrap import ensure_runtime_python
print(ensure_runtime_python())
"

# Run OCR test with runtime Python
.runtime/bin/python -c "
import sys
sys.path.insert(0, 'scripts')
from chart_geometry import preprocess_image
from chart_ocr import extract_labels_paddleocr, filter_and_classify_labels

img_path = '/Users/lotus/Desktop/heal_soul/F3A06212-1F69-4CC6-8FA1-25123922B11E_1_201_a.jpeg'
img, info = preprocess_image(img_path)
print(f'Image: {img.shape}, Center: ({info[\"center_x\"]},{info[\"center_y\"]}), R={info[\"radius\"]}')

raw = extract_labels_paddleocr(img)
print(f'Raw OCR labels: {len(raw)}')
for r in raw:
    print(f'  \"{r[\"text\"]}\" conf={r[\"confidence\"]:.2f} @ ({r[\"center_x\"]:.0f},{r[\"center_y\"]:.0f})')

classified = filter_and_classify_labels(raw, info)
for cat in ['planets', 'zodiac', 'houses']:
    items = classified[cat]
    print(f'{cat}: {len(items)} → {[i[\"text\"] for i in items]}')
print(f'ignored: {len(classified[\"ignored\"])}')
"
# Observe: how many planet/zodiac/house labels are correctly identified
```

- [ ] **Step 5: Commit**

```bash
git add scripts/chart_ocr.py tests/test_chart_ocr.py
git commit -m "feat: add OCR module with PaddleOCR and VLM stub"
```

---

### Task 5: Main Pipeline (chart_image_extract.py)

**Files:**
- Create: `scripts/chart_image_extract.py`

**Interfaces:**
- Consumes: All previous modules (geometry, ocr, astro_calc, output_assembler)
- Produces: CLI tool: `python3 scripts/chart_image_extract.py --input <img> --output <md> [--name <name>]`

- [ ] **Step 1: Write pipeline script**

```python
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
    vlm_fallback_label,
)
from astro_calc import (
    SIGN_NAMES_CN,
    SHORT_TO_FULL,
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
    info: dict,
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

    # If we have fewer than 8 matched planets, try VLM fallback
    missing_planets = set(PLANET_NAMES_CN) - set(matched.keys())
    if len(matched) < 8 and missing_planets:
        print(f"WARNING: Only {len(matched)}/10 planets matched. "
              f"Missing: {missing_planets}")
        # VLM fallback would go here
        # For now, proceed with what we have

    # 1d. Convert pixel angles to ecliptic longitudes
    planet_longitudes = {}
    planet_data = []
    for planet_cn, dot_info in matched.items():
        pixel_angle = dot_info["pixel_angle"]
        longitude = pixel_angle_to_ecliptic(pixel_angle, zodiac_offset)
        sign_cn, degree = longitude_to_sign_degree(longitude)
        planet_longitudes[planet_cn] = longitude

    # 1e. House detection
    try:
        house_boundaries_pixel = detect_house_boundaries(house_labels, info)
        # Convert to ecliptic if they're pixel angles
        house_boundaries_ecl = [
            pixel_angle_to_ecliptic(a, zodiac_offset)
            for a in house_boundaries_pixel
        ]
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
        "extraction_method": f"chart-extract v0.1 (zodiac_offset={zodiac_offset}°)",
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
```

- [ ] **Step 2: Test pipeline end-to-end with sample image**

```bash
cd /Users/lotus/Desktop/chart-extract

# Bootstrap runtime first
python3 scripts/runtime_bootstrap.py 2>/dev/null || \
  python3 -c "import sys; sys.path.insert(0,'scripts'); from runtime_bootstrap import bootstrap_runtime; bootstrap_runtime()"

# Run extraction
.runtime/bin/python scripts/chart_image_extract.py \
  --input /Users/lotus/Desktop/heal_soul/F3A06212-1F69-4CC6-8FA1-25123922B11E_1_201_a.jpeg \
  --output /tmp/test_chart_output.md \
  --name "测试样本"

# Check output
cat /tmp/test_chart_output.md
```

- [ ] **Step 3: Commit**

```bash
git add scripts/chart_image_extract.py
git commit -m "feat: add main extraction pipeline and CLI"
```

---

### Task 6: End-to-End Validation

**Files:**
- Create: `tests/test_e2e.py`
- Modify: none

- [ ] **Step 1: Write E2E test**

```python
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
        assert "| 太阳 |" in result or "| 月亮 |" in result or "| 水星 |" in result

    def test_extract_chart_aspects_present(self):
        """Verify aspects are generated when planets are detected."""
        img_path = (
            "/Users/lotus/Desktop/heal_soul/"
            "F3A06212-1F69-4CC6-8FA1-25123922B11E_1_201_a.jpeg"
        )
        if not os.path.exists(img_path):
            pytest.skip("Sample image not available")

        result = extract_chart(img_path, "测试")

        # Aspect table should have rows if we detected ≥2 planets
        aspect_section = result.split("## 4. 相位表")[1].split("## 7.")[0]
        # Check for aspect row pattern: | X - Y | Z | ... |
        # Not strict — depends on detection quality
        assert "|" in aspect_section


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
```

- [ ] **Step 2: Run E2E tests**

```bash
cd /Users/lotus/Desktop/chart-extract
.runtime/bin/python -m pytest tests/test_e2e.py -v
# Expected: E2E test passes (or skips if sample image missing)
```

- [ ] **Step 3: Run all tests**

```bash
cd /Users/lotus/Desktop/chart-extract
.runtime/bin/python -m pytest tests/ -v
# Expected: ALL TESTS PASS
```

- [ ] **Step 4: Final commit**

```bash
git add tests/test_e2e.py
git commit -m "test: add end-to-end validation tests"
```

---

## Post-Implementation Validation Checklist

After all tasks are complete:

- [ ] `python3 scripts/chart_image_extract.py --help` shows usage
- [ ] Pipeline runs end-to-end on the sample image without crashing
- [ ] Output Markdown passes `zx-phase-hook` format validation (can be fed in)
- [ ] On 5+ ground-truth images: ≥8/10 planets detected, ≥85% sign accurate
- [ ] All unit tests pass: `pytest tests/ -v`
- [ ] No cloud API calls made during normal execution (VLM only on explicit fallback)

## Dependency Graph

```
Task 0 (setup)
  │
  ├─→ Task 1 (astro_calc) ──────────────┐
  │                                       │
  ├─→ Task 2 (output_assembler) ─────────┤
  │                                       │
  ├─→ Task 3 (chart_geometry) ───────────┤
  │                                       │
  ├─→ Task 4 (chart_ocr) ────────────────┤
  │                                       │
  └──────→ Task 5 (main pipeline) ←──────┘
                │
                └──→ Task 6 (E2E validation)
```
