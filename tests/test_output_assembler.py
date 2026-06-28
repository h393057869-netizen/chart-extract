"""Tests for output_assembler module."""
import pytest
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))


# Module won't exist yet — import will fail in RED phase
try:
    from output_assembler import (
        format_sign_degree,
        format_orb,
        assemble_markdown,
    )
except ImportError:
    format_sign_degree = None
    format_orb = None
    assemble_markdown = None


needs_module = pytest.mark.skipif(
    format_sign_degree is None,
    reason="output_assembler module not implemented yet"
)


class TestFormatSignDegree:
    @needs_module
    def test_basic(self):
        assert format_sign_degree("天蝎", 13.5) == "天蝎 `13°30'`"

    @needs_module
    def test_zero_degrees(self):
        assert format_sign_degree("白羊", 0.0) == "白羊 `0°00'`"

    @needs_module
    def test_whole_degree(self):
        assert format_sign_degree("狮子", 5.0) == "狮子 `5°00'`"

    @needs_module
    def test_minutes_rounding(self):
        # 0.75° = 0°45'
        assert format_sign_degree("金牛", 10.75) == "金牛 `10°45'`"


class TestFormatOrb:
    @needs_module
    def test_basic(self):
        assert format_orb(4.3) == "`4.3°`"


class TestAssembleMarkdown:
    @needs_module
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

    @needs_module
    def test_output_is_valid_table_format(self, sample_planet_rows):
        # Use a single aspect so the aspect table renders
        aspects = [{"pair": "太阳 - 月亮", "aspect": "合", "orb": 4.3}]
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

    @needs_module
    def test_empty_aspects_shows_none(self, sample_planet_rows):
        meta = {"case_name": "测试", "extraction_method": "v0.1"}
        output = assemble_markdown(sample_planet_rows, [], meta)
        assert "无" in output or "暂无相位" in output
