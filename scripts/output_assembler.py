"""Markdown output assembler for chart-extract.

Produces zx-calc-benming compatible Markdown from extracted planet
positions and computed aspects. Only includes sections that
zx-phase-hook actually consumes: §1, §2, §4, §7.
"""

import math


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
