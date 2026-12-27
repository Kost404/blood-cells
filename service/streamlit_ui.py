"""Данные сеанса и представление прогнозов Cellscope. Модель загружается в streamlit_app."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import math
from dataclasses import dataclass
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw
from .engine import Engine, InputError, LIMIT, decode

MAX_BATCH = 8
MAX_HISTORY = 12
SESSION_LIMIT = 32 * 1024**2
STYLE = Path(__file__).with_name("streamlit.css")
LOGO = STYLE.parent / "static" / "mark.svg"


@dataclass
class Analysis:
    uid: str
    filename: str
    raw: bytes
    result: dict
    sample: int | None = None


def analyze(engine: Engine, data: bytes, name: str, sample: int | None = None) -> Analysis:
    if len(data) > LIMIT:
        raise InputError("Снимок превышает 10 МБ.", 413)
    # Исходную метку показываем только для примеров из поставки.
    source = "upload" if sample is None else f"sample{sample}"
    key = hashlib.sha256(data).hexdigest()
    name = name.replace("\\", "/").split("/")[-1].strip()
    clean = "".join(ch for ch in name if ch.isprintable())[:180] or "Снимок"
    return Analysis(f"{source}_{key}", clean, data, engine.predict(data), sample)


def remember(items: list[Analysis], new: list[Analysis]) -> list[Analysis]:
    """Сохраняем порядок файлов. Самые старые результаты вытесняются первыми."""
    unique = {}
    size = 0
    for item in new + items:
        if item.uid in unique:
            continue
        if len(unique) >= MAX_HISTORY or size + len(item.raw) > SESSION_LIMIT:
            break
        unique[item.uid] = item
        size += len(item.raw)
    return list(unique.values())


def percent(x: float, digits: int = 2) -> str:
    if 0 < x * 100 < 10**-digits:
        return "&lt; " + f"{10**-digits:.{digits}f}".replace(".", ",") + " %"
    if x < 1 and round(100 * x, digits) == 100:
        digits = 2
        if round(100 * x, digits) == 100:
            return "&gt; 99,99 %"
    return f"{100*x:.{digits}f}".replace(".", ",") + " %"


def export_csv(items: list[Analysis], names: list[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter=";")
    writer.writerow(
        [
            "Файл",
            "Источник",
            "Разметка",
            "Прогноз",
            "Уверенность, %",
            *[n + ", %" for n in names],
            "Ширина",
            "Высота",
            "Модель",
            "Версия",
            "Время, мс",
            "Предупреждения",
        ]
    )
    for item in items:
        row = item.result
        name = item.filename
        if name.lstrip().startswith(("=", "+", "-", "@")):
            name = "'" + name

        def number(value):
            return f"{value:.6f}".replace(".", ",")

        writer.writerow(
            [
                name,
                "Kaggle" if item.sample is not None else "Загрузка",
                names[item.sample] if item.sample is not None else "",
                row["name"],
                number(row["confidence"] * 100),
                *[number(p * 100) for p in row["probabilities"]],
                row["width"],
                row["height"],
                row["model"],
                row["version"],
                str(row["elapsed_ms"]).replace(".", ","),
                " ".join(row["warnings"]),
            ]
        )
    return stream.getvalue().encode("utf-8-sig")


def uri(image: Image.Image, size=1280) -> str:
    image = image.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=93, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def photo(item: Analysis, marked: bool, large=False) -> str:
    row = item.result
    image = Image.fromarray(decode(item.raw))
    image.thumbnail((2100, 2100) if large else (1280, 1280))
    if marked and row["crop"]:
        x, y, w, h = row["crop"]
        sx, sy = image.width / row["width"], image.height / row["height"]
        x0, y0 = round(x * sx), round(y * sy)
        x1, y1 = round((x + w) * sx) - 1, round((y + h) * sy) - 1
        draw = ImageDraw.Draw(image, "RGBA")
        lw = max(1, round(min(image.size) / 260))
        arm = max(5, round((x1 - x0) * 0.086))
        draw.rectangle((x0, y0, x1, y1), outline=(255, 255, 255, 178), width=max(1, lw // 2))
        for a, dx in [(x0, 1), (x1, -1)]:
            for b, dy in [(y0, 1), (y1, -1)]:
                points = [(a + dx * arm, b), (a, b), (a, b + dy * arm)]
                draw.line(points, fill=(60, 30, 122, 130), width=lw * 3)
                draw.line(points, fill="white", width=lw * 2)
    src = uri(image, 2100 if large else 1280)
    dims = f'{row["width"]} × {row["height"]}'
    desc = "Снимок с отмеченной областью модели" if marked and row["crop"] else "Исходный снимок"
    return f'<div class="photo {"magnified" if large else ""}" style="--back:url({src})"><img src="{src}" alt="{desc}"><span>{dims} px</span></div>'


def svg_icon(svg: str, css_class: str) -> str:
    # st.html удаляет встроенные элементы svg. Все пиктограммы заданы локально.
    encoded = base64.b64encode(svg.encode("utf8")).decode("ascii")
    return f'<img class="{css_class}" alt="" src="data:image/svg+xml;base64,{encoded}">'


def cell_svg(idx: int) -> str:
    # Схематичные значки классов. Форма ядра различается у четырёх пиктограмм.
    nuclei = [
        "M41 43C27 20 9 52 26 67Q36 76 45 59L55 55C61 74 86 66 78 43C70 24 53 31 53 48Z",
        "M20 53C18 34 36 16 57 21C83 26 84 51 72 62C68 68 71 76 55 79C31 82 22 67 20 53Z",
        "M73 32C51 8 15 31 22 59C26 77 53 86 65 73C74 61 44 63 46 49C49 37 63 57 73 48Q80 42 73 32Z",
        "M27 61C11 53 23 25 39 30Q48 31 47 42L53 43C57 13 82 29 79 46Q77 59 63 56L61 60C80 66 62 88 47 78Q36 73 39 61Z",
    ]
    colors = ["#ffd5c6", "#d5ddff", "#e3d9ff", "#e1d5ff"]
    dots = "".join(
        f'<circle cx="{50+math.cos(i*2.4)*math.sqrt(i)*5.45:.1f}" cy="{50+math.sin(i*2.4)*math.sqrt(i)*5.45:.1f}" r="{.8+i%3*.36}"/>'
        for i in range(1, 61)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
    <path fill="{colors[idx]}" stroke="#ac92e5" stroke-width="1.3" d="M50 4C75 4 93 23 95 46C98 74 78 97 49 95C23 96 5 77 5 51C3 24 25 3 50 4Z"/>
    <g fill="{'#cf764f' if idx==0 else '#8458ce'}" opacity=".52">{dots}</g>
    <path fill="#7550cc" stroke="#5433af" stroke-width="1.6" d="{nuclei[idx]}"/>
    <path d="M15 33Q24 13 45 11" fill="none" stroke="#fff" opacity=".75" stroke-width="4" stroke-linecap="round"/></svg>"""
    return svg_icon(svg, "cell-art")


def result_html(item: Analysis, names: list[str]) -> str:
    r = item.result
    p = r["probabilities"]
    ranking = sorted(range(len(p)), key=lambda i: -p[i])
    pred = r["index"]
    bars = "".join(
        f"""<div class="prob {'highest' if i==pred else ''}">
        <div><span>{escape(names[i])}</span><b>{percent(p[i])}</b></div>
        <div class="track"><span style="width:{min(100,max(0,p[i]*100)):.6f}%"></span></div></div>"""
        for i in ranking
    )
    badge = ""
    if item.sample is not None:
        if pred == item.sample:
            badge = '<span class="match">✓ &nbsp;Совпадает с разметкой</span>'
        else:
            badge = '<span class="mismatch">Расхождение</span>'
    return f"""<div class="result-head"><h2>Результат анализа</h2>{badge}</div>
    <div class="prediction">{cell_svg(pred)}
        <div class="predicted"><small>Прогноз модели</small><strong>{escape(names[pred])}</strong></div>
        <div class="confidence">{percent(p[pred])}</div>
    </div>
    <h3 class="chart-title">Вероятности классов</h3>
    <div class="probabilities">{bars}</div>"""


def properties(r):
    return f"""<div class="spec">
    <div><span>Модель</span><b>{escape(r["model"])}</b></div>
    <div><span>Время анализа</span><b>{str(r["elapsed_ms"]).replace(".",",")} мс</b></div>
    </div>"""
