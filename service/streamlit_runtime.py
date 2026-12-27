"""Один экземпляр модели на процесс и готовый ответ для стартового примера."""
from functools import lru_cache

from .engine import ART, Engine
from .streamlit_ui import Analysis, analyze

START_SAMPLE = 3


@lru_cache(maxsize=1)
def runtime() -> tuple[Engine, Analysis]:
    engine = Engine()
    sample = engine.info["samples"][START_SAMPLE]
    item = analyze(
        engine,
        (ART / "samples" / f"{START_SAMPLE}.jpg").read_bytes(),
        f"BloodImage_{sample['source']:05d}.jpg",
        START_SAMPLE,
    )
    if item.result["label"] != sample["label"]:
        raise RuntimeError("Прогноз для демонстрационного снимка не соответствует разметке.")
    return engine, item
