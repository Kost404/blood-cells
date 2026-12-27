"""Проверка пользовательских сценариев Streamlit и сверка с экспортом ноутбука."""

import csv
import io
import json
from pathlib import Path
import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from service.engine import ART, Engine, InputError
from service.streamlit_ui import analyze, export_csv, remember, MAX_HISTORY, result_html

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"
META = json.loads((ART / "model.json").read_text("utf-8"))


def test_streamlit_examples_and_navigation():
    demo = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not demo.exception
    for i, example in enumerate(META["samples"]):
        demo.button(key=f"example{i}").click().run()
        assert not demo.exception
        current = demo.session_state["records"][0]
        assert current.sample == i
        assert np.allclose(current.result["probabilities"], example["expected"], atol=2e-4)
        assert len(current.result["probabilities"]) == 4
        html = result_html(current, META["names"])
        assert current.result["name"] in html
        assert html.count('class="track"') == 4
        if current.result["label"] != example["label"]:
            assert "Расхождение" in html
            assert META["names"][i] in demo.warning[0].value
    assert len(demo.session_state["records"]) == 4
    demo.toggle(key="roi").set_value(False).run()
    assert not demo.toggle(key="roi").value
    assert not demo.exception
    demo.button(key="nav_history").click().run()
    assert not demo.exception and demo.session_state["page"] == "Журнал"
    entry = demo.session_state["records"][-1]
    demo.button(key=f"open_{entry.uid}").click().run()
    assert not demo.exception and demo.session_state["active"] == entry.uid
    demo.button(key="nav_query_stats").click().run()
    assert not demo.exception and len(demo.metric) == 3
    if META["version"] == "v2":
        assert len(demo.dataframe[0].value) == 3


def test_upload_csv_and_history():
    engine = Engine()
    jpg = (ART / "samples" / "2.jpg").read_bytes()
    uploaded = analyze(engine, jpg, "=1+1.jpg")
    assert uploaded.sample is None
    assert "разметкой" not in result_html(uploaded, META["names"])
    assert np.allclose(uploaded.result["probabilities"], META["samples"][2]["expected"], atol=2e-4)
    with pytest.raises(InputError):
        analyze(engine, b"not-a-jpeg", "wrong.jpg")
    sample = analyze(engine, jpg, "BloodImage_00083.jpg", 2)
    current = remember([sample], [uploaded, uploaded])
    assert len(current) == 2
    data = export_csv(current, META["names"]).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(data), delimiter=";"))
    assert rows[0]["Файл"] == "'=1+1.jpg" and not rows[0]["Разметка"]
    assert rows[1]["Разметка"] == "Моноцит" and rows[0]["Прогноз"] == uploaded.result["name"]
    assert (
        abs(sum(float(rows[0][n + ", %"].replace(",", ".")) for n in META["names"]) - 100) < 0.001
    )
    from dataclasses import replace

    assert len(remember([replace(uploaded, uid=str(i)) for i in range(20)], [])) == MAX_HISTORY
