"""Cellscope. Запуск из корня проекта командой python -m streamlit run streamlit_app.py."""

from html import escape

import streamlit as st
from PIL import Image

from service.engine import ART, InputError, decode
from service.streamlit_runtime import START_SAMPLE, runtime
from service.streamlit_ui import (
    LOGO,
    STYLE,
    MAX_BATCH,
    MAX_HISTORY,
    SESSION_LIMIT,
    analyze,
    export_csv,
    percent,
    photo,
    properties,
    remember,
    result_html,
    uri,
    svg_icon,
)

st.set_page_config(
    page_title="Cellscope · Классификация клеток крови",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
state = st.session_state
st.html(STYLE)


@st.cache_resource(show_spinner="Загружаем модель и проверяем контрольный снимок…")
def load_model():
    return runtime()


@st.cache_data(show_spinner=False)
def samples_css(_model, paths):
    rules = []
    for idx, path in enumerate(paths):
        if not path.is_file():
            continue
        img = decode(path.read_bytes())
        x, y, side, _ = _model.prep.locate(img)
        thumb = uri(Image.fromarray(img[y : y + side, x : x + side]), 112)
        rules.append(f'.st-key-example{idx} button::before {{background-image:url("{thumb}")}}')
    return "<style>" + "".join(rules) + "</style>"


def show_samples(model):
    paths = [ART / "samples" / f"{s['id']}.jpg" for s in model.info["samples"]]
    st.html(samples_css(model, paths))
    st.html(
        '<div class="gallery-label"><h3>Примеры снимков</h3><span>Blood Cell Images · Kaggle</span></div>'
    )
    with st.container(horizontal=True, key="choices", gap="small"):
        for i, name in enumerate(names):
            st.button(
                name,
                key=f"example{i}",
                on_click=choose,
                args=(i,),
                disabled=not paths[i].is_file(),
                width="stretch",
                type="primary" if current and current.sample == i else "secondary",
            )


def select_item(uid):
    state.active = uid
    state.page = "Анализ"


def choose(i):
    state.pending = i
    state.page = "Анализ"


def save(items):
    state.records = remember(state.records, items)
    select_item(items[0].uid)


def page(name):
    state.page = name


def clear():
    state.records = []
    state.active = None
    state.pending = None


@st.dialog("Загрузить снимки", width="medium")
def upload():
    st.write(
        "Выберите микроснимки с одним лейкоцитом на каждом. Удалите персональные данные перед загрузкой."
    )
    files = st.file_uploader(
        "Снимки мазка крови",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key=f"upload_{state.upload_id}",
        label_visibility="collapsed",
    )
    st.caption(
        "JPEG или PNG до 10 МБ · До 8 файлов и 32 МБ за один раз · От 64 пикселей по каждой стороне"
    )
    if len(files) > MAX_BATCH or sum(f.size for f in files) > SESSION_LIMIT:
        st.error("Уменьшите число файлов или их общий объём.")
        return
    if st.button(
        "Анализировать",
        type="primary",
        icon=":material/biotech:",
        key="submit_upload",
        disabled=not files,
        width="stretch",
    ):
        records = []
        errors = []
        with st.spinner("Распознаём клетки…"):
            for number, f in enumerate(files, start=1):
                try:
                    records.append(analyze(engine, f.getvalue(), f.name))
                except InputError as exc:
                    errors.append(f"Файл № {number}. {exc}")
                except (RuntimeError, OSError):
                    errors.append(f"Файл № {number}. Ошибка при выполнении модели.")
        if records:
            save(records)
            state.feedback = (len(records), errors)
            st.rerun()
        for message in errors:
            st.error(escape(message))


@st.dialog("Просмотр снимка", width="large")
def inspect_image(item, marked):
    st.html(photo(item, marked, large=True))
    st.caption(
        "Белая рамка отмечает область, выбранную для анализа."
        if marked
        else "Исходная геометрия кадра."
    )


@st.dialog("Как модель видит снимок", width="medium")
def inputs(item):
    r = item.result
    x = decode(item.raw)
    images = []
    if r["version"] == "v2":
        packed = engine.prep.pack(x)
        images = [("DINOv2-S", packed[:, :, :3])]
        if r["cnn_weight"]:
            images.append(("CNN", packed[:, :, 3:6]))
        else:
            st.write(
                "Кадр близок к квадратному. Используется центральная вырезка и только DINOv2-S."
            )
    else:
        images = [("CNN", engine.prep.prepare(x, engine.info["view"]))]
    if r["crop"]:
        a, b, w, h = r["crop"]
        st.write(
            f"Рамка показывает границы фрагмента размером {w} × {h} пикселей, выбранного для анализа."
        )
        images.insert(0, ("Вырезка", x[b : b + h, a : a + w]))
    for col, (label, img) in zip(st.columns(len(images)), images):
        col.image(img, caption=f"{label} · {img.shape[1]} × {img.shape[0]}", width="stretch")
    if r["cnn_weight"]:
        aux = names[r["classes"].index(r["dinov2_label"])]
        st.write(
            f"Для прямоугольного поля объединяются два прогноза. Вес CNN составляет {r['cnn_weight']:.0%}, вес DINOv2-S — {1-r['cnn_weight']:.0%}."
        )
        st.caption(
            f"Отдельный прогноз DINOv2-S — {aux.lower()}. Итоговый прогноз — {r['name'].lower()}."
        )
    st.caption(
        "Для каждой ветви показан фрагмент после подготовки изображения. Уверенность модели зависит в том числе от окраски и резкости."
    )


@st.dialog("Очистить журнал?")
def confirm_clear():
    st.write(
        "Из текущего сеанса будут убраны снимки и результаты. Файлы на компьютере останутся без изменений."
    )
    if st.button("Очистить журнал", key="confirm_clear", type="primary", width="stretch"):
        clear()
        st.rerun()


def heading(title, description, action=True):
    with st.container(horizontal=True, vertical_alignment="center", key="intro", gap="medium"):
        st.html(f'<div class="intro-text"><h1>{title}</h1><p>{description}</p></div>')
        if action and st.button(
            "Загрузить снимок", type="primary", icon=":material/upload:", key="upload"
        ):
            state.upload_id += 1
            upload()


def topbar():
    with st.container(key="topbar", horizontal=True, vertical_alignment="center", gap="small"):
        mark = svg_icon(LOGO.read_text("utf8"), "logo")
        st.html(f'<div class="brand">{mark}Cellscope</div>', width="content")
        with st.container(key="pages", horizontal=True, width="content", gap="small"):
            for name, icon in [
                ("Анализ", "biotech"),
                ("Журнал", "history"),
                ("О модели", "query_stats"),
            ]:
                st.button(
                    name,
                    icon=f":material/{icon}:",
                    type="primary" if state.page == name else "tertiary",
                    on_click=page,
                    args=(name,),
                    key=f"nav_{icon}",
                )
        st.html('<div class="online"><i></i>Модель готова</div>', width="content")


def analysis():
    heading(
        "Классификация клеток крови",
        "Загрузите микроснимок с одним лейкоцитом или выберите пример из Kaggle.",
    )
    if "feedback" in state:
        count, errors = state.pop("feedback")
        if count > 1:
            st.info(f"Обработано снимков — {count}. Все результаты доступны в журнале.")
        for msg in errors:
            st.error(escape(msg))
    if current is None:
        with st.container(key="start_here", border=True):
            st.info("Выберите пример или загрузите снимок, чтобы получить прогноз.")
            show_samples(engine)
        return
    r = current.result
    with st.container(key="workspace"):
        left, right = st.columns([1.48, 1], gap="medium")
        with left, st.container(key="viewer", border=True, gap=None):
            with st.container(
                key="viewtools", horizontal=True, vertical_alignment="center", gap="small"
            ):
                safe_name = escape(current.filename)
                image_icon = svg_icon(
                    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#7a8199" stroke-width="1.7"><rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="9" cy="9" r="1.6"/><path d="m4 18 5-5 3 3 4-5 5 6"/></svg>',
                    "image-icon",
                )
                st.html(
                    f'<div class="filename" title="{safe_name}">{image_icon}<b>{safe_name}</b></div>'
                )
                marked = st.toggle("Область модели", key="roi", value=True, disabled=not r["crop"])
                if st.button(
                    "Увеличить",
                    key="expand",
                    icon=":material/open_in_full:",
                    type="tertiary",
                    help="Открыть крупный снимок",
                ):
                    inspect_image(current, marked)
            st.html(photo(current, marked))
            show_samples(engine)
        with right, st.container(key="result", border=True, gap=None):
            st.html(result_html(current, names))
            if current.sample is not None and current.sample != r["index"]:
                st.warning(f"В Kaggle этот снимок подписан как «{names[current.sample]}».")
            for note in r["warnings"]:
                st.warning(note)
            st.html(properties(r))
            with st.container(key="actions", horizontal=True, gap="small"):
                if st.button(
                    "Вход модели", icon=":material/tune:", width="stretch", key="input_details"
                ):
                    inputs(current)
                st.download_button(
                    "Скачать CSV",
                    export_csv([current], names),
                    "cellscope.csv",
                    "text/csv",
                    icon=":material/download:",
                    width="stretch",
                    on_click="ignore",
                    key="csv",
                )


def journal():
    heading(
        "Журнал анализа",
        "Результаты текущего сеанса. Повторная загрузка одинакового снимка обновляет его запись.",
    )
    data = state.records
    if not data:
        st.info("Журнал пуст. Загрузите снимок или выберите пример на странице анализа.")
        st.button("Перейти к анализу", on_click=page, args=("Анализ",), key="back")
        return
    with st.container(key="log", border=True):
        with st.container(horizontal=True, vertical_alignment="center", key="logtools"):
            st.html(f"<h2>Снимки · {len(data)}</h2>")
            st.download_button(
                "Скачать журнал",
                export_csv(data, names),
                "cellscope-journal.csv",
                "text/csv",
                icon=":material/download:",
                on_click="ignore",
            )
            if st.button("Очистить", icon=":material/delete_outline:", key="clear_log"):
                confirm_clear()
        for item in data:
            res = item.result
            preview = uri(Image.fromarray(decode(item.raw)), 128)
            source = "Загрузка" if item.sample is None else "Kaggle · " + names[item.sample]
            with st.container(
                horizontal=True, vertical_alignment="center", key=f"entry_{item.uid}"
            ):
                st.html(
                    f"""<div class="entry"><img alt="" src="{preview}"><div><b>{escape(item.filename)}</b>
                        <small>{source}</small></div><span>{escape(res["name"])}</span><b>{percent(res["confidence"])}</b></div>"""
                )
                st.button("Открыть", key=f"open_{item.uid}", on_click=select_item, args=(item.uid,))
        st.caption(
            f"В журнале хранится до {MAX_HISTORY} последних уникальных снимков, суммарно до 32 МБ. При превышении лимита удаляются самые ранние записи."
        )


def about():
    info = engine.info
    m = info["metrics"]
    heading(
        "О модели", "Метрики на отложенных снимках и порядок обработки входного изображения.", False
    )
    with st.container(key="about", border=True):
        st.subheader(info["model"])
        if info["version"] == "v2":
            st.write(
                "Для полного поля зрения объединяются прогнозы DINOv2-S и свёрточной сети. Для почти квадратной вырезки используется только DINOv2-S. В обоих случаях фрагмент масштабируется до 168 × 168 пикселей."
            )
            st.write(
                "Вариант выбран по кросс-валидации с учётом Macro-F1, распознавания моноцитов и устойчивости к изменению цвета."
            )
        else:
            st.write(
                "В этой версии прогноз дают пять свёрточных сетей SmallCNN. Размер входного фрагмента — 160 × 160 пикселей."
            )
        figures = st.columns(3)
        figures[0].metric("Kaggle · Accuracy", percent(m["accuracy"]))
        figures[1].metric("Kaggle · Macro-F1", f"{m['macro_f1']:.3f}".replace(".", ","))
        figures[2].metric(
            "Верных прогнозов", f"{round(info['n_test']*m['accuracy'])} из {info['n_test']}"
        )
        if info.get("comparison"):
            rows = [row for row in info["comparison"] if row["model"] == info["version"]]
            st.dataframe(
                [
                    {
                        "Коллекция": row["source"].replace("Raabin", "Raabin-WBC"),
                        "Снимков": row["n"],
                        "Accuracy": percent(row["accuracy"]),
                        "Macro-F1": round(row["macro_f1"], 3),
                        "Моноциты": f"{row['mono_tp']} из {row['mono_n']}",
                        "Ложных моноцитов": row["mono_fp"],
                    }
                    for row in rows
                ],
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Обучение включало другие снимки из всех трёх коллекций. В тесте Kaggle всего четыре моноцита. Один пропуск изменяет оценку полноты на 25 процентных пунктов."
            )
        st.markdown("**Ограничения**")
        st.write(
            "Модель выбирает один из четырёх типов лейкоцитов даже на неподходящем кадре. Она не подсчитывает клетки и не определяет заболевания. Проверьте область модели, если в поле зрения несколько клеток."
        )
        st.markdown(
            "[Blood Cell Images на Kaggle](https://www.kaggle.com/datasets/paultimothymooney/blood-cells) · [PBC](https://data.mendeley.com/datasets/snkd93bnjr/1) · [Raabin-WBC](https://doi.org/10.1038/s41598-021-04426-x)"
        )


try:
    engine, initial = load_model()
except (OSError, ValueError, RuntimeError, KeyError):
    st.error(
        "Не удалось загрузить модель. Проверьте комплект файлов в artifacts и контрольные суммы в model.json."
    )
    st.stop()

names = engine.info["names"]
if "records" not in state:
    state.update(records=[], page="Анализ", active=None, pending=START_SAMPLE, upload_id=0)

if state.pending is not None:
    idx = state.pending
    state.pending = None
    meta = engine.info["samples"][idx]
    cached = next((item for item in state.records if item.sample == idx), None)
    if idx == START_SAMPLE:
        cached = initial
    try:
        save(
            [
                cached
                or analyze(
                    engine,
                    (ART / "samples" / f"{idx}.jpg").read_bytes(),
                    f"BloodImage_{meta['source']:05d}.jpg",
                    idx,
                )
            ]
        )
    except (InputError, OSError, RuntimeError):
        st.error("Не удалось открыть встроенный пример. Проверьте файлы в папке samples.")
        state.active = None

current = next((item for item in state.records if item.uid == state.active), None)
topbar()
{"Анализ": analysis, "Журнал": journal, "О модели": about}[state.page]()
st.html(
    '<div class="disclaimer">Учебный проект · Результат классификации не является медицинским заключением.</div>'
)
