"""Проверка кадров и запуск экспортированного ноутбуком артефакта."""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ROOT / "artifacts"
VERSION = os.getenv("CELLSCOPE_VERSION", "v2")
if VERSION not in {"v1", "v2"}:
    raise ValueError("CELLSCOPE_VERSION должна быть v1 или v2")
ART = BUNDLES / "v2" if VERSION == "v2" else BUNDLES
LIMIT = 10 * 1024**2
MAX_PIXELS = 16_000_000


class InputError(ValueError):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


def decode(data: bytes) -> np.ndarray:
    if len(data) > LIMIT:
        raise InputError("Файл больше 10 МБ.", 413)
    if not data:
        raise InputError("Пустой файл.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as im:
                if im.width * im.height > MAX_PIXELS or max(im.size) > 8192:
                    raise InputError("Снимок превышает 16 Мп или 8192 пикселя по стороне.", 413)
                if min(im.size) < 64:
                    raise InputError("Нужно минимум 64 пикселя по каждой стороне.")
                if getattr(im, "is_animated", False):
                    raise InputError("Выберите один кадр без анимации.")
                im = ImageOps.exif_transpose(im)
                if "A" in im.getbands() or "transparency" in im.info:
                    rgba = im.convert("RGBA")
                    bg = Image.new("RGB", im.size, "white")
                    bg.paste(rgba, mask=rgba.getchannel("A"))
                    im = bg
                return np.array(im.convert("RGB"))
    except InputError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InputError("Слишком большое разрешение.", 413) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, OverflowError) as exc:
        raise InputError("Не удалось прочитать снимок. Нужен корректный JPEG или PNG.", 415) from exc


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Engine:
    def __init__(self, root: Path = ART):
        self.info = json.loads((root / "model.json").read_text(encoding="utf-8"))
        bundle = root / "classifier.ts"
        if digest(bundle) != self.info["sha256"]:
            raise RuntimeError("Контрольная сумма модели отличается от манифеста.")
        if self.info["version"] == "v2":
            from . import preprocessing_v2 as prep
        else:
            from . import preprocessing as prep
        self.prep = prep
        if digest(Path(prep.__file__)) != self.info["preprocess_sha256"]:
            raise RuntimeError("Подготовка входа отличается от версии в ноутбуке.")
        torch.set_num_threads(max(1, min(8, int(os.getenv("CELL_THREADS", "4")))))
        self.model = torch.jit.load(str(bundle), map_location="cpu").eval()
        # Сверяем порядок выходов и подготовку входа с контрольным примером.
        sample = self.predict((root / "samples" / "0.jpg").read_bytes())
        if not np.allclose(sample["probabilities"], self.info["samples"][0]["expected"], atol=2e-4):
            raise RuntimeError("Не пройдена сверка контрольного прогноза.")

    @torch.inference_mode()
    def predict(self, data: bytes) -> dict:
        start = time.perf_counter()
        x = decode(data)
        h, w = x.shape[:2]
        left, top, side, signal = self.prep.locate(x)
        roi = self.info["view"] != "frame"
        if self.info["version"] == "v2":
            prepared = self.prep.pack(x)
            field_weight = float(prepared[0, 0, 6]) * self.info["cnn_weight"]
        else:
            prepared = self.prep.prepare(x, self.info["view"])
            field_weight = None
        # Для полных полей также измеряем прогноз без вклада CNN.
        # Оба прохода используют одинаковую вырезку. Первое решение остаётся основным.
        batch = torch.from_numpy(prepared[None])
        if field_weight:
            batch = batch.repeat(2, 1, 1, 1)
            batch[1, :, :, 6] = 0
        outputs = self.model(batch).numpy()
        probs = outputs[0]
        if not np.isfinite(probs).all() or not np.isclose(probs.sum(), 1.0, atol=1e-4):
            raise RuntimeError("Некорректный ответ модели.")
        best = int(probs.argmax())
        notes = []
        second = None
        if field_weight:
            auxiliary = int(outputs[1].argmax())
            second = self.info["classes"][auxiliary]
            if auxiliary != best and "MONOCYTE" in (second, self.info["classes"][best]):
                other = self.info["names"][auxiliary].lower()
                notes.append(f"Разногласие по моноциту. Отдельный прогноз DINOv2 — {other}. Проверьте снимок вручную.")
        if signal < 5:
            notes.append("Слабая фиолетовая окраска. Проверьте, видна ли клетка в кадре.")
        if probs[best] < .7:
            notes.append("Уверенность ниже 70%. Проверьте результат вручную.")
        return {
            "model": self.info["model"],
            "version": self.info["version"],
            "cnn_weight": field_weight,
            "dinov2_label": second,
            "width": w,
            "height": h,
            "crop": [left, top, side, side] if roi else None,
            "label": self.info["classes"][best],
            "name": self.info["names"][best],
            "index": best,
            "classes": self.info["classes"],
            "probabilities": probs.tolist(),
            "confidence": float(probs[best]),
            "warnings": notes,
            "elapsed_ms": round((time.perf_counter() - start) * 1_000, 1),
        }

