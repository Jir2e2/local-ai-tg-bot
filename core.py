"""Shared logic for the Telegram bot: config, llama-server client, documents, helpers."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4
from typing import Any

import aiohttp
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image
import fitz
import pytesseract
from pypdf import PdfReader

try:
    from winrt.windows.globalization import Language
    from winrt.windows.graphics.imaging import BitmapDecoder
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream

    WINDOWS_OCR_AVAILABLE = True
except Exception:
    WINDOWS_OCR_AVAILABLE = False

log = logging.getLogger("bot")

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"

LLAMA_URL = "http://127.0.0.1:8080"
CHAT_URL = f"{LLAMA_URL}/v1/chat/completions"
MODELS_URL = f"{LLAMA_URL}/v1/models"
TOKENIZE_URL = f"{LLAMA_URL}/tokenize"
MODEL_NAME = "qwen4-35b-a3b"

CONTEXT_WINDOW = 8192
OUTPUT_RESERVE = 200
HINT_RESERVE = 120
MAX_OUTPUT_CAP = 2500
HARD_INPUT_LIMIT = 6500
WARN_INPUT_LIMIT = 2000
SYS_PROMPT_LIMIT = 800

TEXT_EXTENSIONS = {".txt", ".py", ".md", ".csv", ".json"}
DOC_EXTENSIONS = {".pdf", ".docx"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | DOC_EXTENSIONS | IMAGE_EXTENSIONS

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_OCR_PAGES = 15
MAX_IMAGE_PIXELS = 20_000_000
TESSERACT_MISSING = (
    "Распознавание сканов недоступно: не найден Tesseract. "
    "Попроси владельца установить его."
)

LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = 8080
SERVER_DOWN_CACHE_SECONDS = 1.0
_server_down_until = 0.0

DEFAULT_GLOBAL_PROMPT = (
    "Ты — умный, прямой и полезный ИИ-ассистент без лишней цензуры и занудства. "
    "Отвечай на том же языке, на котором к тебе обратились (по умолчанию — на русском; "
    "если написали на английском или попросили ответ на английском — пиши на чистом английском). "
    "Никогда не используй китайские иероглифы. Пиши по делу, без длинных вступлений, воды и нравоучений. "
    "Ты работаешь локально без доступа в интернет и не помнишь прошлые сообщения, поэтому опирайся "
    "только на свои знания и присланный прямо сейчас текст. Если не знаешь точного ответа — честно "
    "скажи об этом, не выдумывай факты."
)

DEFAULT_PARAMS: dict[str, Any] = {
    "temperature": 0.7,
    "min_p": 0.05,
    "top_p": 0.95,
    "top_k": 40,
    "repeat_penalty": 1.12,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "max_tokens": 1500,
    "seed": -1,
}

ALIASES = {
    "temp": "temperature",
    "temperature": "temperature",
    "min_p": "min_p",
    "minp": "min_p",
    "top_p": "top_p",
    "topp": "top_p",
    "top_k": "top_k",
    "topk": "top_k",
    "rep": "repeat_penalty",
    "repeat": "repeat_penalty",
    "repeat_penalty": "repeat_penalty",
    "presence": "presence_penalty",
    "presence_penalty": "presence_penalty",
    "freq": "frequency_penalty",
    "frequency": "frequency_penalty",
    "frequency_penalty": "frequency_penalty",
    "max": "max_tokens",
    "max_tokens": "max_tokens",
    "maxtokens": "max_tokens",
    "seed": "seed",
}

INT_PARAMS = {"top_k", "max_tokens", "seed"}


def load_config() -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    try:
        if CONFIG_PATH.exists():
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict):
                cfg = {}
    except Exception:
        log.exception("Could not read config.json, using defaults")
        cfg = {}
    cfg.setdefault("global_prompt", DEFAULT_GLOBAL_PROMPT)
    cfg.setdefault("users", {})
    cfg.setdefault("monthly_users", {})
    if not isinstance(cfg["users"], dict):
        cfg["users"] = {}
    if not isinstance(cfg["monthly_users"], dict):
        cfg["monthly_users"] = {}
    return cfg


def save_config(cfg: dict[str, Any]) -> None:
    tmp = CONFIG_PATH.with_name(f"{CONFIG_PATH.name}.{os.getpid()}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(CONFIG_PATH)


def user_record(cfg: dict[str, Any], user_id: int) -> dict[str, Any]:
    key = str(user_id)
    rec = cfg["users"].setdefault(key, {})
    if not isinstance(rec, dict):
        rec = {}
        cfg["users"][key] = rec
    return rec


def current_month_key() -> str:
    return datetime.now().strftime("%Y-%m")


def track_user_month(cfg: dict[str, Any], user_id: int) -> None:
    key = current_month_key()
    previous = (datetime.now().replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    for old in list(cfg["monthly_users"]):
        if old not in (key, previous):
            cfg["monthly_users"].pop(old, None)
    ids = cfg["monthly_users"].setdefault(key, [])
    if user_id not in ids:
        ids.append(user_id)


def monthly_users_count(cfg: dict[str, Any]) -> int:
    return len(cfg.get("monthly_users", {}).get(current_month_key(), []))


def get_global_prompt(cfg: dict[str, Any]) -> str:
    return str(cfg.get("global_prompt") or DEFAULT_GLOBAL_PROMPT)


def get_sys_prompt(cfg: dict[str, Any], user_id: int) -> str:
    rec = user_record(cfg, user_id)
    return str(rec.get("sys_prompt") or get_global_prompt(cfg))


def get_params(cfg: dict[str, Any], user_id: int) -> dict[str, Any]:
    rec = user_record(cfg, user_id)
    params = dict(DEFAULT_PARAMS)
    saved = rec.get("params")
    if isinstance(saved, dict):
        for key in DEFAULT_PARAMS:
            if key in saved:
                params[key] = saved[key]
    return params


async def is_server_up(session: aiohttp.ClientSession) -> bool:
    global _server_down_until
    started = time.monotonic()
    now = started
    if now < _server_down_until:
        log.debug(
            "llama-server cached offline for %.2fs", _server_down_until - now
        )
        return False

    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(LLAMA_HOST, LLAMA_PORT), timeout=0.5
        )
        writer.close()
        await writer.wait_closed()
    except Exception as exc:
        _server_down_until = now + SERVER_DOWN_CACHE_SECONDS
        log.info(
            "llama-server TCP check failed in %.3fs: %s",
            time.monotonic() - started,
            type(exc).__name__,
        )
        return False

    ok = False
    try:
        async with session.get(
            MODELS_URL, timeout=aiohttp.ClientTimeout(total=1)
        ) as resp:
            ok = resp.status == 200
    except (aiohttp.ClientError, TimeoutError) as exc:
        log.info("llama-server /v1/models failed: %s", exc)

    if not ok:
        _server_down_until = now + SERVER_DOWN_CACHE_SECONDS
    log.info(
        "llama-server check took %.3fs, up=%s", time.monotonic() - started, ok
    )
    return ok


async def count_tokens(session: aiohttp.ClientSession, text: str) -> int | None:
    """Exact token count from llama-server, or None when the server is offline."""
    try:
        async with session.post(
            TOKENIZE_URL,
            json={"content": text},
            timeout=aiohttp.ClientTimeout(total=15),
        ) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
        if isinstance(data, dict):
            if isinstance(data.get("count"), int):
                return data["count"]
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
        return None
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        log.debug("tokenize failed: %s", exc)
        return None


def estimate_tokens(text: str) -> int:
    """Fallback counter while llama-server is offline (~3.5 chars per token)."""
    return max(1, math.ceil(len(text) / 3.5))


async def complete(session: aiohttp.ClientSession, payload: dict[str, Any]) -> dict[str, Any]:
    async with session.post(
        CHAT_URL,
        json=payload,
        timeout=aiohttp.ClientTimeout(total=2400),
    ) as resp:
        if resp.status != 200:
            body = await resp.text()
            raise RuntimeError(f"llama-server HTTP {resp.status}: {body[:300]}")
        data = await resp.json()
    if not isinstance(data, dict):
        raise RuntimeError("Unexpected response from llama-server")
    return data


def build_system_prompt(base: str, free_tokens: int, max_tokens: int) -> str:
    hint = (
        "\n\n[ПРАВИЛО ОБЯЗАТЕЛЬНОГО ЗАВЕРШЕНИЯ: лимит ответа ровно "
        f"{max_tokens} токенов, свободно примерно {max(free_tokens, 0)}. "
        "Спланируй текст заранее и уложись в лимит. Обязательно логически заверши мысль, "
        "не обрывай на полуслове. Если видишь, что не укладываешься, сразу пиши короче. "
        "Никаких приписок про лимит длины не добавляй.]"
    )
    return base + hint


def build_payload(
    system: str,
    user_text: str,
    params: dict[str, Any],
    max_tokens: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for key in DEFAULT_PARAMS:
        if key == "max_tokens":
            continue
        value = params.get(key, DEFAULT_PARAMS[key])
        if key == "seed" and int(value) == -1:
            continue
        payload[key] = value
    return payload


def parse_completion(data: dict[str, Any]) -> tuple[str, str]:
    try:
        choice = data["choices"][0]
        text = str(choice["message"]["content"] or "")
        finish = str(choice.get("finish_reason") or "")
        return text.strip(), finish
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Bad completion payload") from exc


def decode_text(raw: bytes) -> str:
    for encoding in ("utf-8", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def iter_docx_blocks(document: Document):
    # python-docx 1.x has iter_inner_content; 0.8 only exposes paragraphs and tables.
    if hasattr(document, "iter_inner_content"):
        yield from document.iter_inner_content()
        return
    for child in document.element.body.iterchildren():
        if child.tag.endswith("}p"):
            yield Paragraph(child, document)
        elif child.tag.endswith("}tbl"):
            yield Table(child, document)


_tesseract_checked = False
_ocr_language: str | None = None


def tesseract_ready() -> bool:
    global _tesseract_checked, _ocr_language
    if not _tesseract_checked:
        try:
            languages = pytesseract.get_languages(config="")
            _ocr_language = "rus+eng" if "rus" in languages else "eng"
        except Exception:
            _ocr_language = None
        _tesseract_checked = True
    return _ocr_language is not None


def ocr_ready() -> bool:
    return WINDOWS_OCR_AVAILABLE or tesseract_ready()


def _shrink(image: Image.Image) -> Image.Image:
    if image.width * image.height > MAX_IMAGE_PIXELS:
        scale = (MAX_IMAGE_PIXELS / (image.width * image.height)) ** 0.5
        image = image.resize(
            (int(image.width * scale), int(image.height * scale))
        )
    return image


async def windows_ocr_image(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    stream = InMemoryRandomAccessStream()
    writer = DataWriter(stream)
    writer.write_bytes(buffer.getvalue())
    await writer.store_async()
    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()
    engine = OcrEngine.try_create_from_language(
        Language("ru-RU")
    ) or OcrEngine.try_create_default()
    if engine is None:
        raise RuntimeError("No Windows OCR engine available")
    result = await engine.recognize_async(bitmap)
    return "\n".join(line.text for line in result.lines)


async def ocr_image(image: Image.Image) -> str:
    image = _shrink(image)
    if WINDOWS_OCR_AVAILABLE:
        return await windows_ocr_image(image)
    return await asyncio.to_thread(
        pytesseract.image_to_string, image, lang=_ocr_language or "eng"
    )


async def ocr_pdf(raw: bytes) -> str:
    document = fitz.open(stream=raw, filetype="pdf")
    parts: list[str] = []
    try:
        for page in list(document)[:MAX_OCR_PAGES]:
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
            image = Image.frombytes(
                "RGB", (pixmap.width, pixmap.height), pixmap.samples
            )
            parts.append(await ocr_image(image))
    finally:
        document.close()
    return "\n".join(parts).strip()


async def extract_document(filename: str, raw: bytes) -> tuple[str | None, str | None]:
    """Return (text, None) or (None, user-facing error)."""
    ext = Path(filename).suffix.lower()
    used_ocr = False
    try:
        if ext in TEXT_EXTENSIONS:
            return decode_text(raw), None

        if ext == ".pdf":
            reader = PdfReader(io.BytesIO(raw))
            parts = []
            for page in reader.pages:
                parts.append(page.extract_text() or "")
            text = "\n".join(parts).strip()
        elif ext == ".docx":
            document = Document(io.BytesIO(raw))
            parts: list[str] = []
            for block in iter_docx_blocks(document):
                if isinstance(block, Table):
                    for row in block.rows:
                        parts.append(" | ".join(cell.text for cell in row.cells))
                else:
                    parts.append(block.text)
            text = "\n".join(parts).strip()
        elif ext in IMAGE_EXTENSIONS:
            if not ocr_ready():
                return None, TESSERACT_MISSING
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            text = await ocr_image(image)
            used_ocr = True
        else:
            return None, (
                "Не уверен, что смогу прочесть такой файл. Поддерживаются: "
                + ", ".join(sorted(SUPPORTED_EXTENSIONS))
                + "."
            )
    except Exception as exc:
        log.exception("Failed to extract %s", filename)
        return None, f"Не удалось открыть файл: {type(exc).__name__}. Попробуй другой файл."

    if len(text) < 30 and ext == ".pdf" and ocr_ready():
        try:
            text = await ocr_pdf(raw)
            used_ocr = True
        except Exception:
            log.exception("PDF OCR failed for %s", filename)

    if len(text) < 30:
        if ext in IMAGE_EXTENSIONS:
            return None, (
                "Не удалось выделить текст с изображения. Возможно, он мелкий, "
                "размытый или закрыт бликом. Пришли фото файлом .png или .jpg в хорошем качестве."
            )
        if ext == ".pdf":
            return None, (
                "В PDF нет текстового слоя, и распознать картинки не получилось. "
                "Пришли файл в лучшем качестве или скопируй текст в сообщение."
            )
        return None, "Не удалось извлечь текст из файла."
    if used_ocr:
        text = "[Распознано через OCR]\n" + text
    return text, None


def split_message(text: str, limit: int = 3800) -> list[str]:
    """Split long bot replies on line boundaries so Telegram accepts them."""
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    rest = text
    while rest:
        if len(rest) <= limit:
            chunks.append(rest)
            break
        window = rest[:limit]
        cut = window.rfind("\n\n")
        if cut < limit // 2:
            cut = window.rfind("\n")
        if cut < limit // 2:
            cut = limit
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip("\n")
    return [chunk for chunk in chunks if chunk]


def parse_set_args(text: str) -> tuple[dict[str, Any], list[str]]:
    """Parse '/set temp=0.85 min_p=0.02 ...' into params and error strings."""
    args = re.sub(r"^/set(?:@[\w_]+)?\b", "", text, flags=re.IGNORECASE).strip()
    if not args:
        return {}, ["/set без параметров. Пример: /set temp=0.85 min_p=0.02 rep=1.15 top_k=50"]

    parsed: dict[str, Any] = {}
    errors: list[str] = []
    for token in args.split():
        if "=" not in token:
            errors.append(f"Не понял «{token}». Нужно param=value.")
            continue
        raw_key, raw_value = token.split("=", 1)
        key = ALIASES.get(raw_key.strip().lower())
        if key is None:
            errors.append(
                f"Не знаю параметр «{raw_key}». Доступные: "
                + ", ".join(sorted(ALIASES))
            )
            continue
        try:
            if key in INT_PARAMS:
                value: Any = int(float(raw_value))
            else:
                value = float(raw_value)
        except ValueError:
            errors.append(f"«{raw_value}» не число для {key}.")
            continue
        if key == "max_tokens":
            if value < 1:
                value = 1
            if value > MAX_OUTPUT_CAP:
                value = MAX_OUTPUT_CAP
        if key == "top_k" and value < 0:
            value = 0
        parsed[key] = value
    return parsed, errors


def format_params(params: dict[str, Any]) -> str:
    lines = []
    for key, default in DEFAULT_PARAMS.items():
        value = params.get(key, default)
        shown = int(value) if isinstance(value, (int, float)) and key in INT_PARAMS else value
        lines.append(f"  {key}: {shown}")
    return "\n".join(lines)


def text_stats(text: str, tokens: int | None, approximate: bool) -> str:
    words = len(text.split())
    tokens_shown = tokens if tokens is not None else estimate_tokens(text)
    prefix = "≈" if approximate else ""
    return (
        f"{prefix}{tokens_shown} / {SYS_PROMPT_LIMIT} токенов, "
        f"{len(text)} симв., {words} слов"
    )
