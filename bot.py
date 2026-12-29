"""Telegram bot for a local llama-server. One request at a time, fresh chat each time."""

from __future__ import annotations

import asyncio
import html
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction
from aiogram.filters import Command, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)
from dotenv import load_dotenv

from core import (
    BASE_DIR,
    CONFIG_PATH,
    CONTEXT_WINDOW,
    DEFAULT_PARAMS,
    HARD_INPUT_LIMIT,
    INT_PARAMS,
    LLAMA_URL,
    MAX_FILE_BYTES,
    MAX_OUTPUT_CAP,
    OUTPUT_RESERVE,
    SYS_PROMPT_LIMIT,
    WARN_INPUT_LIMIT,
    SUPPORTED_EXTENSIONS,
    build_payload,
    build_system_prompt,
    complete,
    count_tokens,
    estimate_tokens,
    extract_document,
    format_params,
    get_global_prompt,
    get_params,
    get_sys_prompt,
    is_server_up,
    load_config,
    monthly_users_count,
    parse_completion,
    parse_set_args,
    save_config,
    split_message,
    text_stats,
    track_user_month,
    user_record,
)

load_dotenv(BASE_DIR / ".env")
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
admin_raw = os.getenv("ADMIN_ID", "").strip()
ADMIN_ID = int(admin_raw) if admin_raw.isdigit() else 0
ADMIN_USERNAME = admin_raw.lstrip("@").lower() if admin_raw and not admin_raw.isdigit() else ""

LOG_PATH = BASE_DIR / "bot.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8")],
)
log = logging.getLogger("bot")

if not BOT_TOKEN or ":" not in BOT_TOKEN:
    raise SystemExit("Fill BOT_TOKEN and ADMIN_ID in .env before starting the bot.")

try:
    bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode="HTML"))
except Exception as exc:
    raise SystemExit(f"Invalid BOT_TOKEN in .env: {exc}") from exc

dp = Dispatcher()

http_session: aiohttp.ClientSession | None = None
request_queue: asyncio.Queue[RequestJob] = asyncio.Queue()
worker_task: asyncio.Task[None] | None = None
worker_busy = False
pending: dict[int, RequestJob] = {}
avg_generation_seconds = 300.0
used_captcha_questions: set[str] = set()
used_static_questions: set[str] = set()

SERVER_OFFLINE = (
    "😴 Локальная нейросеть на сервере сейчас не запущена. "
    "Подожди, пока владелец включит её."
)
DEFAULT_FILE_QUESTION = "Изучи присланный документ и дай по делу."

WELCOME = """🤖 <b>Привет! Я локальный ИИ-ассистент нашей группы.</b>

Два честных предупреждения, чтобы потом не было сюрпризов:

🌐 <b>У меня нет интернета.</b> Я кручусь на компьютере владельца через llama-server и не подключён ни к поиску, ни к MCP. Это сделано ради экономии памяти и скорости. Поэтому я знаю только ту базу, которую заложили разработчики: свежих новостей, курсов валют и актуальных цен я не знаю. Для свежих данных ищи сам, а я помогу разобраться с тем, что уже есть.

🧠 <b>У меня нет памяти диалога вообще.</b> Каждое сообщение открывает абсолютно чистый чат с нуля. Я не помню даже твоё предыдущее короткое «а это?». Если нужно что-то уточнить или дополнить, пиши весь контекст сразу в одном сообщении или прикладывай текстовым файлом. Односоставные уточнения вроде «а подробнее?» не сработают.

📎 <b>Про картинки.</b> Сама модель текстовая и не видит изображения. Но перед отправкой я распознаю текст на картинке через OCR и передаю модели только текст. Можно кидать фото прямо в чат или файлы .png, .jpg, .jpeg, .bmp, .tif, .tiff, .webp. Если текста на изображении нет, я скажу об этом. Текстовые файлы и документы тоже принимаются: .txt, .py, .md, .csv, .json, .pdf, .docx.

⚙️ <b>Свои настройки:</b> /sys — личный системный промпт, /set — сэмплирование, /params — понятное объяснение всех параметров. /reset и /sys_reset сбрасывают настройки.

Запросы идут по очереди, по одному, чтобы не положить железо. Если сервер выключен, я просто скажу об этом и не упаду."""


def welcome_text() -> str:
    count = monthly_users_count(load_config())
    return f"{WELCOME}\n\n👥 За месяц ботом пользовались {count} человек."

PARAMS_GUIDE = """📖 <b>Параметры генерации простыми словами</b>

<b>temperature</b> — насколько модель смелая. 0.2 — скучная и точная, 0.7 — норма, 1.2+ — фантазия. Хочешь temp=5.0? Ставь, я не запрещаю эксперименты.

<b>top_p</b> — оставляет самые вероятные слова, пока их сумма не наберёт это число. 0.95 — стандарт, 0.8 — прижато, 1.0 — свободно.

<b>min_p</b> — выкидывает слова, которые слабее лучшего во столько раз. 0.05 — мягкая чистка мусора, 0.1–0.2 — чище, но суше.

<b>top_k</b> — выбор только из N самых вероятных слов. 40 — дефолт, 0 — без ограничения. Коду хватит 20–40, творчеству 50–80.

<b>repeat_penalty</b> — штраф за повторы. 1.12 — золотая середина. 1.3+ может испортить код и формулы, 1.0 выключает штраф.

<b>presence_penalty</b> — штраф за любое уже встречавшееся слово. <b>frequency_penalty</b> — штраф за частоту повторов. Обычно 0; 0.1–0.3 помогает, если модель зациклилась.

<b>max_tokens</b> — потолок длины ответа. По умолчанию 1500, технический лимит 2500, чтобы не вешать очередь. 200–500 хватит для быстрых фактов.

<b>seed</b> — номер случайности. Один и тот же seed и настройки дают одинаковый ответ. -1 или пусто — каждый раз новому.

<b>Подсказки по задачам:</b>
• Код и факты: temp 0.2–0.4, top_p 0.9, rep 1.05–1.1.
• Творчество: temp 0.9–1.2, top_p 0.95–0.98, top_k 50+.
• Большой документ: проси выжимку и держи max_tokens поменьше.

<b>Нюанс 3-битной модели:</b> у неё уже есть шум от сжатия. Высокая температура быстро превращает ответ в кашу, а сильный repeat_penalty ломает код и имена. Меняй по одному параметру, начиная с дефолтов.

<b>Твои текущие значения:</b>"""


@dataclass
class RequestJob:
    user_id: int
    chat_id: int
    user_text: str
    sys_prompt: str
    params: dict[str, Any]
    input_tokens: int
    status_message_id: int | None = None
    status_is_queue: bool = False


def main_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="ℹ️ О боте"), KeyboardButton(text="📖 /params")],
            [KeyboardButton(text="⚙️ /set"), KeyboardButton(text="♻️ /reset")],
            [KeyboardButton(text="🧠 /sys"), KeyboardButton(text="↩️ /sys_reset")],
            [KeyboardButton(text="📊 /stats")],
        ],
        resize_keyboard=True,
    )


TERMS_TEXT = """📜 Соглашение пользователя

Пользуясь ботом, вы подтверждаете, что:

• вам исполнилось 18 лет;
• вы самостоятельно несёте ответственность за свои запросы, полученные ответы и любые действия, совершённые с их использованием;
• вы не будете использовать бота для причинения вреда людям, нарушения закона, обмана, мошенничества или распространения запрещённых материалов;
• сервис предоставляется «как есть», без гарантий точности ответов и бесперебойной работы;
• автор бота не несёт ответственности за ошибки модели, простои сервера и действия пользователей;
• некоторые запросы и действия с использованием ответов могут быть административно или уголовно наказуемыми. Не отправляйте боту то, что запрещено законом.

Формулируйте запрос сразу и полностью: памяти диалога у бота нет. Нажмите «✅ Принимаю условия», чтобы продолжить."""


def is_onboarded(cfg: dict, user: Any) -> bool:
    record = cfg["users"].get(str(user.id), {})
    return bool(record.get("captcha_passed") and record.get("accepted_terms"))


STATIC_CAPTCHAS = [
    {"question": "Сколько дней в неделе?", "options": ["5", "7", "10", "12"], "answer": "7"},
    {"question": "Сколько месяцев в году?", "options": ["10", "12", "11", "13"], "answer": "12"},
    {"question": "Ближайшая к Солнцу планета?", "options": ["Венера", "Меркурий", "Земля", "Марс"], "answer": "Меркурий"},
    {"question": "Столица России?", "options": ["Казань", "Москва", "Новосибирск", "Сочи"], "answer": "Москва"},
    {"question": "Продолжи ряд: 2, 4, 6, 8, ...", "options": ["9", "10", "11", "12"], "answer": "10"},
    {"question": "Какое число чётное?", "options": ["7", "11", "14", "19"], "answer": "14"},
    {"question": "Сколько букв в слове «кот»?", "options": ["2", "3", "4", "5"], "answer": "3"},
    {"question": "Кто из этих животных млекопитающее?", "options": ["Акула", "Кит", "Осьминог", "Пингвин"], "answer": "Кит"},
    {"question": "Сколько минут в часе?", "options": ["30", "45", "60", "100"], "answer": "60"},
    {"question": "Какое число меньше остальных?", "options": ["15", "3", "8", "11"], "answer": "3"},
    {"question": "Сколько букв в слове «дом»?", "options": ["2", "3", "4", "5"], "answer": "3"},
    {"question": "Сколько часов в сутках?", "options": ["12", "24", "30", "48"], "answer": "24"},
    {"question": "Сколько секунд в минуте?", "options": ["30", "60", "90", "100"], "answer": "60"},
    {"question": "Столица Франции?", "options": ["Лион", "Париж", "Марсель", "Ницца"], "answer": "Париж"},
    {"question": "Столица Казахстана?", "options": ["Алматы", "Астана", "Шымкент", "Караганда"], "answer": "Астана"},
    {"question": "Какая валюта у США?", "options": ["Доллар", "Фунт", "Евро", "Йена"], "answer": "Доллар"},
    {"question": "Какой океан самый большой?", "options": ["Атлантический", "Тихий", "Индийский", "Северный Ледовитый"], "answer": "Тихий"},
    {"question": "Сколько планет в Солнечной системе?", "options": ["7", "8", "9", "10"], "answer": "8"},
    {"question": "Какой цвет получается из красного и синего?", "options": ["Зелёный", "Фиолетовый", "Оранжевый", "Коричневый"], "answer": "Фиолетовый"},
    {"question": "Сколько углов у треугольника?", "options": ["2", "3", "4", "5"], "answer": "3"},
    {"question": "Какое число простое?", "options": ["4", "7", "9", "12"], "answer": "7"},
    {"question": "Как называется столица Японии?", "options": ["Токио", "Киото", "Осака", "Нагоя"], "answer": "Токио"},
    {"question": "Сколько дней в обычном году?", "options": ["360", "365", "366", "370"], "answer": "365"},
    {"question": "Какая буква после «г» в алфавите?", "options": ["д", "е", "в", "з"], "answer": "д"},
]


def make_captcha() -> dict[str, Any]:
    if len(used_captcha_questions) > 100:
        used_captcha_questions.clear()

    if random.random() < 0.6:
        for _ in range(200):
            operator = random.choice(("+", "-", "*"))
            if operator == "+":
                a, b = random.randint(2, 9), random.randint(2, 9)
                answer = a + b
            elif operator == "-":
                a = random.randint(5, 12)
                b = random.randint(1, a - 1)
                answer = a - b
            else:
                a, b = random.randint(2, 6), random.randint(2, 6)
                answer = a * b
            question = f"Сколько будет {a} {operator} {b}?"
            if question not in used_captcha_questions:
                used_captcha_questions.add(question)
                break
        numbers = {answer}
        while len(numbers) < 4:
            delta = random.randint(1, 6)
            candidate = answer + delta if random.random() < 0.5 else answer - delta
            if candidate > 0:
                numbers.add(candidate)
        shuffled = list(numbers)
        random.shuffle(shuffled)
        options = [str(number) for number in shuffled]
        answer_index = shuffled.index(answer)
        return {"question": question, "options": options, "answer_index": answer_index}

    available = [
        item for item in STATIC_CAPTCHAS
        if item["question"] not in used_static_questions
    ]
    if not available:
        used_static_questions.clear()
        available = STATIC_CAPTCHAS
    chosen = random.choice(available)
    used_static_questions.add(chosen["question"])
    options = list(chosen["options"])
    random.shuffle(options)
    answer_index = options.index(chosen["answer"])
    return {
        "question": chosen["question"],
        "options": options,
        "answer_index": answer_index,
    }


def captcha_keyboard(options: list[str]) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text=str(value), callback_data=f"cap:{index}")
                for index, value in enumerate(options)
            ]
        ]
    )


def terms_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✅ Принимаю условия", callback_data="terms:accept"
                )
            ]
        ]
    )


async def send_terms(chat_id: int) -> None:
    await bot.send_message(chat_id, TERMS_TEXT, reply_markup=terms_keyboard(), parse_mode=None)


async def start_captcha(message: Message, state: FSMContext) -> None:
    question = make_captcha()
    await state.set_state(OnboardStates.captcha)
    await state.update_data(**question)
    sent = await message.answer(
        f"🤖 Проверка на робота\n\n{question['question']}\n\nВыбери правильный ответ.",
        reply_markup=captcha_keyboard(question["options"]),
    )
    await state.update_data(message_id=sent.message_id)


def confirm_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="✅ Продолжить", callback_data="doc_yes"),
                InlineKeyboardButton(text="❌ Отмена", callback_data="doc_no"),
            ]
        ]
    )


def session() -> aiohttp.ClientSession:
    if http_session is None or http_session.closed:
        raise RuntimeError("HTTP session is not ready")
    return http_session


async def send_status(chat_id: int, text: str) -> int | None:
    try:
        message = await bot.send_message(chat_id, text, parse_mode=None)
        return message.message_id
    except Exception:
        log.debug("Could not send status message", exc_info=True)
        return None


async def edit_status(job: RequestJob, text: str) -> None:
    if job.status_message_id is not None:
        try:
            await bot.edit_message_text(
                chat_id=job.chat_id,
                message_id=job.status_message_id,
                text=text,
                parse_mode=None,
            )
            return
        except Exception:
            log.debug("Could not edit status message", exc_info=True)
    job.status_message_id = await send_status(job.chat_id, text)


async def finish_status(job: RequestJob, text: str) -> None:
    chunks = split_message(text)
    if job.status_message_id is not None:
        try:
            await bot.edit_message_text(
                chat_id=job.chat_id,
                message_id=job.status_message_id,
                text=chunks[0],
                parse_mode=None,
            )
            chunks = chunks[1:]
        except Exception:
            log.debug("Could not replace status with answer", exc_info=True)
    for chunk in chunks:
        await bot.send_message(job.chat_id, chunk, parse_mode=None)


async def typing_loop(chat_id: int) -> None:
    while True:
        try:
            await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        except Exception:
            pass
        await asyncio.sleep(4)


async def process_job(job: RequestJob) -> None:
    global avg_generation_seconds
    if not await is_server_up(session()):
        await edit_status(job, SERVER_OFFLINE)
        return

    rough_free = CONTEXT_WINDOW - job.input_tokens - OUTPUT_RESERVE - 120
    if rough_free < 32:
        await edit_status(
            job,
            f"Этот запрос занимает {job.input_tokens} токенов из {CONTEXT_WINDOW}. "
            "Места на ответ почти не осталось. Укороти сообщение или пришли файл с выжимкой.",
        )
        return

    system = build_system_prompt(
        job.sys_prompt, rough_free, int(job.params["max_tokens"])
    )
    counted = await count_tokens(session(), system + "\n\n" + job.user_text)
    if counted is None:
        counted = job.input_tokens + max(0, len(system) - len(job.sys_prompt)) // 3
    free = CONTEXT_WINDOW - counted - OUTPUT_RESERVE
    max_tokens = min(int(job.params["max_tokens"]), free, MAX_OUTPUT_CAP)
    if max_tokens < 32:
        await edit_status(
            job,
            f"Запрос занял {counted} токенов, на ответ осталось меньше 32. "
            "Пожалуйста, сократи текст.",
        )
        return

    if job.status_is_queue:
        await edit_status(job, "✍️ Генерирую ответ...")
    payload = build_payload(system, job.user_text, job.params, max_tokens)
    started = time.monotonic()
    typing = asyncio.create_task(typing_loop(job.chat_id))
    try:
        data = await complete(session(), payload)
        text, finish = parse_completion(data)

        attempts = 0
        while finish == "length" and attempts < 2:
            attempts += 1
            cont_max = max(200, min(max_tokens, 1200 if attempts == 1 else 600))
            continuation_request = (
                "Вот начало твоего ответа, которое оборвалось по лимиту:\n"
                "---\n"
                + text
                + "\n---\n"
                + "Продолжай ровно с того места, где оборвалось. Не повторяй уже "
                "написанное. Обязательно заверши мысль до конца и не добавляй "
                "никаких приписок. Укладывайся в "
                + str(cont_max)
                + " токенов."
            )
            cont_payload = build_payload(
                system, continuation_request, job.params, cont_max
            )
            more_data = await complete(session(), cont_payload)
            more, finish = parse_completion(more_data)
            if not more:
                break
            text = text.rstrip() + "\n" + more.strip()

        if not text:
            text = "(модель вернула пустой ответ)"
        await finish_status(job, text)
        elapsed = time.monotonic() - started
        avg_generation_seconds = max(
            30.0,
            min(2400.0, 0.7 * avg_generation_seconds + 0.3 * elapsed),
        )
    except TimeoutError:
        log.exception("Generation timed out")
        await edit_status(
            job,
            "⏳ Нейросеть не ответила за 40 минут. Запрос отменён, попробуй покороче.",
        )
    except (aiohttp.ClientError, RuntimeError, ValueError) as exc:
        log.exception("Generation failed")
        await edit_status(
            job,
            f"⚠️ Не удалось получить ответ от llama-server: {type(exc).__name__}. "
            "Попробуй ещё раз позже.",
        )
    finally:
        typing.cancel()
        await asyncio.gather(typing, return_exceptions=True)


async def worker() -> None:
    global worker_busy
    while True:
        job = await request_queue.get()
        worker_busy = True
        try:
            await process_job(job)
        except Exception:
            log.exception("Unhandled error in worker")
            try:
                await edit_status(job, "❌ Внутренняя ошибка. Попробуй ещё раз.")
            except Exception:
                pass
        finally:
            worker_busy = False
            request_queue.task_done()


async def enqueue(job: RequestJob) -> None:
    if not await is_server_up(session()):
        await edit_status(job, SERVER_OFFLINE)
        return
    waiting = request_queue.qsize()
    position = (1 if worker_busy else 0) + waiting + 1
    log.info(
        "Queue position user=%s: position=%s, waiting=%s, busy=%s",
        job.user_id,
        position,
        waiting,
        worker_busy,
    )
    wait_seconds = int((position - 1) * avg_generation_seconds)
    if wait_seconds >= 60:
        wait_text = f"{wait_seconds // 60} мин {wait_seconds % 60} сек"
    else:
        wait_text = f"{wait_seconds} сек"
    context = f"Контекст: ~{job.input_tokens}/{CONTEXT_WINDOW} токенов."
    if position > 1:
        status = (
            f"⚡ Ты в очереди, позиция №{position}. "
            f"Примерное ожидание: {wait_text}.\n{context}"
        )
    else:
        status = f"✍️ Генерирую ответ...\n{context}"
    job.status_message_id = await send_status(job.chat_id, status)
    job.status_is_queue = position > 1
    await request_queue.put(job)


async def handle_request(
    message: Message,
    *,
    file_text: str | None = None,
    file_label: str | None = None,
) -> None:
    cfg = load_config()
    track_user_month(cfg, message.from_user.id)
    save_config(cfg)
    if not is_onboarded(cfg, message.from_user):
        await message.answer(
            "Сначала открой /start, пройди проверку и прими условия."
        )
        return
    user_id = message.from_user.id
    caption = (message.caption or "").strip() if file_text else (message.text or "").strip()
    user_part = caption or (DEFAULT_FILE_QUESTION if file_text else "")
    if file_text:
        user_text = f"{user_part}\n\n--- Файл: {file_label} ---\n{file_text}"
    else:
        user_text = user_part
    if not user_text.strip():
        await message.answer("Напиши, что нужно сделать, или прикрепи файл с текстом.")
        return

    if not await is_server_up(session()):
        await message.answer(SERVER_OFFLINE)
        return

    sys_prompt = get_sys_prompt(cfg, user_id)
    params = get_params(cfg, user_id)
    base = sys_prompt + "\n\n" + user_text
    counted = await count_tokens(session(), base)
    approximate = counted is None
    if counted is None:
        counted = estimate_tokens(base)

    if counted > HARD_INPUT_LIMIT:
        mark = "≈" if approximate else ""
        await message.answer(
            f"📛 Запрос занимает {mark}{counted} токенов (лимит {HARD_INPUT_LIMIT}). "
            f"Окно всего {CONTEXT_WINDOW} токенов, места на ответ не останется. "
            "Разбей текст на части или пришли более короткую выжимку.",
        )
        return

    job = RequestJob(
        user_id=user_id,
        chat_id=message.chat.id,
        user_text=user_text,
        sys_prompt=sys_prompt,
        params=params,
        input_tokens=counted,
    )

    if file_text and counted >= WARN_INPUT_LIMIT:
        percent = round(counted / CONTEXT_WINDOW * 100)
        mark = "≈" if approximate else ""
        pending[user_id] = job
        await message.answer(
            f"⚠️ Документ вместе с подписью занимает {mark}{counted} токенов, "
            f"это {percent}% окна на {CONTEXT_WINDOW} токенов. Ответ придётся подождать чуть дольше, "
            "а сам он будет короче. Продолжить?",
            reply_markup=confirm_keyboard(),
        )
        return

    await enqueue(job)


@dp.message(Command("start"))
@dp.message(F.text == "ℹ️ О боте")
async def cmd_start(message: Message, state: FSMContext) -> None:
    cfg = load_config()
    track_user_month(cfg, message.from_user.id)
    save_config(cfg)
    if not is_onboarded(cfg, message.from_user):
        record = cfg["users"].get(str(message.from_user.id), {})
        if not record.get("captcha_passed"):
            await start_captcha(message, state)
        else:
            await send_terms(message.chat.id)
        return
    await message.answer(welcome_text(), reply_markup=main_keyboard())


@dp.message(Command("help"))
async def cmd_help(message: Message, state: FSMContext) -> None:
    await cmd_start(message, state)


@dp.message(Command("stats"))
async def cmd_stats(message: Message, state: FSMContext) -> None:
    cfg = load_config()
    await message.answer(
        f"📊 Пользователей за месяц: {monthly_users_count(cfg)}.\n"
        f"Всего в базе: {len(cfg.get('users', {}))}."
    )


@dp.message(Command("recheck"))
async def cmd_recheck(message: Message) -> None:
    if not is_admin(message.from_user):
        await message.answer("⛔ Команда доступна только владельцу бота.")
        return
    cfg = load_config()
    record = user_record(cfg, message.from_user.id)
    record.pop("captcha_passed", None)
    record.pop("accepted_terms", None)
    save_config(cfg)
    await message.answer(
        "✅ Проверка и соглашение сброшены. Нажми /start, чтобы пройти их заново."
    )


def is_admin(user: Any) -> bool:
    if ADMIN_ID:
        return user.id == ADMIN_ID
    if ADMIN_USERNAME:
        return (user.username or "").lower() == ADMIN_USERNAME
    return False


@dp.message(Command("global_prompt"))
async def cmd_global_prompt(message: Message) -> None:
    if not is_admin(message.from_user):
        await message.answer("⛔ Команда доступна только владельцу бота.")
        return
    new_prompt = re.sub(r"^/global_prompt(?:@[\w_]+)?\b", "", message.text or "", flags=re.I).strip()
    cfg = load_config()
    if not new_prompt:
        await message.answer(
            "Сейчас глобальный промпт:\n<code>"
            + html.escape(get_global_prompt(cfg))
            + "</code>\n\nЧтобы заменить: /global_prompt новый текст промпта",
        )
        return
    cfg["global_prompt"] = new_prompt
    save_config(cfg)
    await message.answer(
        "✅ Глобальный системный промпт обновлён и сохранён в config.json. "
        "Он не слетит после перезагрузки ПК."
    )


@dp.message(Command("sys"))
async def cmd_sys(message: Message, state: FSMContext) -> None:
    raw = re.sub(r"^/sys(?:@[\w_]+)?\b", "", message.text or "", flags=re.I).strip()
    cfg = load_config()
    user_id = message.from_user.id
    if not raw:
        current = user_record(cfg, user_id).get("sys_prompt")
        shown = html.escape(str(current)) if current else "не задан (используется глобальный)"
        await message.answer(
            f"Твой системный промпт: {shown}\n\n"
            f"Чтобы задать: /sys твой промпт. Лимит ровно {SYS_PROMPT_LIMIT} токенов "
            "(≈2400–3200 символов или 350–450 слов). "
            "Пример: /sys ты строгий ревьюер кода, отвечай только списком замечаний.",
        )
        return

    counted = await count_tokens(session(), raw)
    approximate = counted is None
    used = counted if counted is not None else estimate_tokens(raw)
    if used > SYS_PROMPT_LIMIT:
        mark = "≈" if approximate else ""
        note = " (счёт примерный: сервер выключен)" if approximate else ""
        await message.answer(
            f"📛 Личный промпт слишком длинный: {mark}{used} / {SYS_PROMPT_LIMIT} токенов{note}. "
            "Лимит ровно 800 токенов (≈2400–3200 символов или 350–450 слов). Сократи текст.",
        )
        return

    rec = user_record(cfg, user_id)
    rec["sys_prompt"] = raw
    save_config(cfg)
    await message.answer(
        "✅ Личный системный промпт сохранён.\n"
        f"Израсходовано: {text_stats(raw, counted, approximate)}\n\n"
        f"Лимит ровно {SYS_PROMPT_LIMIT} токенов (≈2400–3200 символов или 350–450 слов).",
    )


@dp.message(Command("sys_reset"))
async def cmd_sys_reset(message: Message, state: FSMContext) -> None:
    cfg = load_config()
    rec = user_record(cfg, message.from_user.id)
    rec.pop("sys_prompt", None)
    save_config(cfg)
    await message.answer("↩️ Личный промпт удалён. Теперь у тебя глобальный промпт владельца.")


@dp.message(Command("set"))
async def cmd_set(message: Message, state: FSMContext) -> None:
    params = get_params(load_config(), message.from_user.id)
    raw = re.sub(r"^/set(?:@[\w_]+)?\b", "", message.text or "", flags=re.I).strip()
    note = ""
    if raw:
        parsed, errors = parse_set_args(message.text or "")
        params.update(parsed)
        if errors:
            note = "\n".join(errors) + "\n\n"
    await state.set_state(SetStates.choosing)
    await state.update_data(params=params, index=0, final=False)
    card = note + set_card(params, 0)
    sent = await message.answer(card, reply_markup=set_keyboard(0))
    await state.update_data(message_id=sent.message_id)


@dp.message(Command("reset"))
async def cmd_reset(message: Message, state: FSMContext) -> None:
    cfg = load_config()
    rec = user_record(cfg, message.from_user.id)
    rec["params"] = {}
    save_config(cfg)
    await message.answer(
        "♻️ Сэмплирование сброшено на значения по умолчанию:\n" + format_params(DEFAULT_PARAMS)
    )


@dp.message(Command("params"))
async def cmd_params(message: Message, state: FSMContext) -> None:
    params = get_params(load_config(), message.from_user.id)
    await message.answer(PARAMS_GUIDE + "\n" + format_params(params))


class SetStates(StatesGroup):
    choosing = State()
    waiting_value = State()


class OnboardStates(StatesGroup):
    captcha = State()


PARAM_CARDS = [
    {
        "key": "temperature",
        "title": "temperature (температура)",
        "text": (
            "Насколько модель смелая. 0.2 — почти механический точный текст, "
            "0.7 — норма, 1.2+ — фантазия. На 3-битной модели выше 1.0 ответ быстро "
            "превращается в кашу. Код и факты: 0.2–0.4. Творчество: 0.9–1.2. "
            "Можно поставить хоть 5.0, если хочешь поэкспериментировать."
        ),
    },
    {
        "key": "min_p",
        "title": "min_p",
        "text": (
            "Отсекает слова, которые намного слабее лучшего варианта. "
            "0.05 — мягкая чистка мусора, 0.1–0.2 — чище, но суше. "
            "Для кода не поднимай выше 0.1, иначе модель может потерять редкие имена."
        ),
    },
    {
        "key": "top_p",
        "title": "top_p",
        "text": (
            "Оставляет самые вероятные слова, пока их сумма не наберёт это число. "
            "0.95 — стандарт, 0.8 — прижато и предсказуемо, 1.0 — свободно. "
            "Код и факты: 0.9. Творчество: 0.95–0.98."
        ),
    },
    {
        "key": "top_k",
        "title": "top_k",
        "text": (
            "Выбор только из N самых вероятных слов. 40 — дефолт, 0 — без ограничения. "
            "Коду хватит 20–40, творчеству 50–80. Целое число."
        ),
    },
    {
        "key": "repeat_penalty",
        "title": "repeat_penalty",
        "text": (
            "Штраф за повторы. 1.12 — золотая середина. 1.3+ может сломать код, "
            "формулы и имена. 1.0 выключает штраф."
        ),
    },
    {
        "key": "presence_penalty",
        "title": "presence_penalty",
        "text": (
            "Штраф за любое уже встречавшееся слово. Обычно 0. "
            "0.1–0.3 помогает, если модель зациклилась, но делает текст суше."
        ),
    },
    {
        "key": "frequency_penalty",
        "title": "frequency_penalty",
        "text": (
            "Штраф за частоту повторов. Обычно 0. Отличается от presence_penalty тем, "
            "что сильнее ругает слово, повторенное много раз."
        ),
    },
    {
        "key": "max_tokens",
        "title": "max_tokens",
        "text": (
            "Потолок длины ответа. По умолчанию 1500. Технический лимит 2500, "
            "чтобы не вешать очередь. 200–500 хватит для фактов, "
            "1500–2500 для развёрнутых текстов."
        ),
    },
    {
        "key": "seed",
        "title": "seed",
        "text": (
            "Номер случайности. Один и тот же seed и одинаковые настройки дают "
            "одинаковый ответ. -1 означает случайный seed при каждом запросе."
        ),
    },
]

def set_card(params: dict[str, Any], index: int) -> str:
    card = PARAM_CARDS[index]
    key = card["key"]
    current = params.get(key, DEFAULT_PARAMS[key])
    return (
        f"⚙️ Шаг {index + 1}/{len(PARAM_CARDS)}: {card['title']}\n\n"
        f"Сейчас: {current} (по умолчанию {DEFAULT_PARAMS[key]})\n\n"
        f"{card['text']}\n\n"
        "Нажми «Ввести число» и пришли новое значение. Или иди дальше."
    )


def set_keyboard(index: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="◀️ Назад", callback_data="set:prev"),
                InlineKeyboardButton(text="✏️ Ввести число", callback_data="set:edit"),
                InlineKeyboardButton(text="➡️ Дальше", callback_data="set:next"),
            ],
            [
                InlineKeyboardButton(text="🔄 По умолчанию", callback_data="set:default"),
                InlineKeyboardButton(text="💾 Сохранить и выйти", callback_data="set:save"),
            ],
            [InlineKeyboardButton(text="❌ Отмена", callback_data="set:cancel")],
        ]
    )


def waiting_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="❌ Отмена", callback_data="set:cancel")]
        ]
    )


def final_card(params: dict[str, Any]) -> str:
    return (
        "✅ Все параметры просмотрены.\n\n"
        + format_params(params)
        + "\n\nСохранить эти значения и вернуться в чат?"
    )


def final_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="◀️ Назад", callback_data="set:prev"),
                InlineKeyboardButton(text="💾 Сохранить и выйти", callback_data="set:save"),
            ],
            [InlineKeyboardButton(text="❌ Отмена", callback_data="set:cancel")],
        ]
    )


async def edit_set_card(
    chat_id: int,
    message_id: int,
    text: str,
    keyboard: InlineKeyboardMarkup | None,
) -> int:
    try:
        await bot.edit_message_text(
            chat_id=chat_id,
            message_id=message_id,
            text=text,
            reply_markup=keyboard,
            parse_mode=None,
        )
        return message_id
    except Exception:
        sent = await bot.send_message(
            chat_id, text, reply_markup=keyboard, parse_mode=None
        )
        return sent.message_id


@dp.message(StateFilter(SetStates.waiting_value))
async def on_set_value(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    if not data:
        await state.clear()
        return
    index = data["index"]
    params = data["params"]
    key = PARAM_CARDS[index]["key"]
    raw = (message.text or "").strip()
    try:
        value: Any = int(float(raw)) if key in INT_PARAMS else float(raw)
    except ValueError:
        card = f"❌ «{raw}» не число. Пришли число для {key}.\n\n" + set_card(params, index)
        new_id = await edit_set_card(
            message.chat.id, data["message_id"], card, waiting_keyboard()
        )
        await state.update_data(message_id=new_id)
        return
    if key == "max_tokens":
        value = max(1, min(value, MAX_OUTPUT_CAP))
    if key == "top_k" and value < 0:
        value = 0
    params[key] = value
    await state.update_data(params=params)
    await state.set_state(SetStates.choosing)
    new_id = await edit_set_card(
        message.chat.id, data["message_id"], set_card(params, index), set_keyboard(index)
    )
    await state.update_data(message_id=new_id)


@dp.callback_query(F.data.startswith("set:"))
async def on_set_callback(call: CallbackQuery, state: FSMContext) -> None:
    data = await state.get_data()
    if not data:
        await call.answer("Редактор уже закрыт", show_alert=True)
        return
    action = call.data.split(":", 1)[1]
    params = data["params"]
    index = data["index"]
    chat_id = call.message.chat.id

    if action == "cancel":
        await state.clear()
        await call.answer()
        await edit_set_card(
            chat_id,
            data["message_id"],
            "❌ Отменено. Ничего не сохранено.",
            None,
        )
        return

    if action == "save":
        cfg = load_config()
        rec = user_record(cfg, call.from_user.id)
        rec["params"] = params
        save_config(cfg)
        await state.clear()
        await call.answer()
        await edit_set_card(
            chat_id,
            data["message_id"],
            "✅ Настройки сохранены. Возвращайся в чат.\n\n" + format_params(params),
            None,
        )
        return

    if action == "edit":
        await state.set_state(SetStates.waiting_value)
        await call.answer()
        card = (
            f"✏️ Пришли число для {PARAM_CARDS[index]['title']}.\n\n"
            + set_card(params, index)
        )
        new_id = await edit_set_card(chat_id, data["message_id"], card, waiting_keyboard())
        await state.update_data(message_id=new_id)
        return

    if action == "next":
        await call.answer()
        if index == len(PARAM_CARDS) - 1:
            await state.update_data(final=True)
            card = final_card(params)
            keyboard = final_keyboard()
        else:
            index += 1
            await state.update_data(index=index)
            card = set_card(params, index)
            keyboard = set_keyboard(index)
    elif action == "prev":
        await call.answer()
        if data.get("final"):
            await state.update_data(final=False)
        else:
            index = max(0, index - 1)
            await state.update_data(index=index)
        card = set_card(params, index)
        keyboard = set_keyboard(index)
    elif action == "default":
        await call.answer()
        key = PARAM_CARDS[index]["key"]
        params[key] = DEFAULT_PARAMS[key]
        await state.update_data(params=params, final=False)
        card = set_card(params, index)
        keyboard = set_keyboard(index)
    else:
        await call.answer()
        return

    new_id = await edit_set_card(chat_id, data["message_id"], card, keyboard)
    await state.update_data(message_id=new_id)


MENU_BUTTON_COMMANDS = {
    "📖 /params": "params",
    "⚙️ /set": "set",
    "♻️ /reset": "reset",
    "🧠 /sys": "sys",
    "↩️ /sys_reset": "sys_reset",
    "📊 /stats": "stats",
}


@dp.message(F.text.in_(MENU_BUTTON_COMMANDS))
async def on_menu_button(message: Message, state: FSMContext) -> None:
    command = MENU_BUTTON_COMMANDS[message.text]
    fixed = message.model_copy(update={"text": "/" + command})
    handlers = {
        "params": cmd_params,
        "set": cmd_set,
        "reset": cmd_reset,
        "sys": cmd_sys,
        "sys_reset": cmd_sys_reset,
        "stats": cmd_stats,
    }
    await handlers[command](fixed, state)


@dp.message(F.photo)
async def on_photo(message: Message) -> None:
    if not is_onboarded(load_config(), message.from_user):
        await message.answer(
            "Сначала открой /start, пройди проверку и прими условия."
        )
        return
    photo = message.photo[-1]
    try:
        downloaded = await bot.download(photo.file_id)
        if downloaded is None:
            raise RuntimeError("empty download")
        raw = downloaded.read()
    except Exception:
        log.exception("Could not download photo")
        await message.answer("Не удалось скачать фото из Telegram. Попробуй ещё раз.")
        return

    text, error = await extract_document("photo.jpg", raw)
    if error:
        await message.answer(error)
        return
    await handle_request(message, file_text=text, file_label="photo.jpg")


@dp.message(F.document)
async def on_document(message: Message) -> None:
    if not is_onboarded(load_config(), message.from_user):
        await message.answer(
            "Сначала открой /start, пройди проверку и прими условия."
        )
        return
    doc = message.document
    filename = doc.file_name or "file"
    ext = Path(filename).suffix.lower()

    if doc.file_size and doc.file_size > MAX_FILE_BYTES:
        await message.answer(
            f"Файл слишком большой: {doc.file_size // (1024 * 1024)} МБ. "
            "Лимит 10 МБ. Пришли файл поменьше или скопируй текст в сообщение."
        )
        return

    if ext not in SUPPORTED_EXTENSIONS:
        await message.answer(
            "Такой формат я не читаю. Поддерживаются: "
            + ", ".join(sorted(SUPPORTED_EXTENSIONS))
            + "."
        )
        return
    try:
        raw = await bot.download(doc.file_id)
        if raw is None:
            raise RuntimeError("empty download")
        data = raw.read()
    except Exception:
        log.exception("Could not download document")
        await message.answer("Не удалось скачать файл из Telegram. Попробуй ещё раз.")
        return

    text, error = await extract_document(filename, data)
    if error:
        await message.answer(error)
        return
    await handle_request(message, file_text=text, file_label=filename)


@dp.message(F.text & ~F.text.startswith("/"))
async def on_text(message: Message) -> None:
    await handle_request(message)


@dp.callback_query(F.data.startswith("cap:"))
async def on_captcha(call: CallbackQuery, state: FSMContext) -> None:
    data = await state.get_data()
    if not data:
        await call.answer("Нажми /start", show_alert=True)
        return
    try:
        chosen = int(call.data.split(":", 1)[1])
    except ValueError:
        chosen = -1
    if chosen != data.get("answer_index"):
        await call.answer("Неверно")
        question = make_captcha()
        await state.update_data(**question)
        text = (
            f"🤖 Проверка на робота\n\n{question['question']}\n\n"
            "Ответ неверный, выбери ещё раз."
        )
        if data.get("message_id"):
            try:
                await bot.edit_message_text(
                    chat_id=call.message.chat.id,
                    message_id=data["message_id"],
                    text=text,
                    reply_markup=captcha_keyboard(question["options"]),
                    parse_mode=None,
                )
            except Exception:
                pass
        return

    cfg = load_config()
    record = user_record(cfg, call.from_user.id)
    record["captcha_passed"] = True
    save_config(cfg)
    await state.clear()
    await call.answer()
    if data.get("message_id"):
        try:
            await bot.edit_message_text(
                chat_id=call.message.chat.id,
                message_id=data["message_id"],
                text="✅ Проверка пройдена.",
                parse_mode=None,
            )
        except Exception:
            pass
    await send_terms(call.message.chat.id)


@dp.callback_query(F.data == "terms:accept")
async def on_terms_accept(call: CallbackQuery) -> None:
    cfg = load_config()
    record = user_record(cfg, call.from_user.id)
    record["accepted_terms"] = True
    save_config(cfg)
    await call.answer()
    try:
        await bot.edit_message_text(
            chat_id=call.message.chat.id,
            message_id=call.message.message_id,
            text="✅ Условия приняты.",
            parse_mode=None,
        )
    except Exception:
        pass
    await bot.send_message(
        call.message.chat.id, welcome_text(), reply_markup=main_keyboard()
    )


@dp.callback_query(F.data == "doc_yes")
async def on_confirm(call: CallbackQuery) -> None:
    job = pending.pop(call.from_user.id, None)
    if job is None or job.user_id != call.from_user.id:
        await call.answer("Запрос уже не актуален", show_alert=True)
        return
    await call.answer()
    try:
        await call.message.edit_text("✅ Принял, поставил в очередь.")
    except Exception:
        pass
    await enqueue(job)


@dp.callback_query(F.data == "doc_no")
async def on_cancel(call: CallbackQuery) -> None:
    pending.pop(call.from_user.id, None)
    await call.answer()
    try:
        await call.message.edit_text("❌ Отменено. Ничего не отправлял.")
    except Exception:
        pass


async def on_startup(bot: Bot) -> None:
    global http_session, worker_task
    http_session = aiohttp.ClientSession()
    try:
        await bot.set_my_commands(
            [
                BotCommand(command="start", description="О боте и вводные предупреждения"),
                BotCommand(command="params", description="Что означают параметры"),
                BotCommand(command="sys", description="Личный системный промпт"),
                BotCommand(command="sys_reset", description="Сбросить личный промпт"),
                BotCommand(command="set", description="Настроить сэмплирование"),
                BotCommand(command="reset", description="Сбросить настройки"),
                BotCommand(command="global_prompt", description="Глобальный промпт (владелец)"),
                BotCommand(command="recheck", description="Пройти капчу заново (владелец)"),
                BotCommand(command="stats", description="Пользователи за месяц"),
            ]
        )
    except Exception as exc:
        log.warning("Could not set bot commands at startup: %s", exc)
    worker_task = asyncio.create_task(worker())
    log.info("Bot started. llama-server: %s, config: %s", LLAMA_URL, CONFIG_PATH)


async def on_shutdown(bot: Bot) -> None:
    global http_session, worker_task
    if worker_task is not None:
        worker_task.cancel()
        await asyncio.gather(worker_task, return_exceptions=True)
    if http_session is not None and not http_session.closed:
        await http_session.close()
    log.info("Bot stopped")


dp.startup.register(on_startup)
dp.shutdown.register(on_shutdown)


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Fill BOT_TOKEN in .env before starting")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
