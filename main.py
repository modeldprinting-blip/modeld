"""
Model D — backend v5
AI текст/слика -> 3D модел -> проверка и поправка -> слајсер (PrusaSlicer) -> цена.

Нови работи во v5.2 (точни модели):
  * Технички/функционални предмети (кутии, држачи, адаптери, куќишта...) одат на прецизен CAD (cad_engine.py):
    Groq пишува код со помошни функции, серверот го извршува и ги мери надворешните димензии;
    ако нешто не е точно, Groq добива точна порака за грешката и го поправа кодот (до CAD_MAX_FIXES пати).
  * Успешните CAD скрипти се чуваат како примери, а грешките како предупредувања (DATA_DIR/cad_memory.json).
  * Tripo (органски) модели се скалираат да собераат во бараните Ш × Д × В.
  * Резултатот има проверка "Точни димензии" (бараше / добиено / отстапување).

Нови работи во v5:
  * Задачи (jobs) со прогрес: /api/generate и /api/generate-image враќаат job_id, а /api/job/{id} го дава статусот.
  * Проверка на квалитет (quality gate) по секое генерирање + автоматски нов обид со подобрен опис.
  * Самоподобрување (learning): секое генерирање се бележи; од грешките се градат "лекции"
    (забранети зборови + примери што успеале) што автоматски влегуваат во упатството за Groq.
  * Цената се пресметува на серверот (клиентот не може да ја менува).
  * Лимити (по IP, дневен), валидација, чистење на стари фајлови, Telegram известување (опционално).

Променливи (Railway -> Variables):
  GROQ_API_KEY, TRIPO_API_KEY            (задолжителни)
  PORT=8000, DATA_DIR=/data (+ Volume)   (препорачано)
  MAX_PER_DAY=60                         вкупно генерирања дневно
  MAX_RETRIES=1                          автоматски нови обиди кога проверката паѓа (троши Tripo кредити)
  ALLOWED_ORIGINS=https://5dweb.vercel.app   (опционално, по подразбирање *)
  ADMIN_TOKEN=...                        за /api/learning?token=...
  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID   (опционално, известување за нова нарачка)
  SLICER_BIN                             (само за локално на Windows)
"""
import os
import re
import ssl
import json
import uuid
import hmac
import base64
import time
import shutil
import math
import random
import hashlib
import asyncio
import subprocess
import traceback
import urllib.request
import urllib.error
from collections import defaultdict, deque, Counter

import numpy as np
import trimesh

try:
    import pymeshfix
except Exception:
    pymeshfix = None
try:
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
except Exception:
    sparse = None
    connected_components = None

from groq import AsyncGroq
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import auth
import cad_engine as cad
import understand as und
import render as rnd

VERSION = "5.5"

# ---------------------------------------------------------------- конфигурација
DATA_DIR = os.environ.get("DATA_DIR", ".")
MODELS_DIR = os.path.join(DATA_DIR, "generated_models")
ORDERS_PATH = os.path.join(DATA_DIR, "orders_database.jsonl")
LEARN_LOG = os.path.join(DATA_DIR, "learning.jsonl")
LESSONS_PATH = os.path.join(DATA_DIR, "lessons.json")
CAD_MEMORY_PATH = os.path.join(DATA_DIR, "cad_memory.json")
os.makedirs(MODELS_DIR, exist_ok=True)
auth.init_db(os.path.join(DATA_DIR, "modeld.db"))

GROQ_API_KEY = (os.environ.get("GROQ_API_KEY") or "").strip()
TRIPO_API_KEY = (os.environ.get("TRIPO_API_KEY") or "").strip()
ADMIN_TOKEN = (os.environ.get("ADMIN_TOKEN") or "").strip()
SLICER_BIN = (os.environ.get("SLICER_BIN") or "prusa-slicer").strip()
TELEGRAM_BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
TELEGRAM_CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


MAX_PER_DAY = _int_env("MAX_PER_DAY", 0)          # вкупно дневно за сите; 0 = без лимит
USER_PER_DAY = _int_env("USER_PER_DAY", 0)        # по најавен корисник; 0 = без лимит
GUEST_PER_DAY = _int_env("GUEST_PER_DAY", 0)      # по гостин (по IP); 0 = без лимит
REQUIRE_LOGIN = (os.environ.get("REQUIRE_LOGIN_TO_GENERATE") or "") == "1"
REQUIRE_LOGIN_ORDER = (os.environ.get("REQUIRE_LOGIN_TO_ORDER") or "") == "1"
GOOGLE_CLIENT_ID = (os.environ.get("GOOGLE_CLIENT_ID") or "").strip()
MAX_RETRIES = max(0, min(_int_env("MAX_RETRIES", 1), 2))
CAD_MAX_FIXES = max(0, min(_int_env("CAD_MAX_FIXES", 3), 5))   # колку пати AI ја поправа CAD скриптата
VISION_CHECK = (os.environ.get("VISION_CHECK") or "1") != "0"     # AI проверка дали моделот личи на предметот
GROQ_VISION_MODELS = [m.strip() for m in (os.environ.get("GROQ_VISION_MODELS") or
                      "meta-llama/llama-4-scout-17b-16e-instruct,meta-models/muse-spark-open,"
                      "meta-llama/llama-4-maverick-17b-128e-instruct").split(",") if m.strip()]
# најновите Tripo модели прво (H3.5, H3.1); ако некој не е прифатен, се користи стандардниот. Празно = стандарден.
_TMV = os.environ.get("TRIPO_MODEL_VERSIONS")
TRIPO_MODEL_VERSIONS = [m.strip() for m in (_TMV if _TMV is not None else "v3.5-20261108,v3.1-20260211").split(",") if m.strip()]
MODEL_TTL_DAYS = _int_env("MODEL_TTL_DAYS", 14)

BED_MM = 300.0          # печатач 30 x 30 cm
MAX_XY_MM = 285.0       # маргина од работ
MIN_H_MM, MAX_H_MM = 15.0, 220.0
MARKUP = 3.0            # цена = цена на пластика x 3
MIN_COST_MKD = 10
MIN_PRICE_MKD = 150
SLICER_REF_DENSITY = 1.24   # PrusaSlicer по подразбирање (PLA)

MATERIALS = {
    "PLA":  {"label": "PLA", "note": "стандардна, лесна за печатење, за декор и прототипови", "price_per_g": 1.5, "density": 1.24},
    "PETG": {"label": "PETG", "note": "поиздржлива, отпорна на влага, до ~70°C", "price_per_g": 1.8, "density": 1.27},
    "ABS":  {"label": "ABS", "note": "отпорна на топлина (~95°C), механички делови", "price_per_g": 1.7, "density": 1.04},
    "TPU":  {"label": "TPU", "note": "флексибилна, за заштитни и меки делови", "price_per_g": 2.6, "density": 1.21},
}
MATERIAL_PRICES_MKD_PER_G = {k: v["price_per_g"] for k, v in MATERIALS.items()}

STAGES = [
    ("understand", "Разбирање на барањето"),
    ("generate", "Генерирање на 3D форма"),
    ("repair", "Поправка и проверка на мрежата"),
    ("slice", "Слајсирање и потпори"),
    ("verify", "Финални проверки"),
]
STAGE_INDEX = {k: i for i, (k, _) in enumerate(STAGES)}

TRIPO_TASK_URL = "https://api.tripo3d.ai/v2/openapi/task"
TRIPO_UPLOAD_URL = "https://api.tripo3d.ai/v2/openapi/upload"
TRIPO_BALANCE_URL = "https://api.tripo3d.ai/v2/openapi/user/balance"

app = FastAPI(title="Model D — AI 3D CAD & Slicer Engine", version=VERSION)

_origins = [o.strip() for o in (os.environ.get("ALLOWED_ORIGINS") or "*").split(",") if o.strip()]
if "*" in _origins:
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["*"],
        allow_headers=["*"],
    )
app.add_middleware(GZipMiddleware, minimum_size=1500)
app.mount("/models", StaticFiles(directory=MODELS_DIR), name="models")

groq_client = AsyncGroq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

ssl_ctx = ssl.create_default_context()
no_proxy_opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    urllib.request.HTTPHandler(),
    urllib.request.HTTPSHandler(context=ssl_ctx),
)
BROWSER_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def log(tag: str, *msg):
    print(f"[{time.strftime('%H:%M:%S')}] [{tag}]", *msg, flush=True)


# ---------------------------------------------------------------- лимити
_hits = defaultdict(deque)


def rate_ok(key: str, limit: int = 30, window: int = 3600) -> bool:
    now = time.time()
    q = _hits[key]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


_day = {"d": "", "n": 0}


def daily_ok() -> bool:
    if MAX_PER_DAY <= 0:
        return True
    today = time.strftime("%Y-%m-%d")
    if _day["d"] != today:
        _day["d"], _day["n"] = today, 0
    if _day["n"] >= MAX_PER_DAY:
        return False
    _day["n"] += 1
    return True


def client_ip(request) -> str:
    fwd = request.headers.get("x-forwarded-for") or ""
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if getattr(request, "client", None) else "x"


def ip_tag(ip: str) -> str:
    return hashlib.sha256(("md5salt" + ip).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- HTTP помошници
def clean_url(raw_url: str) -> str:
    u = str(raw_url).strip()
    m = re.search(r"https?://[^\s\]\)\"']+", u)
    return m.group(0) if m else u.strip("[]()\"' ")


def http_json_request(url: str, headers: dict, payload: dict | None = None, timeout: int = 60) -> dict:
    req = urllib.request.Request(
        clean_url(url),
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"User-Agent": BROWSER_USER_AGENT, "Accept": "application/json", **headers},
        method="POST" if payload is not None else "GET",
    )
    try:
        with no_proxy_opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')[:400]}")


def http_download_bytes(url: str, timeout: int = 90) -> bytes:
    req = urllib.request.Request(clean_url(url), headers={"User-Agent": BROWSER_USER_AGENT, "Accept": "*/*"})
    with no_proxy_opener.open(req, timeout=timeout) as resp:
        return resp.read()


def http_upload_file(url: str, headers: dict, filename: str, content: bytes, content_type: str, timeout: int = 60) -> dict:
    boundary = "----modeld" + uuid.uuid4().hex
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        clean_url(url),
        data=body,
        headers={
            "User-Agent": BROWSER_USER_AGENT,
            "Accept": "application/json",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            **headers,
        },
        method="POST",
    )
    try:
        with no_proxy_opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')[:400]}")


# ---------------------------------------------------------------- геометрија: проверка на квалитет
def component_labels(faces: np.ndarray, n_vertices: int) -> np.ndarray:
    """Етикета на поврзана компонента за секое лице."""
    if len(faces) == 0:
        return np.zeros(0, dtype=int)
    if sparse is None:
        return np.zeros(len(faces), dtype=int)
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_vertices, n_vertices))
    _, lab = connected_components(g, directed=False)
    return lab[faces[:, 0]]


def face_volumes(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0


def drop_debris(vertices: np.ndarray, faces: np.ndarray, min_ratio: float = 0.01):
    """Ги отстранува ситните парчиња што Tripo понекогаш ги остава (помали од 1% од најголемото тело)."""
    if len(faces) == 0:
        return vertices, faces, 0
    lab = component_labels(faces, len(vertices))
    n = int(lab.max()) + 1
    if n <= 1:
        return vertices, faces, 0
    vols = np.abs(np.bincount(lab, weights=face_volumes(vertices, faces), minlength=n))
    if vols.max() <= 0:
        return vertices, faces, 0
    keep_labels = vols >= vols.max() * min_ratio
    keep = keep_labels[lab]
    if keep.all():
        return vertices, faces, 0
    f = faces[keep]
    used, inv = np.unique(f, return_inverse=True)
    return vertices[used], inv.reshape(-1, 3), int((~keep_labels).sum())


def assess_mesh(vertices, faces, watertight: bool, expect_flat: bool = False) -> dict:
    """Проверка дали обликот е разумен за печатење. Враќа метрики, проблеми и оценка."""
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces, dtype=int)
    issues = []
    if len(f) == 0 or len(v) == 0:
        return {"dims": [0, 0, 0], "volume_cm3": 0.0, "issues": [{"id": "empty", "severity": "fail", "text": "Празна мрежа."}],
                "score": 0, "hard_fail": True, "overhang_pct": 0.0, "components": 0, "watertight": False}
    mn, mx = v.min(axis=0), v.max(axis=0)
    dims = mx - mn
    max_xy = float(max(dims[0], dims[1]))
    z = float(dims[2])
    vol = float(abs(face_volumes(v, f).sum()))

    if max(dims) < 10.0:
        issues.append({"id": "tiny", "severity": "fail", "text": "Моделот е премногу мал."})
    if vol < 50.0:
        issues.append({"id": "no_volume", "severity": "fail", "text": "Моделот нема волумен (рамна површина)."})
    if not expect_flat and z < max(3.0, 0.1 * max_xy) and max(dims) >= 10.0:
        issues.append({"id": "too_flat", "severity": "fail", "text": "Облик е премногу рамен/тенок, не е целосна 3D форма."})

    lab = component_labels(f, len(v))
    n_comp = int(lab.max()) + 1 if len(lab) else 0
    if n_comp > 1:
        vols = np.abs(np.bincount(lab, weights=face_volumes(v, f), minlength=n_comp))
        order = np.argsort(-vols)
        big = [int(i) for i in order if vols[i] >= 0.02 * vols[order[0]]]
        boxes = {}
        for i in big:
            vi = v[np.unique(f[lab == i])]
            boxes[i] = (vi.min(axis=0), vi.max(axis=0))
        floating = 0
        for i in big[1:]:
            lo, hi = boxes[i]
            if lo[2] - mn[2] <= 2.0:
                continue  # стои на плочата
            touches = False
            for j in big:
                if j == i:
                    continue
                lo2, hi2 = boxes[j]
                if np.all(lo - 1.0 <= hi2) and np.all(hi + 1.0 >= lo2):
                    touches = True
                    break
            if not touches:
                floating += 1
        if floating:
            issues.append({"id": "floating", "severity": "fail", "text": f"{floating} дел(ови) лебдат во воздух, не се спојени со моделот."})
        if len(big) > 1 and not floating:
            issues.append({"id": "multi_body", "severity": "warn", "text": f"Моделот е составен од {len(big)} одделни тела."})

    if not watertight:
        issues.append({"id": "not_watertight", "severity": "warn", "text": "Мрежата не е целосно затворена."})

    # надвиси (површини што гледаат надолу под ~45°, не на плочата)
    tri = v[f]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(nrm, axis=1) / 2.0
    safe = np.where(area > 1e-12, area * 2.0, 1.0)
    nz = nrm[:, 2] / safe
    zmin_face = tri[:, :, 2].min(axis=1)
    over = (nz < -0.7071) & (zmin_face > mn[2] + 0.6)
    tot = float(area.sum()) or 1.0
    overhang_pct = round(float(area[over].sum()) / tot * 100.0, 1)

    fails = sum(1 for i in issues if i["severity"] == "fail")
    warns = sum(1 for i in issues if i["severity"] == "warn")
    return {
        "dims": [round(float(x), 1) for x in dims],
        "volume_cm3": round(vol / 1000.0, 2),
        "issues": issues,
        "score": max(0, 100 - 40 * fails - 10 * warns),
        "hard_fail": fails > 0,
        "overhang_pct": overhang_pct,
        "components": n_comp,
        "watertight": bool(watertight),
    }


# ---------------------------------------------------------------- цена и материјали
def parse_print_minutes(s: str) -> int:
    """'1d 2h 16m 3s' -> минути."""
    if not s:
        return 0
    tot = 0.0
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([dhms])", s):
        n = float(num)
        tot += n * {"d": 1440, "h": 60, "m": 1, "s": 1 / 60}[unit]
    return int(round(tot))


def format_minutes(m: int) -> str:
    h, mm = divmod(int(m), 60)
    return f"{h}h {mm}m" if h else f"{mm}m"


def material_table(grams_ref: float) -> dict:
    """Грамажа и цена по материјал. Слајсерот брои со густина на PLA, па другите се коригираат."""
    out = {}
    for name, info in MATERIALS.items():
        g = grams_ref * info["density"] / SLICER_REF_DENSITY
        cost = max(round(g * info["price_per_g"]), MIN_COST_MKD)
        out[name] = {
            "grams": round(g, 1),
            "cost_mkd": int(cost),
            "price_mkd": int(max(round(cost * MARKUP), MIN_PRICE_MKD)),
        }
    return out


def estimate_grams(volume_cm3: float) -> float:
    """Груба проценка кога слајсерот не работи (обвивка + 20% пополнување)."""
    return max(round(volume_cm3 * SLICER_REF_DENSITY * 0.45, 1), 1.5)


STYLE_LABEL = {"organic": "органски (дрво)", "snug": "прилепени (snug)", "basic": "мрежа"}


def build_tips(assess: dict, supports, support_info: dict | None, mode: str) -> list:
    tips = []
    pct = (support_info or {}).get("pct", 0) if supports else 0
    if pct >= 30:
        tips.append("Потпорите се голем дел од пластиката. Ако предметот се подели на два дела или се сврти, "
                    "печатењето е поевтино и површината почиста. Оператор го проверува ова пред печатење.")
    elif supports and pct >= 12:
        tips.append("Потпорите се отстрануваат рачно; на тие места површината може да е малку погруба.")
    if (assess or {}).get("overhang_pct", 0) >= 25 and not supports:
        tips.append("Има стрмни надвиси. Слајсерот ги проценил како печатливи без потпори.")
    return tips


def build_checks(assess: dict, slicer_ok: bool, supports_n: int, dims, is_fallback: bool, slicer_err: str = "",
                 dim_report: dict | None = None, mode: str = "tripo", support_info: dict | None = None,
                 vision: dict | None = None, subject_mk: str = "") -> list:
    ids = {i["id"] for i in assess["issues"]}
    fits = max(dims[0], dims[1]) <= BED_MM and dims[2] <= BED_MM
    checks = [
        {"id": "watertight", "label": "Затворена мрежа (watertight)", "ok": "not_watertight" not in ids,
         "detail": "Нема дупки." if "not_watertight" not in ids else "Има отворени рабови, потребен е преглед."},
        {"id": "bed", "label": "Се вклопува на плочата 30 × 30 cm", "ok": fits,
         "detail": f"{dims[0]} × {dims[1]} × {dims[2]} mm"},
        {"id": "shape", "label": "Цврста 3D форма", "ok": not ({"too_flat", "no_volume", "tiny"} & ids),
         "detail": "Облик со волумен." if not ({"too_flat", "no_volume", "tiny"} & ids) else "Облик е премногу тенок или мал."},
        {"id": "floating", "label": "Нема лебдечки делови", "ok": "floating" not in ids,
         "detail": "Сите делови се спојени." if "floating" not in ids else "Некои делови не се спојени."},
        {"id": "slicer", "label": "Слајсер (PrusaSlicer)", "ok": bool(slicer_ok),
         "detail": "G-code е создаден." if slicer_ok else ("Не успеа" + (f": {slicer_err[-120:]}" if slicer_err else "") + ". Грамажата е проценка.")},
        {"id": "supports", "label": "Потпори", "ok": None,
         "detail": ((f"Потребни: околу {support_info['g']:g} g ({support_info['pct']}% од пластиката), "
                     f"тип {STYLE_LABEL.get(support_info.get('style'), 'автоматски')}. Се отстрануваат рачно."
                     if support_info else "Автоматски потпори.") if supports_n else
                    ("Не се потребни." if slicer_ok else "Непознато без слајсер."))},
    ]
    if vision:
        what = f"„{subject_mk}“" if subject_mk else "побараниот предмет"
        if vision.get("match"):
            checks.insert(0, {"id": "subject", "label": "Личи на побараното (AI проверка)", "ok": True,
                              "detail": f"AI го прегледа моделот и потврди дека личи на {what}."})
        else:
            checks.insert(0, {"id": "subject", "label": "Личи на побараното (AI проверка)",
                              "ok": False if _vision_bad(vision) else None,
                              "detail": f"AI не е сигурен дека моделот личи на {what}"
                                        + (f" (изгледа како: {vision.get('seen')})" if vision.get("seen") else "")
                                        + ". Прегледај го пред нарачка."})
    if dim_report and dim_report.get("checked"):
        req_s = " × ".join(f"{a['requested']:g}" for a in dim_report["axes"])
        act_s = " × ".join(f"{a['actual']:g}" for a in dim_report["axes"])
        axes_s = "×".join(a["axis"] for a in dim_report["axes"])
        fits_box = all(a["actual"] <= a["requested"] + 0.5 for a in dim_report["axes"])
        if dim_report["ok"]:
            checks.insert(0, {"id": "dims", "label": "Точни димензии" + (" (CAD)" if mode == "cad" else ""), "ok": True,
                              "detail": f"Бараше {req_s} mm ({axes_s}), добиено {act_s} mm "
                                        f"(отстапување до {dim_report['max_error_mm']} mm)."})
        elif mode != "cad" and fits_box:
            checks.insert(0, {"id": "dims", "label": "Димензии (собира во бараната големина)", "ok": None,
                              "detail": f"Бараше до {req_s} mm ({axes_s}), добиено {act_s} mm. Органскиот облик е скалиран "
                                        "без деформирање; за точни мерки на секоја оска опиши го како технички дел."})
        else:
            checks.insert(0, {"id": "dims", "label": "Точни димензии", "ok": False,
                              "detail": f"Бараше {req_s} mm ({axes_s}), добиено {act_s} mm. Провери пред нарачка."})
    if is_fallback:
        checks.insert(0, {"id": "fallback", "label": "AI генераторот", "ok": False,
                          "detail": "Не успеа. Ова е упростен облик, не она што го опиша."})
    return checks


def build_result(*, model_id, ai_data, grams_ref, print_time_str, dims, watertight, slicer_ok, slicer_err,
                 supports, is_fallback, assess, tripo_prompt="", attempts=1, note="", dim_report=None,
                 mode="tripo", support_info=None, support_cols=None, print_dims=None, rotated="",
                 debug=None, vision=None, subject_mk="") -> dict:
    support_cols = support_cols or []
    sup_n = len(supports) + len(support_cols)
    mats = material_table(grams_ref)
    rec = ai_data.get("recommended_material")
    rec = rec if rec in MATERIALS else "PLA"
    minutes = parse_print_minutes(print_time_str)
    if minutes <= 0:
        minutes = max(int(grams_ref * 3.5), 12)
        print_time_str = format_minutes(minutes)
    is_estimate = not slicer_ok
    msgs = []
    if is_fallback:
        msgs.append("⚠ AI генераторот не успеа, па ова е упростен облик. Пробај повторно.")
    if not watertight:
        msgs.append("⚠ Мрежата не е целосно затворена, потребен е преглед од оператор пред печатење.")
    if is_estimate:
        msgs.append("⚠ Слајсерот не успеа: грамажата, времето и цената се груба проценка.")
    if not msgs:
        msgs.append("✔ Моделот е затворен, слајсиран и спремен за печатење.")
    if note:
        msgs.append(note)
    return {
        "status": "ready",
        "model_id": model_id,
        "stl_url": f"/models/{model_id}_verified.stl",
        "gcode_url": f"/models/{model_id}.gcode" if slicer_ok else None,
        "supports": supports,
        "message": " ".join(msgs),
        "recommended_material": rec,
        "material_reason": ai_data.get("material_reason") or "Оптимален материјал според намената.",
        "slicer_settings": ai_data.get("slicer_settings") or {
            "layer_height": "0.20 mm", "infill": "20%", "walls": "3 периметри", "supports": "Auto",
            "adhesion": "Brim 5 mm",
        },
        "tripo_prompt": tripo_prompt,
        "prices": mats,
        "stats": {
            "grams": mats[rec]["grams"],
            "print_time": print_time_str,
            "print_minutes": minutes,
            "material_cost_mkd": mats[rec]["cost_mkd"],
            "selling_price_mkd": mats[rec]["price_mkd"],
            "is_watertight": bool(watertight),
            "repair_status": "ok" if (watertight and slicer_ok and not is_fallback) else "needs_review",
            "is_fallback": bool(is_fallback),
            "is_estimate": is_estimate,
            "slicer_ok": bool(slicer_ok),
            "attempts": attempts,
            "overhang_pct": assess.get("overhang_pct", 0.0),
            "dimensions_mm": [round(float(x), 1) for x in dims],
            "requested_dims_mm": (dim_report or {}).get("requested"),
            "dims_ok": (dim_report or {}).get("ok"),
            "dims_max_error_mm": (dim_report or {}).get("max_error_mm"),
            "generator": mode,
            "print_dims_mm": print_dims or [round(float(x), 1) for x in dims],
            "print_rotated": rotated,
            "support_g": (support_info or {}).get("g", 0.0) if sup_n else 0.0,
            "support_pct": (support_info or {}).get("pct", 0) if sup_n else 0,
            "support_style": (support_info or {}).get("style", ""),
        },
        "support_cell": (support_info or {}).get("cell", 0),
        "support_cols": support_cols,
        "debug": debug or {},
        "tips": build_tips(assess, sup_n, support_info, mode),
        "subject": subject_mk,
        "checks": build_checks(assess, slicer_ok, sup_n, dims, is_fallback, slicer_err, dim_report, mode,
                               support_info, vision, subject_mk),
    }


# ---------------------------------------------------------------- учење од грешки
BASE_AVOID = ["flat", "silhouette", "plate", "relief", "plaque", "2d", "outline", "sticker", "wafer"]
STOPWORDS = set("the a an of on in with and for to from its it is are very small big large single model object clean geometry white clay "
                "printable solid base round standing upright full volumetric figure untextured floating parts no".split())
_RECORDS: dict = {}
_LESSONS: dict = {"avoid_words": [], "good_examples": [], "bad_examples": [], "issue_counts": {}, "total": 0, "ok_rate": None}


def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]{2,}", (text or "").lower())


def update_lessons(records: list) -> dict:
    """Од дневникот на генерирања прави: забранети зборови, добри примери и чести проблеми."""
    tok = defaultdict(lambda: [0, 0])
    issue_counts = Counter()
    good, bad = [], []
    ok_n = 0
    for r in records:
        attempts = r.get("attempts_log") or []
        for idx, a in enumerate(attempts):
            is_bad = not a.get("ok")
            if r.get("rating") == -1 and idx == len(attempts) - 1:
                is_bad = True
            for t in set(tokenize(a.get("prompt", ""))):
                if t in STOPWORDS:
                    continue
                tok[t][0] += 1
                tok[t][1] += 1 if is_bad else 0
            for i in a.get("issues", []):
                issue_counts[i] += 1
        final_ok = bool(r.get("ok")) and r.get("rating") != -1
        ok_n += 1 if final_ok else 0
        ex = {"request": (r.get("user_text") or "")[:120], "prompt": r.get("tripo_prompt", "")[:200]}
        if final_ok and r.get("rating") == 1 and ex["prompt"]:
            good.append(ex)
        elif final_ok and len(attempts) <= 1 and ex["prompt"] and r.get("rating") is None:
            good.append(ex)
        elif not final_ok and ex["prompt"]:
            ex["issues"] = (attempts[-1].get("issues") if attempts else []) or []
            bad.append(ex)
    avoid = sorted([t for t, (n, b) in tok.items() if n >= 6 and b / n >= 0.6 and t not in BASE_AVOID and len(t) >= 3])
    seen, good_u = set(), []
    for ex in reversed(good):
        key = ex["prompt"]
        if key in seen:
            continue
        seen.add(key)
        good_u.append(ex)
        if len(good_u) >= 6:
            break
    return {
        "avoid_words": avoid[:20],
        "good_examples": good_u,
        "bad_examples": bad[-4:],
        "issue_counts": dict(issue_counts.most_common(8)),
        "total": len(records),
        "ok_rate": round(ok_n / len(records), 2) if records else None,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def build_lessons_block(lessons: dict) -> str:
    parts = []
    avoid = BASE_AVOID + [w for w in lessons.get("avoid_words", []) if w not in BASE_AVOID]
    parts.append("Зборови што често даваат лош резултат во tripo_prompt (избегнувај ги, освен ако се суштински за предметот): " + ", ".join(avoid) + ".")
    ex = lessons.get("good_examples") or []
    if ex:
        parts.append("Примери на опис што успеаја (барање -> tripo_prompt):")
        for e in ex[:5]:
            parts.append(f'- "{e["request"]}" -> "{e["prompt"]}"')
    issues = lessons.get("issue_counts") or {}
    labels = {"too_flat": "рамни облици", "floating": "лебдечки делови", "tiny": "премногу мали модели",
              "no_volume": "модели без волумен", "not_watertight": "отворена мрежа"}
    common = [labels[k] for k in issues if k in labels][:3]
    if common:
        parts.append("Чести проблеми досега: " + ", ".join(common) + ". Опиши ги предметите како цврсти, дебели, поврзани 3D форми.")
    return "\nИСКУСТВО ОД ПРЕТХОДНИ ГЕНЕРИРАЊА (автоматски научено):\n" + "\n".join(parts) + "\n"


def sanitize_prompt(prompt: str, avoid_words: list, wants_flat: bool = False) -> str:
    p = str(prompt or "").strip()
    if not wants_flat:
        for w in set(BASE_AVOID + list(avoid_words or [])):
            p = re.sub(rf"\b{re.escape(w)}\b", "", p, flags=re.I)
    p = re.sub(r"\s{2,}", " ", p)
    p = re.sub(r"\s+([,.;:])", r"\1", p)
    p = re.sub(r"([,;])\s*([,;])+", r"\1", p)
    p = p.strip(" ,.;:")
    return p[:300]


def harden_prompt(prompt: str, issues: list) -> tuple:
    """Подобрен опис за нов обид, зависно од тоа што не успеало."""
    extra = "thick chunky solid 3D volume, all parts firmly connected, standing upright on a small round base"
    neg = "flat, thin, 2D, relief, plate, floating parts, fragments"
    p = sanitize_prompt(prompt, [], False)
    return f"{p}, {extra}"[:300], neg


def load_learning():
    global _LESSONS
    recs = {}
    try:
        if os.path.exists(LEARN_LOG):
            with open(LEARN_LOG, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if d.get("feedback"):
                        r = recs.get(d.get("id"))
                        if r is not None:
                            r["rating"] = d.get("rating")
                    elif d.get("id"):
                        recs[d["id"]] = d
    except Exception as e:
        log("LEARN", "load error", e)
    ordered = sorted(recs.values(), key=lambda r: r.get("ts", 0))[-2000:]
    _RECORDS.clear()
    _RECORDS.update({r["id"]: r for r in ordered})
    _LESSONS = update_lessons(ordered)


def _append_learn(d: dict):
    try:
        with open(LEARN_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    except Exception as e:
        log("LEARN", "write error", e)


def record_generation(rec: dict):
    rec["ts"] = int(time.time())
    _RECORDS[rec["id"]] = rec
    _append_learn(rec)
    global _LESSONS
    _LESSONS = update_lessons(list(_RECORDS.values())[-2000:])
    try:
        with open(LESSONS_PATH, "w", encoding="utf-8") as f:
            json.dump(_LESSONS, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


load_learning()

# ---------------------------------------------------------------- упатство за Groq
PURE_CAD_KEYWORDS = [
    "kocka", "коцка", "kvadar", "квадар", "prsten", "прстен", "cilindar", "цилиндар", "plocka", "плочка",
    "cevka", "цевка", "konus", "конус", "podloska", "подлошка", "kapak", "капак",
]

SYSTEM_PROMPT = """
Ти си главен 3D CAD инженер и консултант за 3D печатење на платформата Model D.
Печатачот има плоча 30x30 cm; максимална висина на моделот 220 mm, максимална ширина 285 mm.
ЈАЗИК: корисниците често пишуваат македонски со ЛАТИНИЦА (zh=ж, sh=ш, ch=ч, kj=ќ, gj=ѓ, dz=ѕ, c=ц или ч).
Под таква порака има ред „[истото на кирилица: ...]“ - користи го за да го разбереш значењето.
Зборовите се МАКЕДОНСКИ, не англиски: „karpa“ = карпа = rock (НЕ carpet), „zhelka“ = желка = turtle.
Речник на чести предмети: """ + und.GLOSSARY + """.
Ако не си сигурен што значи зборот за предметот, ПРАШАЈ (needs_info) наместо да погодуваш.

Кога корисникот бара 3D модел, провери дали ги има следните информации:
1. Точни димензии (висина, ширина/дијаметар во mm или cm).
2. Намена / услови на користење (топлина, тежина, надворешна употреба, контакт со течности).
3. Специфични делови (пр. рачка, дупки за штрафови, дебелина на ѕид).
Ако корисникот напишал нереална димензија (над 220 mm), НЕ прашувај повторно: намали ја на 220 mm и спомни го тоа во "note".
Ако корисникот веќе дал предмет и приближна големина, не го испрашувај бесконечно; доволни се предмет + големина, а останатото претпостави го разумно.
За органски/уметнички предмети (животни, фигури, декорации) ЕДНА мерка е доволна (висина или најголема должина): НИКОГАШ не прашувај за ширина, длабочина или распон; другите мерки во dims_mm стави null.
За технички предмети прашај најмногу еднаш, и тоа само за мерка без која делот нема смисла (пр. дијаметар на цевка на која се закачува).

Ако НЕШТО суштинско фали, врати JSON:
{
  "status": "needs_info",
  "message": "Кратко, јасно прашање на македонски за деталите што фалат."
}

Ако СЕ е јасно и физички возможно за печатење, одлучи кој генератор е подобар:
- `"mode": "cad"` (ТОЧНИ мерки до милиметар) за СЕКОЈ функционален, технички или геометриски предмет каде мерките се важни:
  кутии и садови, органајзери, држачи, носачи, куки, сталажи, адаптери, подлошки, дистанцери, капаци, куќишта за електроника,
  саксии, чаши, прстени, цевки, плочки, копчиња, табли со дупки, рачки, делови што треба да се вклопат со нешто друго.
- `"mode": "tripo"` за органски/уметнички облици каде изгледот е поважен од мерките: животни, луѓе, ликови, фигури,
  скулптури, маски, змејови, растенија, декорации со сложени облини.
- Ако не си сигурен, а корисникот дал повеќе од една мерка (Ш × Д × В) или спомнал дупки/штрафови/вклопување -> "cad".

КРИТИЧНИ ПРАВИЛА ЗА `tripo_prompt`:
- Дури и ако корисникот напише долг текст со барања за STEP фајлови, технички цртежи или милиметри, во `tripo_prompt` НИКОГАШ не ги вклучувај тие зборови и НИКОГАШ не ставај бројки!
- `tripo_prompt` МОРА да го именува точниот предмет од првата порака на корисникот (пр. куче, змеј, маска), преведен на англиски. НИКОГАШ генерички збор како "object" или "item". Не го губи предметот кога корисникот само одговара со димензии.
- Описот после двете точки во `tripo_prompt` МОРА да почнува со `subject_en`.
- `subject_mk`: САМО главниот предмет (1-4 збора), со ИСТИТЕ зборови што ги напишал корисникот, на кирилица, без мерки и без придавки како „мал“, „детален“ (пр. „желка на карпа“, „куче“, „држач за телефон“).
- `subject_en`: истиот предмет на англиски, 1-5 збора (пр. "turtle on a rock", "dog", "phone holder").
- НИКОГАШ не користи зборови "flat", "silhouette", "plate", "relief", "plaque", "2D" освен ако корисникот изречно бара рамна плочка. Објектот мора да е полн 3D волумен со вистинска длабочина.
- Напиши САМО краток, чист визуелен опис на самиот 3D објект во 10-20 зборови на англиски.
- Во `target_height_mm` стави ја висината во милиметри (максимум 220.0). За mode "tripo" минимум 15.0; за mode "cad" стави ја точната висина дури и ако е мала (пр. 3 mm) и НЕ пишувај забелешка дека е зголемена.
- Во `dims_mm` стави ги ТОЧНИТЕ надворешни мерки што ги дал корисникот во mm: x = ширина, y = длабочина, z = висина.
  Претвори cm во mm (5 cm = 50). За мерка што корисникот НЕ ја дал стави null (не измислувај).
- Во `cad_brief` (само за mode "cad") напиши на англиски технички опис на делот: секоја карактеристика со големина во mm
  (дебелина на ѕид, дупки и нивен дијаметар/позиција, прегради, заоблување). Ако корисникот не дал дебелина на ѕид, земи 2 mm.
- Во `wants_flat` стави true САМО ако предметот по природа е рамен (подлошка, плочка, значка, држач за картичка); инаку false.

Врати JSON со ТОЧНО овие имиња на полиња:
{
  "status": "ready",
  "mode": "tripo" | "cad",
  "subject_mk": "желка на карпа",
  "subject_en": "turtle on a rock",
  "note": "Опционална кратка забелешка до корисникот (пр. дека висината е намалена на 220 mm), или празно.",
  "recommended_material": "PLA" | "PETG" | "ABS" | "TPU",
  "material_reason": "Објаснување на македонски зошто оваа пластика е најдобра за намената.",
  "slicer_settings": {
    "layer_height": "0.20 mm",
    "infill": "20% (Gyroid / Grid)",
    "walls": "3 периметри (1.2 mm)",
    "supports": "Не се потребни / Auto (Touching buildplate)",
    "nozzle_temp": "210°C",
    "bed_temp": "60°C",
    "print_speed": "50 mm/s",
    "adhesion": "Skirt / Brim 5mm"
  },
  "tripo_prompt": "A full 3D volumetric printable figure, clean geometry, no floating parts, untextured white clay model, standing on a small round base: [краток визуелен опис на англиски]",
  "target_height_mm": 100.0,
  "dims_mm": {"x": 80.0, "y": 60.0, "z": 100.0},
  "wants_flat": false,
  "cad_brief": "Open-top box 80x60x100 mm, 2 mm walls, 2 mm floor, 3 mm rounded vertical corners."
}
Одговори ИСКЛУЧИВО со валиден JSON објект, без никаков дополнителен текст пред или после него.
"""


class ChatRequest(BaseModel):
    history: list[dict]
    service_mode: str = "full"
    printer_bed: str | None = None
    slicer_software: str | None = None


class ImageRequest(BaseModel):
    image: str
    target_height_mm: float = 80.0
    material: str = "PLA"
    service_mode: str = "full"


class FeedbackRequest(BaseModel):
    model_id: str
    rating: int
    reason: str = ""


class OrderRequest(BaseModel):
    model_id: str
    material: str = "PLA"
    customer_name: str
    customer_contact: str
    total_price_mkd: float = 0.0       # се игнорира, цената ја одредува серверот
    service_mode: str = "full"
    quantity: int = 1
    note: str = ""
    consent: bool = False


def norm_service(s: str) -> str:
    s = (s or "").lower()
    return "software" if ("soft" in s or "софт" in s) else "full"


MODEL_ID_RE = re.compile(r"^[0-9a-f]{8}$")


# ---------------------------------------------------------------- Groq
def extract_json_object(text: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        cleaned = cleaned[start:end + 1]
    return json.loads(cleaned)


def clean_history(history: list) -> list:
    out = []
    for m in history[-20:]:
        role = "assistant" if m.get("role") in ("assistant", "model", "ai") else "user"
        content = str(m.get("content", ""))[:1500]
        if content.strip():
            out.append({"role": role, "content": content})
    return out


GROQ_MODELS = [m.strip() for m in (os.environ.get("GROQ_MODELS") or
               "openai/gpt-oss-120b,llama-3.3-70b-versatile,llama-3.1-8b-instant").split(",") if m.strip()]
_DEAD_MODELS: set = set()


def _rate_limited(e: Exception) -> float:
    """Ако грешката е лимит на брзина (429), колку секунди да се чека; инаку 0."""
    msg = str(e).lower()
    if "429" not in msg and "rate limit" not in msg and "rate_limit" not in msg:
        return 0.0
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", msg)
    wait = (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else 8.0
    return min(max(wait, 1.0), 20.0)


async def call_groq(history: list[dict], system: str | None = None, max_tokens: int = 2048,
                    temperature: float = 0.2, timeout: int = 30, info: dict | None = None) -> str:
    """Го пробува најдобриот модел; при лимит (429) чека и пробува ИСТИОТ модел пред да премине на послаб."""
    if system is None:
        system = SYSTEM_PROMPT + build_lessons_block(_LESSONS)
    messages = [{"role": "system", "content": system}] + history
    last_error = None
    for model_name in [m for m in GROQ_MODELS if m not in _DEAD_MODELS]:
        for _try in range(2):
            try:
                completion = await asyncio.wait_for(groq_client.chat.completions.create(
                    model=model_name, messages=messages, temperature=temperature, max_tokens=max_tokens
                ), timeout=timeout)
                content = (completion.choices[0].message.content or "").strip()
                if content:
                    if info is not None:
                        info["model"] = model_name
                    return content
                last_error = f"{model_name}: празен одговор"
                break
            except Exception as e:
                last_error = f"{model_name}: {e}"
                if "model_not_found" in str(e) or "decommission" in str(e).lower():
                    _DEAD_MODELS.add(model_name)   # не го пробувај повторно до рестарт
                    break
                wait = _rate_limited(e)
                log("GROQ", "retry", last_error[:300])
                if wait and _try == 0:
                    await asyncio.sleep(wait)
                    continue
                break
    raise RuntimeError(last_error or "Groq не врати одговор")


# ---------------------------------------------------------------- Tripo
class TripoFatal(RuntimeError):
    """Грешка каде нов обид нема смисла (нема кредити, невалиден клуч)."""


def _tripo_fatal(msg: str) -> bool:
    m = msg.lower()
    return ("2010" in m or "credit" in m or "insufficient" in m or "http 401" in m or "http 403" in m
            or "unauthor" in m or "forbidden" in m)


_TRIPO_BAD_VERSIONS: set = set()
_TRIPO_VERSION_OK = ""


async def tripo_submit(variants: list, headers: dict) -> str:
    global _TRIPO_VERSION_OK
    last = None
    for payload in variants:
        mv = payload.get("model_version", "")
        try:
            res = await asyncio.to_thread(http_json_request, TRIPO_TASK_URL, headers, payload, 30)
        except RuntimeError as e:
            if _tripo_fatal(str(e)):
                raise TripoFatal(str(e))
            if mv:
                _TRIPO_BAD_VERSIONS.add(mv)
                log("TRIPO", "верзијата не е прифатена:", mv, str(e)[:160])
            last = e
            continue
        if res.get("code") == 0:
            _TRIPO_VERSION_OK = mv or "default"
            return res["data"]["task_id"]
        msg = f"Tripo API одби ({res.get('code')}): {res.get('message')}"
        if _tripo_fatal(msg):
            raise TripoFatal(msg)
        if mv:
            _TRIPO_BAD_VERSIONS.add(mv)
            log("TRIPO", "верзијата не е прифатена:", mv, msg[:160])
        last = RuntimeError(msg)
    raise last or RuntimeError("Tripo не прифати барање")


async def generate_with_tripo(payload_base: dict, target_height_mm: float, glb_path: str, extra: dict | None = None,
                              on_wait=None):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {TRIPO_API_KEY}"}
    rich = dict(payload_base)
    rich.update({"texture": False, "pbr": False, "face_limit": TRIPO_FACE_LIMIT})   # печатиме еднобојно: поевтино и побрзо
    if extra:
        rich.update(extra)
    variants = [dict(rich, model_version=v) for v in TRIPO_MODEL_VERSIONS if v not in _TRIPO_BAD_VERSIONS]
    variants += [rich, dict(payload_base)]           # ако верзијата/параметрите се одбијат, пробај основно барање
    task_id = await tripo_submit(variants, headers)

    model_url = None
    t0 = time.time()
    for i in range(130):
        await asyncio.sleep(2 if i < 30 else 3)
        st_res = await asyncio.to_thread(http_json_request, f"{TRIPO_TASK_URL}/{task_id}", headers, None, 25)
        d = st_res.get("data", {}) or {}
        st = d.get("status")
        if on_wait:
            on_wait(int(time.time() - t0), d.get("progress"))
        if st == "success":
            out = d.get("output", {}) or {}
            model_url = out.get("model") or out.get("pbr_model") or out.get("base_model")
            break
        if st in ("failed", "cancelled", "banned", "expired"):
            raise RuntimeError(f"Tripo статус: {st}")
    if not model_url:
        raise RuntimeError("Tripo истече времето (timeout).")

    glb = await asyncio.to_thread(http_download_bytes, model_url, 90)
    with open(glb_path, "wb") as f:
        f.write(glb)
    loaded = trimesh.load(glb_path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    loaded.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return loaded


def scale_to_target(mesh, target_height_mm: float):
    h = mesh.extents[2] if mesh.extents[2] > 0 else 1.0
    mesh.apply_scale(min(max(target_height_mm, MIN_H_MM), MAX_H_MM) / h)
    max_xy = max(mesh.extents[0], mesh.extents[1])
    if max_xy > MAX_XY_MM:
        mesh.apply_scale(MAX_XY_MM / max_xy)
    return mesh


# ---------------------------------------------------------------- CAD (параметарски)
def simple_fallback_mesh(text: str, height: float):
    h = min(max(height, MIN_H_MM), 200.0)
    t = text.lower()
    if any(k in t for k in ("konus", "конус", "elka", "елка")):
        return trimesh.creation.cone(radius=h * 0.35, height=h)
    if any(k in t for k in ("cilindar", "цилиндар", "casa", "чаша")):
        return trimesh.creation.cylinder(radius=h * 0.4, height=h)
    return trimesh.creation.box(extents=[h, h * 0.6, max(h * 0.3, 10.0)])


# ---------------------------------------------------------------- ТОЧЕН CAD: AI пишува код -> проверка на мерки -> AI поправа
_CAD_MEM = cad.CadMemory(CAD_MEMORY_PATH)

CAD_SYSTEM = """You are a senior parametric CAD engineer for 3D printing (FDM, 0.4 mm nozzle).
Write Python code that builds the requested part with EXACT millimetre dimensions,
using ONLY these helper functions (already defined, do NOT import anything):

""" + cad.HELPER_DOC + """
RULES
1. Put every requested dimension in a variable at the top (W, D, H, wall, ...) and build from those variables.
2. The OUTER bounding box of final_mesh must equal the requested X x Y x Z exactly. Nothing may stick out beyond it.
3. Cutters (holes, pockets) must extend at least 1 mm past the faces they cut (no coplanar faces).
4. One connected solid that rests on z = 0. No floating parts. Minimum wall 1.6 mm, minimum feature 1 mm.
5. Keep it printable: flat bottom, avoid overhangs > 45 degrees where possible.
6. Approximate complex details with simple primitives; robustness beats detail.
7. Assign the result to final_mesh. At most 120 lines.
Reply with ONE ```python code block and nothing else."""


def _dims_line(req) -> str:
    parts = [f"{a} = {v} mm" for a, v in zip(("X (width)", "Y (depth)", "Z (height)"), req) if v]
    return ", ".join(parts) if parts else "not given (choose sensible sizes)"


async def _run_cad(code: str):
    return await asyncio.wait_for(asyncio.to_thread(cad.run_script, code), timeout=25)


async def cad_build(job, ai_data, history, req, model_id):
    """AI пишува CAD код, серверот го извршува и ги проверува мерките; при грешка AI добива точна порака и поправа.
    Враќа (mesh, report, code, attempts_log, err)."""
    user_text = " | ".join(m["content"] for m in history if m["role"] == "user")[-1200:]
    brief = str(ai_data.get("cad_brief") or ai_data.get("tripo_prompt") or user_text)[:800]
    system = CAD_SYSTEM + _CAD_MEM.prompt_block(brief)
    convo = [{"role": "user", "content":
              f"Customer request (may be Macedonian): {user_text}\n\nTechnical brief: {brief}\n\n"
              f"Requested outer dimensions: {_dims_line(req)}.\nWrite the code."}]
    attempts_log, best, err = [], None, None
    for attempt in range(1, CAD_MAX_FIXES + 2):
        job["attempt"] = attempt
        set_stage(job, "generate", "Прецизен CAD модел" + (f" (поправка {attempt - 1})" if attempt > 1 else ""))
        try:
            ginfo = {}
            raw = await call_groq(convo, system=system, max_tokens=8000, temperature=0.1, timeout=75, info=ginfo)
        except Exception as e:
            err = e
            attempts_log.append({"mode": "cad", "ok": False, "issues": ["groq_error"]})
            break
        code = cad.extract_code(raw)
        problems, mesh, rep_ = [], None, None
        if not code:
            problems = ["no python code block was found in your reply"]
        else:
            try:
                mesh = await _run_cad(code)
                mesh = repair_mesh(mesh)
                mesh, problems, rep_ = cad.validate(mesh, req, MAX_XY_MM, MAX_H_MM)
            except asyncio.TimeoutError:
                problems = ["the script took too long (too many booleans or loops); simplify it"]
            except Exception as e:
                problems = [f"the script failed: {str(e)[:300]}"]
        attempts_log.append({"mode": "cad", "ok": not problems, "issues": [p[:160] for p in problems], "model": ginfo.get("model"),
                             "max_error_mm": (rep_ or {}).get("max_error_mm")})
        if mesh is not None and (best is None or len(problems) < len(best[3])):
            best = (mesh, rep_, code, problems)
        if not problems:
            _CAD_MEM.add_example(brief, req, code)
            log(model_id, "CAD OK", f"обид {attempt}", (rep_ or {}).get("max_error_mm"))
            return mesh, rep_, code, attempts_log, None
        for p in problems:
            _CAD_MEM.add_error(p)
        log(model_id, "CAD FIX", attempt, problems)
        convo = convo[:1] + [
            {"role": "assistant", "content": f"```python\n{code[:6000]}\n```" if code else raw[:2000]},
            {"role": "user", "content": "The server ran your code and found these problems:\n- " + "\n- ".join(problems) +
             f"\nRequested outer dimensions: {_dims_line(req)}.\nFix the code. Reply with ONE ```python block."},
        ]
    if best:
        mesh, rep_, code, problems = best
        # прифати само ако единствениот проблем е мала грешка во мерките (под 2 mm), а моделот е затворен и цел
        only_dims = all(p.startswith("wrong outer dimensions") for p in problems)
        if only_dims and rep_ and rep_.get("max_error_mm", 99) <= 2.0 and mesh.is_watertight:
            return mesh, rep_, code, attempts_log, None
    return None, None, None, attempts_log, err or RuntimeError("CAD моделот не помина проверка")


_DEAD_VISION: set = set()
_VISION_OK = ""
_VISION_LAST_ERR = ""


async def vision_check(mesh, ctx: dict):
    """Рендер на моделот (2 агли) + Groq vision: дали личи на побараниот предмет?
    Враќа {"match", "confidence", "seen", "model"} или None ако проверката не е достапна."""
    global _VISION_OK, _VISION_LAST_ERR
    subject = (ctx or {}).get("subject_en") or ""
    if not (VISION_CHECK and groq_client and subject):
        return None
    try:
        png = await asyncio.wait_for(asyncio.to_thread(rnd.render_mesh_png, mesh), timeout=40)
    except Exception as e:
        log("VISION", "рендер", e)
        _VISION_LAST_ERR = f"render: {type(e).__name__}: {e}"[:300]
        return None
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    text = (
        "You check AI-generated 3D models before 3D printing. The picture shows ONE model in plain gray from two "
        "angles (left and right halves). No colors or textures - that is expected.\n"
        f"The customer asked for: \"{subject}\".\n"
        f"Original request (may be Macedonian): \"{(ctx.get('user_text') or '')[:300]}\".\n"
        f"Does the overall shape clearly represent \"{subject}\"? Judge the main body and main parts, not small details.\n"
        'Answer ONLY with JSON: {"match": true or false, "confidence": 0.0-1.0, '
        '"seen": "what the shape actually looks like, max 8 English words"}'
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": text},
                                             {"type": "image_url", "image_url": {"url": url}}]}]
    for model in [m for m in GROQ_VISION_MODELS if m not in _DEAD_VISION]:
        try:
            comp = await asyncio.wait_for(groq_client.chat.completions.create(
                model=model, messages=messages, temperature=0, max_tokens=200), timeout=40)
            d = extract_json_object(comp.choices[0].message.content or "")
            m = d.get("match")
            if isinstance(m, str):
                m = m.strip().lower() in ("true", "yes", "да")
            try:
                conf = float(d.get("confidence", 0.5))
            except (TypeError, ValueError):
                conf = 0.5
            _VISION_OK = model
            return {"match": bool(m), "confidence": round(max(0.0, min(conf, 1.0)), 2),
                    "seen": str(d.get("seen") or "")[:80], "model": model}
        except Exception as e:
            msg = str(e).lower()
            log("VISION", model, str(e)[:200])
            _VISION_LAST_ERR = f"{model}: {type(e).__name__}: {e}"[:300]
            if ("not found" in msg or "model_not_found" in msg or "decommission" in msg or "does not support" in msg
                    or "not supported" in msg or "invalid_request" in msg or "400" in msg):
                _DEAD_VISION.add(model)
            wait = _rate_limited(e)
            if wait:
                await asyncio.sleep(min(wait, 8))
    return None


def _vision_bad(vis) -> bool:
    return bool(vis) and vis.get("match") is False and vis.get("confidence", 0) >= 0.6


def fit_tripo_mesh(mesh, target_h, req, exact=False):
    """Tripo: ако има зададено ширина/длабочина -> собери во бараната кутија; инаку по висина.
    exact=True (технички дел каде CAD не успеал): истегни точно на бараните мерки."""
    if req and (req[0] or req[1]):
        mesh = cad.fit_to_dims(mesh, req, max_stretch=100.0 if exact else 0.12)
        max_xy = max(mesh.extents[0], mesh.extents[1])
        if max_xy > MAX_XY_MM or mesh.extents[2] > MAX_H_MM:
            mesh.apply_scale(min(MAX_XY_MM / max_xy, MAX_H_MM / mesh.extents[2]))
        return mesh
    return scale_to_target(mesh, target_h)


# ---------------------------------------------------------------- поправка на мрежа
MAX_FACES = _int_env("MAX_FACES", 80000)
TRIPO_FACE_LIMIT = _int_env("TRIPO_FACE_LIMIT", 60000)


def repair_mesh(mesh):
    """Отстранува остатоци, затвора дупки, нормали, па pymeshfix ако треба."""
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    try:
        v, f, dropped = drop_debris(np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=int))
        if dropped:
            mesh = trimesh.Trimesh(v, f, process=True)
    except Exception as e:
        log("REPAIR", "debris", e)
    try:
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
    except Exception as e:
        log("REPAIR", "fill/normals", e)
    # Премногу триаголници го забавуваат слајсерот (може да виси). Ако е возможно, поедностави.
    try:
        if len(mesh.faces) > MAX_FACES:
            simp = mesh.simplify_quadric_decimation(face_count=MAX_FACES)
            if len(simp.faces) > 0 and simp.is_watertight == mesh.is_watertight or simp.is_watertight:
                log("REPAIR", f"поедноставен {len(mesh.faces)} -> {len(simp.faces)} триаголници")
                mesh = simp
    except Exception as e:
        log("REPAIR", "simplify", e)
    if not mesh.is_watertight and pymeshfix is not None:
        try:
            v2, f2 = pymeshfix.clean_from_arrays(np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces))
            fixed = trimesh.Trimesh(v2, f2, process=True)
            if len(fixed.faces) > 0 and abs(float(fixed.volume)) > 0:
                mesh = fixed
        except Exception as e:
            log("REPAIR", "pymeshfix", e)
    return mesh


# ---------------------------------------------------------------- слајсер
_slicer_sem = asyncio.Semaphore(1)


SUPPORT_MAX_INSTANCES = _int_env("SUPPORT_MAX_INSTANCES", 16000)


def _support_columns(seg: np.ndarray, layer_z: np.ndarray, layer_h: float, cell: float):
    """Растеризира линиите на потпори во ќелии (cell × cell mm) по слој и ги спојува соседните слоеви
    во вертикални столбови. seg: (N,5) [x1,y1,x2,y2,layer_idx]. Враќа (M,4) [cx, cy, z_bot, z_top]."""
    d = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    n = np.maximum(1, np.ceil(d / (cell * 0.5)).astype(np.int64)) + 1
    idx = np.repeat(np.arange(len(seg)), n)
    start = np.repeat(np.cumsum(n) - n, n)
    t = (np.arange(len(idx)) - start) / np.repeat(n - 1, n)
    xs = seg[idx, 0] + (seg[idx, 2] - seg[idx, 0]) * t
    ys = seg[idx, 1] + (seg[idx, 3] - seg[idx, 1]) * t
    ix = np.floor(xs / cell).astype(np.int64) + 100000
    iy = np.floor(ys / cell).astype(np.int64) + 100000
    li = seg[idx, 4].astype(np.int64)
    key = np.unique((ix * 200000 + iy) * 100000 + li)
    col = key // 100000
    lay = key % 100000
    # нов столб кога се менува ќелијата или има празнина поголема од 2 слоја
    brk = np.ones(len(key), dtype=bool)
    brk[1:] = (col[1:] != col[:-1]) | (lay[1:] - lay[:-1] > 2)
    starts = np.nonzero(brk)[0]
    ends = np.append(starts[1:], len(key)) - 1
    c = col[starts]
    cx = ((c // 200000) - 100000 + 0.5) * cell
    cy = ((c % 200000) - 100000 + 0.5) * cell
    zt = layer_z[lay[ends]]
    zb = np.maximum(0.0, layer_z[lay[starts]] - layer_h)
    return np.column_stack([cx, cy, zb, zt])


def extract_support_segments(gcode_path: str, max_instances: int = 0):
    """Потпорите од G-code за 3D прегледот (центар на плочата = 0,0), како вертикални столбови од ќелии
    [cx, cy, z_bot, z_top] (големина на ќелија во stats["cell"]). Работи за мрежа, snug и органски потпори.
    Враќа (columns, stats)."""
    max_instances = max_instances or SUPPORT_MAX_INSTANCES
    segs = []
    cur_type = ""
    x = y = z = 0.0
    e = 0.0
    rel = False
    sup_e = 0.0
    with open(gcode_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith(";TYPE:"):
                cur_type = line[6:].strip()
                continue
            if line.startswith("M83"):
                rel = True
                continue
            if line.startswith("M82"):
                rel = False
                continue
            if line.startswith("G92") and "E" in line:
                e = 0.0
                continue
            if not (line.startswith("G1") or line.startswith("G0")):
                continue
            nx = ny = nz = ne = None
            for p in line.split(";")[0].split()[1:]:
                try:
                    val = float(p[1:])
                except ValueError:
                    continue
                c = p[0]
                if c == "X": nx = val
                elif c == "Y": ny = val
                elif c == "Z": nz = val
                elif c == "E": ne = val
            de = 0.0
            if ne is not None:
                de = ne if rel else ne - e
            if nz is not None:
                z = nz
            if nx is not None or ny is not None:
                px, py = x, y
                x = nx if nx is not None else x
                y = ny if ny is not None else y
                if de > 0 and cur_type.startswith("Support"):
                    sup_e += de
                    segs.append((px - 150.0, py - 150.0, x - 150.0, y - 150.0, z))
            if ne is not None and not rel:
                e = ne
    grams = sup_e * math.pi * (1.75 / 2.0) ** 2 / 1000.0 * SLICER_REF_DENSITY
    if not segs:
        return [], {"g": round(grams, 1), "cell": 0, "layers": 0}
    arr = np.asarray(segs, dtype=float)
    zs, inv = np.unique(np.round(arr[:, 4], 3), return_inverse=True)
    layer_h = 0.2
    if len(zs) > 2:
        dd = np.diff(zs[1:])
        dd = dd[dd > 0.01]
        if len(dd):
            layer_h = float(np.median(dd))
    seg = np.column_stack([arr[:, :4], inv.astype(float)])
    cols, cell = None, 1.0
    for cell in (1.0, 1.4, 2.0, 2.8, 4.0):
        cols = _support_columns(seg, zs, layer_h, cell)
        if len(cols) <= max_instances:
            break
    if len(cols) > max_instances:
        cols = cols[np.argsort(-(cols[:, 3] - cols[:, 2]))[:max_instances]]   # задржи ги највисоките
    stats = {"g": round(grams, 1), "cell": cell, "layers": int(len(zs))}
    return [[round(float(v), 1) for v in r] for r in cols], stats


SLICER_TIMEOUT = _int_env("SLICER_TIMEOUT", 360)


def _run_group(cmd: list, timeout: int):
    """Стартува процес во своја група и при истек го убива целото стебло (xvfb-run + prusa-slicer)."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, 9)
        except Exception:
            p.kill()
        p.communicate()
        raise RuntimeError(f"слајсерот истече по {timeout}с (премногу сложен модел)")
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


SLICER_VERSION = ""
_SLICER_VT = None            # (major, minor)
_SLICER_PROFILE_OK = ""      # последниот профил што успеал
_SLICER_CAPS = {"organic": 120, "snug": 180}


def _probe_slicer():
    """Ја чита верзијата на PrusaSlicer (за избор на тип на потпори)."""
    global SLICER_VERSION, _SLICER_VT
    if not (shutil.which(SLICER_BIN) or os.path.exists(SLICER_BIN)):
        return
    prefixes = [[]] + ([["xvfb-run", "-a"]] if shutil.which("xvfb-run") else [])
    for pre in prefixes:
        try:
            p = subprocess.run(pre + [SLICER_BIN, "--version"], capture_output=True, text=True, timeout=30,
                               start_new_session=True)
            m = re.search(r"(\d+)\.(\d+)\.(\d+)", (p.stdout or "") + (p.stderr or ""))
            if m:
                SLICER_VERSION = ".".join(m.groups())
                _SLICER_VT = (int(m.group(1)), int(m.group(2)))
                log("SLICER", "верзија", SLICER_VERSION)
                return
        except Exception as e:
            log("SLICER", "version", e)


def _slicer_profiles(big: bool = False) -> list:
    order = ["organic", "snug", "basic"]
    if _SLICER_VT and _SLICER_VT < (2, 6):
        order = ["snug", "basic"]           # органски (дрво) потпори има од 2.6 нагоре
    if big:
        order = [p for p in order if p != "organic"]   # органските се пребавни за многу големи модели
    elif _SLICER_PROFILE_OK in order:
        order = [_SLICER_PROFILE_OK] + [p for p in order if p != _SLICER_PROFILE_OK]
    return order


def _slicer_cmd(stl_path: str, gcode_path: str, profile: str) -> list:
    cmd = [
        SLICER_BIN, "--export-gcode", "--center", "150,150",
        "--bed-shape", "0x0,300x0,300x300,0x300", "--max-print-height", "300",
        "--support-material", "--support-material-auto",
        "--layer-height", "0.2", "--fill-density", "20%",
        "--filament-diameter", "1.75", "--filament-density", str(SLICER_REF_DENSITY),   # без густина слајсерот враќа 0 g
    ]
    if profile in ("organic", "snug"):
        # потпори само под вистински надвиси (>40° од вертикала), со проретчен контакт -> полесно се кршат
        cmd += ["--support-material-style", profile, "--support-material-threshold", "50",
                "--support-material-interface-layers", "2", "--support-material-interface-spacing", "0.2",
                "--support-material-xy-spacing", "60%"]
    cmd += ["-o", gcode_path, stl_path]
    if not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a"] + cmd
    if shutil.which("nice"):
        cmd = ["nice", "-n", "15"] + cmd     # понизок приоритет: сајтот и API остануваат брзи додека се слајсира
    return cmd


async def run_slicer(stl_path: str, gcode_path: str, big: bool = False):
    """Враќа (ok, grams, time_str, error, profile). Пробува органски -> snug -> основни потпори
    (за многу големи модели: snug -> основни, со повеќе време)."""
    global _SLICER_PROFILE_OK
    caps = {"snug": 230} if big else _SLICER_CAPS
    err, used = "", ""
    grams, tstr = 0.0, ""
    t_start = time.time()
    try:
        async with _slicer_sem:
            for profile in _slicer_profiles(big):
                budget = SLICER_TIMEOUT - (time.time() - t_start)
                tmo = int(max(45, min(budget, caps.get(profile, SLICER_TIMEOUT))))
                if os.path.exists(gcode_path):
                    os.remove(gcode_path)
                t0 = time.time()
                try:
                    proc = await asyncio.to_thread(_run_group, _slicer_cmd(stl_path, gcode_path, profile), tmo)
                except RuntimeError as e:          # истек на времето -> пробај поедноставни потпори
                    err = str(e)
                    log("SLICER", profile, "TIMEOUT", tmo)
                    if budget < 60:
                        break
                    continue
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout or "")[-300:].strip()
                    log("SLICER", profile, "STDERR:", err)
                    if time.time() - t0 < 45:      # брза грешка = опцијата не е поддржана
                        continue
                    break
                if not os.path.exists(gcode_path):
                    err = "слајсерот не создаде G-code"
                    continue
                size = os.path.getsize(gcode_path)
                with open(gcode_path, "rb") as f:
                    f.seek(max(0, size - 400000))
                    tail = f.read().decode("latin1")
                g = re.findall(r"filament used \[g\]\s*=\s*([\d.]+)", tail)
                t = re.search(r"estimated printing time \(normal mode\)\s*=\s*([^\r\n]+)", tail)
                grams = float(g[-1]) if g else 0.0
                tstr = t.group(1).strip() if t else ""
                if grams > 0:
                    err, used = "", profile
                    if not big:
                        _SLICER_PROFILE_OK = profile
                    break
                err = "слајсерот не врати грамажа"
    except Exception as e:
        err = str(e)[:300] or e.__class__.__name__
        log("SLICER", "ERROR:", err)
    return (grams > 0 and not err), grams, tstr, err, used


# ---------------------------------------------------------------- задачи (jobs)
JOBS: dict = {}


def new_job(ip: str, kind: str, user_id=None, usage_key=None, title: str = "") -> dict:
    jid = uuid.uuid4().hex[:12]
    job = {"user_id": user_id, "usage_key": usage_key, "title": title, "id": jid, "kind": kind, "status": "processing", "stage": "understand", "stage_index": 0,
           "detail": "", "attempt": 1, "created": time.time(), "updated": time.time(), "ip": ip, "result": None, "message": ""}
    JOBS[jid] = job
    return job


def set_stage(job: dict, key: str, detail: str = ""):
    job["stage"] = key
    job["stage_index"] = STAGE_INDEX.get(key, 0)
    job["detail"] = detail
    job["updated"] = time.time()


def active_jobs_for(ip: str) -> int:
    return sum(1 for j in JOBS.values() if j["ip"] == ip and j["status"] == "processing")


def job_public(job: dict) -> dict:
    base = {
        "job_id": job["id"], "stage": job["stage"], "stage_index": job["stage_index"],
        "stages": [{"key": k, "label": l} for k, l in STAGES], "detail": job["detail"],
        "attempt": job["attempt"], "elapsed_s": int(time.time() - job["created"]),
    }
    if job["status"] == "ready":
        res = dict(job["result"])
        res.update({"job_id": job["id"], "elapsed_s": base["elapsed_s"]})
        return res
    if job["status"] == "failed":
        return {"status": "failed", "job_id": job["id"], "message": job["message"], "elapsed_s": base["elapsed_s"]}
    return {"status": "processing", **base}


def friendly_error(e: Exception) -> str:
    s = str(e)
    if isinstance(e, TripoFatal) or _tripo_fatal(s):
        if "credit" in s.lower() or "2010" in s:
            return "Генераторот моментално не е достапен (нема кредити). Обиди се подоцна."
        return "Генераторот одби пристап. Обиди се подоцна."
    if "timeout" in s.lower() or "истече" in s:
        return "Генерирањето траеше предолго. Пробај повторно со поедноставен опис."
    return "Генерирањето не успеа. Пробај повторно или со друг опис."


async def finalize_model(job, mesh, model_id, ai_data, *, tripo_prompt, attempts_log, user_text, is_fallback,
                         expect_flat, assess=None, note="", req=None, mode="tripo", vision=None, subject_mk=""):
    """Центрирање, STL, слајсер, потпори, резултат, дневник за учење."""
    stl_path = os.path.join(MODELS_DIR, f"{model_id}_verified.stl")
    gcode_path = os.path.join(MODELS_DIR, f"{model_id}.gcode")

    set_stage(job, "repair", "Центрирање на плочата")
    if len(mesh.vertices) == 0 or max(mesh.extents) <= 0.1:
        mesh = trimesh.creation.box(extents=[50.0, 50.0, 20.0])
        is_fallback = True
    design_dims = [round(float(x), 1) for x in mesh.extents]
    dim_rep = cad.dims_report(mesh.extents, req or [None, None, None])
    rotated = ""
    if mode == "cad" and not is_fallback:
        # технички дел: сврти го (по 90°) така што ќе има најмалку надвиси -> помалку потпори
        try:
            mesh, rotated = cad.orient_for_print(mesh, MAX_XY_MM, BED_MM)
            if rotated:
                note = (note + " Свртен е за печатење (" + cad.ORIENT_LABEL.get(rotated, rotated) +
                        "), за да има помалку потпори. Мерките се исти.").strip()
                assess = None
        except Exception as e:
            log(model_id, "ORIENT", e)
    mesh.apply_translation([
        -(mesh.bounds[0][0] + mesh.bounds[1][0]) / 2.0,
        -(mesh.bounds[0][1] + mesh.bounds[1][1]) / 2.0,
        -mesh.bounds[0][2],
    ])
    mesh.export(stl_path)
    if assess is None:
        assess = assess_mesh(mesh.vertices, mesh.faces, bool(mesh.is_watertight), expect_flat)

    set_stage(job, "slice", "PrusaSlicer")
    big = max(float(x) for x in mesh.extents) > 180.0 or assess.get("volume_cm3", 0) > 300.0
    slicer_ok, grams, tstr, slicer_err, slicer_profile = await run_slicer(stl_path, gcode_path, big)
    supports, support_cols, support_info = [], [], None
    if slicer_ok:
        try:
            support_cols, sst = await asyncio.to_thread(extract_support_segments, gcode_path)
            support_info = {"g": sst["g"], "pct": int(round(100.0 * sst["g"] / grams)) if grams > 0 else 0,
                            "cell": sst["cell"], "style": slicer_profile}
        except Exception as e:
            log("SUPPORTS", e)
    if not slicer_ok:
        grams = estimate_grams(assess["volume_cm3"])
        if os.path.exists(gcode_path):
            try:
                os.remove(gcode_path)
            except OSError:
                pass

    set_stage(job, "verify", "Проверка на резултатот")
    result = build_result(
        model_id=model_id, ai_data=ai_data, grams_ref=grams, print_time_str=tstr if slicer_ok else "",
        dims=design_dims, watertight=bool(mesh.is_watertight),
        slicer_ok=slicer_ok, slicer_err=slicer_err, supports=supports, is_fallback=is_fallback,
        assess=assess, tripo_prompt=tripo_prompt, attempts=max(1, len(attempts_log)), note=note,
        dim_report=dim_rep, mode=mode, support_info=support_info, support_cols=support_cols,
        print_dims=[round(float(x), 1) for x in mesh.extents], rotated=rotated, vision=vision, subject_mk=subject_mk,
        debug={"attempts": [{k: a.get(k) for k in ("mode", "ok", "issues", "model", "max_error_mm", "vision", "tripo_version") if k in a}
                            for a in (attempts_log or [])][-8:], "slicer_error": (slicer_err or "")[-200:]},
    )
    try:
        with open(os.path.join(MODELS_DIR, f"{model_id}.meta.json"), "w", encoding="utf-8") as f:
            json.dump({"model_id": model_id, "created": int(time.time()), "prices": result["prices"],
                       "dims": result["stats"]["dimensions_mm"], "is_estimate": result["stats"]["is_estimate"],
                       "recommended": result["recommended_material"]}, f, ensure_ascii=False)
    except Exception as e:
        log("META", e)

    try:
        with open(os.path.join(MODELS_DIR, f"{model_id}.result.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    except Exception as e:
        log("RESULT", e)

    final_ok = (not assess["hard_fail"]) and not is_fallback and slicer_ok
    record_generation({
        "id": model_id, "kind": job["kind"], "user_text": (user_text or "")[:300], "tripo_prompt": tripo_prompt,
        "mode": mode, "dims_ok": dim_rep.get("ok"), "dims_max_error_mm": dim_rep.get("max_error_mm"),
        "ok": final_ok, "score": assess["score"], "fallback": is_fallback, "slicer_ok": slicer_ok,
        "attempts_log": attempts_log, "rating": None,
    })
    return result


async def tripo_attempts(job, base_payload_fn, tripo_prompt, target_h, expect_flat, retries, model_id, req=None,
                         exact=False, vision_ctx=None):
    """Генерира, поправа и оценува (облик + AI вид); повторува ако проверката падне.
    Враќа (best=(mesh, assess, prompt, vision), log, грешка)."""
    attempts_log = []
    best = None
    prompt = tripo_prompt
    extra = None
    glb_path = os.path.join(MODELS_DIR, f"{model_id}.glb")
    for attempt in range(1, retries + 2):
        job["attempt"] = attempt
        set_stage(job, "generate", "Tripo AI" + (f" (нов обид {attempt})" if attempt > 1 else ""))

        def on_wait(sec, prog, job=job):
            job["detail"] = f"Tripo AI · {sec}s" + (f" · {prog}%" if prog is not None else "")
            job["updated"] = time.time()

        try:
            mesh = await generate_with_tripo(base_payload_fn(prompt), target_h, glb_path, extra, on_wait)
        except TripoFatal as e:
            attempts_log.append({"prompt": prompt, "ok": False, "issues": ["tripo_fatal"]})
            log(model_id, "TRIPO FATAL", e)
            return best, attempts_log, e
        except Exception as e:
            attempts_log.append({"prompt": prompt, "ok": False, "issues": ["tripo_error"]})
            log(model_id, "TRIPO ERROR", traceback.format_exc()[-500:])
            if attempt <= retries:
                await asyncio.sleep(2 + attempt * 2)
                continue
            return best, attempts_log, e

        set_stage(job, "repair", "Поправка и проверка на мрежата")
        mesh = repair_mesh(mesh)
        mesh = fit_tripo_mesh(mesh, target_h, req, exact)
        assess = assess_mesh(mesh.vertices, mesh.faces, bool(mesh.is_watertight), expect_flat)
        issue_ids = [i["id"] for i in assess["issues"]]
        vis = None
        if vision_ctx and not assess["hard_fail"]:
            set_stage(job, "repair", "AI проверка: дали личи на побараното")
            vis = await vision_check(mesh, vision_ctx)
        bad_vis = _vision_bad(vis)
        if bad_vis:
            issue_ids = issue_ids + ["subject_mismatch"]
        attempts_log.append({"prompt": prompt, "ok": not assess["hard_fail"] and not bad_vis, "issues": issue_ids,
                             "score": assess["score"], "vision": vis, "tripo_version": _TRIPO_VERSION_OK})
        rank = (not bad_vis, not assess["hard_fail"], assess["score"])
        if best is None or rank > best[4]:
            best = (mesh, assess, prompt, vis, rank)
        if not assess["hard_fail"] and not bad_vis:
            break
        if attempt <= retries:
            if bad_vis:
                subj = vision_ctx.get("subject_en", "")
                log(model_id, "VISION FAIL", repr(vis.get("seen")), "-> нов обид")
                prompt = sanitize_prompt(f"{subj}, a clearly recognizable {subj}, {prompt}", [], expect_flat)
                neg = ", ".join(x for x in (vis.get("seen", ""), "abstract shape, unrelated object, ornament") if x)
            else:
                log(model_id, "GATE FAIL", issue_ids, "-> нов обид")
                prompt, neg = harden_prompt(prompt, issue_ids)
            extra = {"negative_prompt": neg[:300], "model_seed": random.randint(1, 2_000_000)}
    return (best[:4] if best else None), attempts_log, None


async def pipeline_text(job, ai_data, history, service_mode):
    model_id = job["id"][:8]
    user_text = next((m["content"] for m in history if m["role"] == "user"), "")
    full_user = " ".join(m["content"].lower() for m in history if m["role"] == "user")
    try:
        target_h = float(ai_data.get("target_height_mm") or 80.0)
    except (TypeError, ValueError):
        target_h = 80.0
    req = cad.clean_dims(ai_data.get("dims_mm"), MAX_XY_MM, MAX_H_MM)
    if req[2] is None and ai_data.get("target_height_mm"):
        req[2] = round(min(max(target_h, MIN_H_MM), MAX_H_MM), 2)
    expect_flat = bool(ai_data.get("wants_flat"))
    set_stage(job, "understand", "Подготовка на описот")
    # научените зборови се само совет за Groq; автоматски се бришат само основните (flat, silhouette...), за да не се избрише предметот
    tripo_prompt = sanitize_prompt(ai_data.get("tripo_prompt") or ai_data.get("prompt") or "", [], expect_flat)
    if len(tripo_prompt) < 5:
        tripo_prompt = ("3D printable solid model, clean geometry, white clay: " + user_text)[:300]
    subject_en = str(ai_data.get("subject_en") or "").strip()[:80]
    if subject_en:
        sc = und.subject_score("", subject_en, tripo_prompt)
        if sc is not None and sc < 1.0:       # предметот мора да е во описот за Tripo
            tripo_prompt = sanitize_prompt(f"{subject_en}, {tripo_prompt}", [], expect_flat)
    vision_ctx = {"subject_en": subject_en, "subject_mk": str(ai_data.get("subject_mk") or "")[:80],
                  "user_text": " ".join(m["content"] for m in history if m["role"] == "user")[-400:]}

    is_pure_cad = any(k in full_user for k in PURE_CAD_KEYWORDS) and len(full_user) < 90
    want_cad = ai_data.get("mode") == "cad" or is_pure_cad or not TRIPO_API_KEY

    mesh, assess, is_fallback, attempts_log, note, mode, vis = None, None, False, [], "", "tripo", None
    if want_cad:
        mesh, _rep, _code, attempts_log, err = await cad_build(job, ai_data, history, req, model_id)
        if mesh is not None:
            mode = "cad"
        else:
            log(model_id, "CAD -> TRIPO", err)
            if TRIPO_API_KEY:
                note = "Прецизниот CAD модел не успеа, па е користен AI облик скалиран на твоите мерки."
    if mesh is None and TRIPO_API_KEY:
        best, t_log, err = await tripo_attempts(
            job, lambda p: {"type": "text_to_model", "prompt": p}, tripo_prompt, target_h, expect_flat, MAX_RETRIES,
            model_id, req, exact=want_cad, vision_ctx=vision_ctx)
        attempts_log += t_log
        if best:
            mesh, assess, tripo_prompt, vis = best
            if _vision_bad(vis):
                subj = vision_ctx.get("subject_mk") or vision_ctx.get("subject_en")
                note = (note + f" ⚠ AI проверката не е сигурна дека ова личи на „{subj}“. Ако не личи, кликни "
                        "„Нова варијанта“ или опиши го предметот подетално.").strip()
            if assess["hard_fail"]:
                note = (note + " ⚠ Проверката на обликот не помина целосно, прегледај го моделот пред да нарачаш.").strip()
    if mesh is None:
        set_stage(job, "generate", "Упростен облик")
        mesh = repair_mesh(simple_fallback_mesh(full_user, target_h))
        is_fallback = True
        assess = None
    if ai_data.get("note"):
        note = (str(ai_data["note"])[:200] + " " + note).strip()
    return await finalize_model(job, mesh, model_id, ai_data, tripo_prompt=tripo_prompt, attempts_log=attempts_log,
                                user_text=user_text, is_fallback=is_fallback, expect_flat=expect_flat or mode == "cad",
                                assess=assess, note=note, req=req, mode=mode, vision=vis,
                                subject_mk=vision_ctx.get("subject_mk", ""))


async def pipeline_image(job, img_bytes, ftype, ctype, material, height):
    model_id = job["id"][:8]
    set_stage(job, "understand", "Качување на сликата")
    auth = {"Authorization": f"Bearer {TRIPO_API_KEY}"}
    up = await asyncio.to_thread(http_upload_file, TRIPO_UPLOAD_URL, auth, f"image.{ftype}", img_bytes, ctype, 60)
    data = up.get("data") or {}
    token = data.get("image_token") or data.get("file_token")
    if up.get("code") != 0 or not token:
        raise RuntimeError(f"Upload одбиен: {str(up)[:200]}")
    payload = {"type": "image_to_model", "file": {"type": ftype, "file_token": token}}
    best, attempts_log, err = await tripo_attempts(job, lambda p: payload, "image", height, False, 0, model_id)
    if not best:
        raise (err or RuntimeError("Генерирањето од слика не успеа."))
    mesh, assess, _, _vis = best
    ai_data = {"recommended_material": material, "material_reason": "Избрана од корисникот."}
    note = "⚠ Проверката на обликот не помина целосно, прегледај го моделот." if assess["hard_fail"] else ""
    return await finalize_model(job, mesh, model_id, ai_data, tripo_prompt="(од слика)", attempts_log=attempts_log,
                                user_text="(слика/скица)", is_fallback=False, expect_flat=False, assess=assess, note=note)


async def run_job(job, coro):
    try:
        job["result"] = await asyncio.wait_for(coro, timeout=600)
        job["status"] = "ready"
        if job.get("user_id"):
            try:
                await asyncio.to_thread(auth.save_generation, job["user_id"], job["result"], job.get("title", ""), job["kind"])
            except Exception as e:
                log(job["id"], "HISTORY", e)
    except Exception as e:
        if job.get("usage_key"):
            try:
                auth.usage_refund(job["usage_key"])
            except Exception:
                pass
        log(job["id"], "JOB FAILED", traceback.format_exc()[-800:])
        job["status"] = "failed"
        job["message"] = friendly_error(e)
        record_generation({"id": job["id"][:8], "kind": job["kind"], "user_text": "", "tripo_prompt": "", "ok": False,
                           "score": 0, "fallback": False, "slicer_ok": False,
                           "attempts_log": [{"prompt": "", "ok": False, "issues": ["job_failed"]}], "rating": None})
    job["updated"] = time.time()


# ---------------------------------------------------------------- чистење
def cleanup_old_files():
    """Брише стари модели (освен нарачаните) и стари задачи."""
    now = time.time()
    for jid in [j for j, v in JOBS.items() if now - v["updated"] > 3600]:
        JOBS.pop(jid, None)
    ordered = set()
    try:
        if os.path.exists(ORDERS_PATH):
            with open(ORDERS_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        ordered.add(json.loads(line).get("model_id"))
                    except ValueError:
                        pass
    except Exception:
        pass
    limit = MODEL_TTL_DAYS * 86400
    removed = 0
    try:
        for name in os.listdir(MODELS_DIR):
            mid = name.split(".")[0].split("_")[0]
            if mid in ordered:
                continue
            p = os.path.join(MODELS_DIR, name)
            if os.path.isfile(p) and now - os.path.getmtime(p) > limit:
                os.remove(p)
                removed += 1
    except Exception as e:
        log("CLEANUP", e)
    if removed:
        log("CLEANUP", f"избришани {removed} стари фајлови")


async def _periodic_cleanup():
    while True:
        try:
            await asyncio.to_thread(cleanup_old_files)
        except Exception as e:
            log("CLEANUP", e)
        await asyncio.sleep(3600)


@app.on_event("startup")
async def _startup():
    asyncio.create_task(_periodic_cleanup())
    asyncio.create_task(asyncio.to_thread(_probe_slicer))
    log("START", f"Model D v{VERSION} | tripo={bool(TRIPO_API_KEY)} groq={bool(GROQ_API_KEY)} "
                 f"slicer={bool(shutil.which(SLICER_BIN) or os.path.exists(SLICER_BIN))} pymeshfix={pymeshfix is not None}")


# ---------------------------------------------------------------- API
def health_payload():
    return {
        "status": "online", "service": "Model D Backend", "version": VERSION,
        "tripo_enabled": bool(TRIPO_API_KEY), "groq_enabled": bool(GROQ_API_KEY),
        "slicer_found": bool(shutil.which(SLICER_BIN) or os.path.exists(SLICER_BIN)),
        "xvfb_found": bool(shutil.which("xvfb-run")), "pymeshfix": pymeshfix is not None,
        "slicer_version": SLICER_VERSION, "support_style": _SLICER_PROFILE_OK,
        "tripo_version": _TRIPO_VERSION_OK, "vision_model": _VISION_OK, "vision_check": VISION_CHECK,
        "vision_error": _VISION_LAST_ERR, "vision_dead": sorted(_DEAD_VISION),
        "data_persistent": bool(os.environ.get("DATA_DIR")) and os.path.ismount(DATA_DIR),
        "google_enabled": bool(GOOGLE_CLIENT_ID), "mail_configured": auth.mail_configured(),
        "jobs_active": sum(1 for j in JOBS.values() if j["status"] == "processing"),
        "learning_records": len(_RECORDS),
    }


@app.get("/")
def health_check():
    return health_payload()


@app.get("/api/health")
def api_health():
    return health_payload()


@app.get("/api/config")
def api_config():
    return {
        "version": VERSION, "bed_mm": BED_MM, "min_height_mm": MIN_H_MM, "max_height_mm": MAX_H_MM, "markup": MARKUP,
        "min_price_mkd": MIN_PRICE_MKD, "currency": "ден.", "model_ttl_days": MODEL_TTL_DAYS,
        "materials": {k: {"label": v["label"], "note": v["note"], "price_per_g": v["price_per_g"]} for k, v in MATERIALS.items()},
        "stages": [{"key": k, "label": l} for k, l in STAGES],
        "limits": {"guest_per_day": GUEST_PER_DAY, "user_per_day": USER_PER_DAY},
        "auth": {"google_client_id": GOOGLE_CLIENT_ID, "email_enabled": auth.mail_configured(),
                 "require_login": REQUIRE_LOGIN, "require_login_order": REQUIRE_LOGIN_ORDER},
    }


def _admin_ok(token: str) -> bool:
    return bool(ADMIN_TOKEN) and hmac.compare_digest((token or "").encode(), ADMIN_TOKEN.encode())


@app.get("/api/learning")
async def api_learning(token: str = ""):
    if not _admin_ok(token):
        return {"ok": False, "error": "Забранет пристап (постави ADMIN_TOKEN)."}
    return {"ok": True, "lessons": _LESSONS, "records": len(_RECORDS)}


@app.get("/test-tripo")
async def test_tripo_connection(token: str = ""):
    if not _admin_ok(token):
        return {"ok": False, "error": "Забранет пристап (постави ADMIN_TOKEN и повикај /test-tripo?token=...)."}
    if not TRIPO_API_KEY:
        return {"ok": False, "error": "TRIPO_API_KEY не е поставен!"}
    try:
        bal = await asyncio.to_thread(http_json_request, TRIPO_BALANCE_URL,
                                      {"Authorization": f"Bearer {TRIPO_API_KEY}"}, None, 25)
        return {"ok": bal.get("code") == 0, "balance": bal}
    except Exception as e:
        return {"ok": False, "exception": str(e)}


# ---------------------------------------------------------------- корисници: помошници
def current_user(request):
    h = request.headers.get("authorization") or ""
    if h.lower().startswith("bearer "):
        try:
            return auth.session_user(h[7:].strip())
        except Exception:
            return None
    return None


def quota_key(user, ip: str):
    return (f"u:{user['id']}", USER_PER_DAY) if user else (f"g:{ip_tag(ip)}", GUEST_PER_DAY)


def quota_public(key: str, user) -> dict:
    limit = USER_PER_DAY if user else GUEST_PER_DAY
    used = auth.usage_today(key)
    return {"limit": limit, "used": used, "remaining": None if limit <= 0 else max(limit - used, 0)}


def begin_generation(request, ip: str):
    """Проверува најава и лимити. Враќа (user, usage_key, грешка_или_None)."""
    user = current_user(request)
    if REQUIRE_LOGIN and not user:
        return None, None, {"status": "needs_info", "auth_required": True, "message": "Најави се за да направиш модел."}
    key, limit = quota_key(user, ip)
    if not auth.usage_try(key, limit):
        more = "" if user else " Најави се за повеќе."
        return user, key, {"status": "needs_info", "message": f"Го достигна дневниот лимит на генерирања ({limit}).{more}", "auth_required": not user}
    if not daily_ok():
        auth.usage_refund(key)
        return user, key, {"status": "needs_info", "message": "Дневниот лимит на генерирања е достигнат. Пробај утре."}
    return user, key, None


def _err(message: str, **extra) -> dict:
    return {"status": "error", "message": message, **extra}


def _session_ok(user: dict, request) -> dict:
    token = auth.create_session(user["id"], request.headers.get("user-agent") or "")
    return {"status": "ok", "token": token, "user": auth.public_user(user)}


class RegisterReq(BaseModel):
    email: str
    password: str
    name: str = ""
    consent: bool = False


class LoginReq(BaseModel):
    email: str
    password: str


class GoogleReq(BaseModel):
    credential: str


class TokenReq(BaseModel):
    token: str


class EmailReq(BaseModel):
    email: str


class ResetReq(BaseModel):
    token: str
    password: str


class ProfileReq(BaseModel):
    name: str | None = None
    contact: str | None = None


class DeleteReq(BaseModel):
    password: str = ""
    confirm: str = ""


@app.post("/api/auth/register")
async def api_register(req: RegisterReq, request: Request):
    ip = client_ip(request)
    if not rate_ok("reg:" + ip, limit=10):
        return _err("Премногу обиди. Пробај повторно подоцна.")
    email = req.email.strip()
    if not auth.valid_email(email):
        return _err("Внеси валиден email.")
    msg = auth.check_password_rules(req.password, email)
    if msg:
        return _err(msg)
    if not req.consent:
        return _err("Потврди дека ја прифаќаш Политиката за приватност.")
    mail = auth.mail_configured()
    try:
        user = await asyncio.to_thread(auth.create_user, email, req.name, req.password, None, not mail)
    except ValueError:
        ex = auth.get_user_by_email(email)
        if ex and not ex.get("pw_hash") and ex.get("google_sub"):
            return _err("Овој email е регистриран преку Google. Најави се со Google.")
        return _err("Овој email е веќе регистриран. Најави се или постави нова лозинка.")
    if mail:
        sent = await asyncio.to_thread(auth.send_verification, user)
        return {"status": "ok", "verify_required": True, "email": email, "mail_failed": not sent,
                "message": "Испративме линк за потврда на " + email + "." if sent else "Сметката е создадена, но не успеавме да испратиме email. Пробај „Прати повторно“."}
    return _session_ok(user, request)


@app.post("/api/auth/login")
async def api_login(req: LoginReq, request: Request):
    ip = client_ip(request)
    email = req.email.strip().lower()
    keys = ["e:" + email, "i:" + ip]
    if any(auth.login_blocked(k) for k in keys):
        return _err("Премногу погрешни обиди. Пробај повторно за 15 минути.")
    user = auth.get_user_by_email(email)
    good = await asyncio.to_thread(auth.verify_password, req.password[:200], user.get("pw_hash") if user else None)
    if not (user and good):
        for k in keys:
            auth.login_failed(k)
        if user and not user.get("pw_hash") and user.get("google_sub"):
            return _err("Оваа сметка е направена со Google. Најави се со Google или постави лозинка преку „Заборавена лозинка“.")
        return _err("Погрешен email или лозинка.")
    auth.login_ok("e:" + email)
    if not user.get("email_verified") and auth.mail_configured():
        return {"status": "unverified", "email": user["email"], "message": "Потврди го email-от пред да се најавиш. Провери го сандачето (и спам)."}
    return _session_ok(user, request)


@app.post("/api/auth/google")
async def api_google(req: GoogleReq, request: Request):
    if not rate_ok("goo:" + client_ip(request), limit=30):
        return _err("Премногу обиди. Пробај повторно подоцна.")
    try:
        info = await asyncio.to_thread(auth.verify_google_credential, req.credential, GOOGLE_CLIENT_ID)
    except ValueError as e:
        return _err(str(e))
    user = await asyncio.to_thread(auth.login_with_google, info)
    return _session_ok(user, request)


@app.post("/api/auth/verify")
async def api_verify(req: TokenReq, request: Request):
    uid = await asyncio.to_thread(auth.consume_token, req.token, "verify")
    if not uid:
        return _err("Линкот е невалиден или истечен. Побарај нов.")
    auth.mark_verified(uid)
    return _session_ok(auth.get_user(uid), request)


@app.post("/api/auth/resend")
async def api_resend(req: EmailReq, request: Request):
    email = req.email.strip().lower()
    if not auth.mail_rate_ok("rs:" + email) or not rate_ok("rs:" + client_ip(request), limit=10):
        return _err("Премногу барања. Пробај повторно подоцна.")
    user = auth.get_user_by_email(email)
    if user and not user.get("email_verified") and auth.mail_configured():
        await asyncio.to_thread(auth.send_verification, user)
    return {"status": "ok", "message": "Ако сметката постои и не е потврдена, испративме нов линк."}


@app.post("/api/auth/forgot")
async def api_forgot(req: EmailReq, request: Request):
    if not auth.mail_configured():
        return _err("Ресетирањето на лозинка не е достапно додека не се подеси email на серверот.")
    email = req.email.strip().lower()
    if not auth.mail_rate_ok("fg:" + email) or not rate_ok("fg:" + client_ip(request), limit=10):
        return _err("Премногу барања. Пробај повторно подоцна.")
    user = auth.get_user_by_email(email)
    if user:
        await asyncio.to_thread(auth.send_reset, user)
    return {"status": "ok", "message": "Ако постои сметка со тој email, испративме линк за нова лозинка."}


@app.post("/api/auth/reset")
async def api_reset(req: ResetReq, request: Request):
    msg = auth.check_password_rules(req.password)
    if msg:
        return _err(msg)
    uid = await asyncio.to_thread(auth.consume_token, req.token, "reset")
    if not uid:
        return _err("Линкот е невалиден или истечен. Побарај нов.")
    await asyncio.to_thread(auth.set_password, uid, req.password)
    auth.mark_verified(uid)
    auth.delete_all_sessions(uid)
    return {"status": "ok", "message": "Лозинката е сменета. Најави се со новата лозинка."}


@app.post("/api/auth/logout")
async def api_logout(request: Request):
    h = request.headers.get("authorization") or ""
    if h.lower().startswith("bearer "):
        auth.delete_session(h[7:].strip())
    return {"status": "ok"}


@app.get("/api/me")
async def api_me(request: Request):
    user = current_user(request)
    if not user:
        return {"status": "unauthorized"}
    key, _ = quota_key(user, client_ip(request))
    return {"status": "ok", "user": auth.public_user(user), "quota": quota_public(key, user)}


@app.post("/api/me/profile")
async def api_profile(req: ProfileReq, request: Request):
    user = current_user(request)
    if not user:
        return {"status": "unauthorized"}
    auth.update_profile(user["id"], req.name, req.contact)
    return {"status": "ok", "user": auth.public_user(auth.get_user(user["id"]))}


@app.post("/api/me/delete")
async def api_delete_me(req: DeleteReq, request: Request):
    user = current_user(request)
    if not user:
        return {"status": "unauthorized"}
    if req.confirm != "DELETE":
        return _err("Напиши DELETE за да потврдиш.")
    if user.get("pw_hash") and not await asyncio.to_thread(auth.verify_password, req.password[:200], user["pw_hash"]):
        return _err("Погрешна лозинка.")
    await asyncio.to_thread(auth.delete_user, user["id"])
    return {"status": "ok", "message": "Сметката е избришана."}


@app.get("/api/me/export")
async def api_export_me(request: Request):
    user = current_user(request)
    if not user:
        return {"status": "unauthorized"}
    return {"status": "ok", "data": await asyncio.to_thread(auth.export_user, user["id"])}


@app.get("/api/history")
async def api_history(request: Request):
    user = current_user(request)
    if not user:
        return {"status": "unauthorized"}
    items = await asyncio.to_thread(auth.list_generations, user["id"])
    for it in items:
        it["available"] = os.path.exists(os.path.join(MODELS_DIR, f"{it['model_id']}.result.json"))
    return {"status": "ok", "items": items}


@app.get("/api/history/{model_id}")
async def api_history_item(model_id: str, request: Request):
    user = current_user(request)
    if not user:
        return {"status": "unauthorized"}
    if not MODEL_ID_RE.match(model_id) or auth.generation_owner(model_id) != user["id"]:
        return _err("Моделот не е пронајден.")
    path = os.path.join(MODELS_DIR, f"{model_id}.result.json")
    if not os.path.exists(path):
        return {"status": "expired", "message": f"Овој модел е избришан (се чуваат {MODEL_TTL_DAYS} дена)."}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/orders/mine")
async def api_orders_mine(request: Request):
    user = current_user(request)
    if not user:
        return {"status": "unauthorized"}
    return {"status": "ok", "items": await asyncio.to_thread(auth.list_orders, user["id"])}


CONFIRM_PREFIX = "Да проверам дека добро разбрав:"


async def ask_groq_json(groq_history: list):
    """Groq -> JSON. Враќа (ai_data, raw, грешка_за_корисникот_или_None)."""
    try:
        raw = await call_groq(groq_history)
    except Exception:
        log("GROQ", traceback.format_exc()[-400:])
        return {}, "", {"status": "needs_info", "message": "AI асистентот моментално не е достапен. Пробај повторно за малку."}
    try:
        return extract_json_object(raw), raw, None
    except Exception:
        log("GROQ", "невалиден JSON:", raw[:300])
        return {}, raw, {"status": "needs_info", "message": "Не го разбрав барањето. Опиши го предметот и големината малку поинаку."}


def understood_text(ai_data: dict) -> str:
    """Кратко: што разбрал AI (се прикажува веднаш во чатот)."""
    subj = str(ai_data.get("subject_mk") or "").strip()
    req = cad.clean_dims(ai_data.get("dims_mm"), MAX_XY_MM, MAX_H_MM)
    if req[0] and req[1] and req[2]:
        size = f"{req[0]:g} × {req[1]:g} × {req[2]:g} mm"
    elif req[2] or ai_data.get("target_height_mm"):
        try:
            size = f"висина {float(req[2] or ai_data.get('target_height_mm')):g} mm"
        except (TypeError, ValueError):
            size = ""
    else:
        size = ", ".join(f"{a} {v:g} mm" for a, v in zip(("ширина", "длабочина", "висина"), req) if v)
    how = "прецизен CAD (точни мерки)" if ai_data.get("mode") == "cad" else "AI облик"
    return " · ".join(x for x in (subj[:80], size, how) if x)


@app.post("/api/generate")
async def generate_3d(req: ChatRequest, request: Request):
    ip = client_ip(request)
    if not rate_ok("chat:" + ip, limit=60):
        return {"status": "needs_info", "message": "Премногу барања од оваа адреса. Пробај повторно подоцна."}
    if not groq_client:
        return {"status": "needs_info", "message": "Серверот не е конфигуриран (нема GROQ_API_KEY)."}
    history = clean_history(req.history)
    if not history or history[-1]["role"] != "user":
        return {"status": "needs_info", "message": "Напиши што сакаш да се направи."}
    groq_history = [{"role": m["role"], "content": und.with_cyr_hint(m["content"]) if m["role"] == "user" else m["content"]}
                    for m in history]
    ai_data, raw, err = await ask_groq_json(groq_history)
    if err:
        return err
    if ai_data.get("status") == "needs_info":
        return {"status": "needs_info", "message": str(ai_data.get("message") or "Дај ми повеќе детали.")}

    # ПРОВЕРКА: дали предметот што го разбрал AI е од зборовите на корисникот (пр. „zhelka na karpa“ != carpet hook)
    user_all = " ".join(m["content"] for m in history if m["role"] == "user")
    confirmed = any(m["role"] == "assistant" and m["content"].startswith(CONFIRM_PREFIX) for m in history)
    score = und.subject_score(ai_data.get("subject_mk", ""), ai_data.get("subject_en", ""), user_all)
    if not confirmed and score is not None and score < und.SUBJECT_OK:
        log("UNDERSTAND", "несовпаѓање", repr(ai_data.get("subject_mk")), repr(ai_data.get("subject_en")), round(score, 2),
            "| корисник:", user_all[:160])
        fix = (f"ПРОВЕРКА НА СЕРВЕРОТ: корисникот напиша: «{user_all[:600]}»"
               + (f" (на кирилица: «{und.latin_to_cyr(user_all[:600])}»)" if und.looks_latin_mk(user_all) else "")
               + f". Твојот предмет „{ai_data.get('subject_mk', '')}“ / \"{ai_data.get('subject_en', '')}\" НЕ е од неговите зборови. "
               "Прочитај повторно (зборовите се македонски) и врати го истиот JSON со точниот предмет. "
               "subject_mk мора да ги користи зборовите на корисникот.")
        ai2, raw2, err2 = await ask_groq_json(groq_history + [{"role": "assistant", "content": raw[:2000]},
                                                               {"role": "user", "content": fix}])
        if not err2 and ai2.get("status") == "needs_info":
            return {"status": "needs_info", "message": str(ai2.get("message") or "Дај ми повеќе детали.")}
        score2 = und.subject_score(ai2.get("subject_mk", ""), ai2.get("subject_en", ""), user_all) if not err2 else None
        if not err2 and (score2 is None or score2 >= und.SUBJECT_OK):
            ai_data = ai2
        else:
            guess = (ai2 if not err2 else ai_data).get("subject_mk") or ai_data.get("subject_mk") or "овој предмет"
            return {"status": "needs_info",
                    "message": f"{CONFIRM_PREFIX} дали сакаш „{guess}“? Ако не, напиши го предметот со други зборови (може и на кирилица)."}

    if active_jobs_for(ip) >= 3:
        return {"status": "needs_info", "message": "Веќе имаш неколку генерирања во тек. Почекај да завршат."}
    user, key, gate_err = begin_generation(request, ip)
    if gate_err:
        return gate_err
    title = next((m["content"] for m in history if m["role"] == "user"), "")
    job = new_job(ip, "text", user["id"] if user else None, key, title)
    asyncio.create_task(run_job(job, pipeline_text(job, ai_data, history, norm_service(req.service_mode))))
    return {"status": "processing", "job_id": job["id"], "stages": [{"key": k, "label": l} for k, l in STAGES],
            "quota": quota_public(key, user), "understood": understood_text(ai_data)}


@app.post("/api/generate-image")
async def generate_from_image(req: ImageRequest, request: Request):
    ip = client_ip(request)
    if not rate_ok("img:" + ip, limit=20):
        return {"status": "needs_info", "message": "Премногу барања од оваа адреса. Пробај повторно подоцна."}
    if not TRIPO_API_KEY:
        return {"status": "needs_info", "message": "Серверот не е конфигуриран (нема TRIPO_API_KEY)."}
    try:
        raw = req.image.split(",", 1)[1] if req.image.startswith("data:") else req.image
        img = base64.b64decode(raw)
    except Exception:
        return {"status": "needs_info", "message": "Сликата не може да се прочита."}
    if len(img) > 6 * 1024 * 1024:
        return {"status": "needs_info", "message": "Сликата е преголема (макс. 6 MB)."}
    if img[:8] == b"\x89PNG\r\n\x1a\n":
        ftype, ctype = "png", "image/png"
    elif img[:3] == b"\xff\xd8\xff":
        ftype, ctype = "jpg", "image/jpeg"
    elif img[:4] == b"RIFF" and img[8:12] == b"WEBP":
        ftype, ctype = "webp", "image/webp"
    else:
        return {"status": "needs_info", "message": "Поддржани се само PNG, JPG и WEBP слики."}
    material = req.material if req.material in MATERIALS else "PLA"
    height = min(max(float(req.target_height_mm or 80.0), MIN_H_MM), MAX_H_MM)
    if active_jobs_for(ip) >= 3:
        return {"status": "needs_info", "message": "Веќе имаш неколку генерирања во тек. Почекај да завршат."}
    user, key, gate_err = begin_generation(request, ip)
    if gate_err:
        return gate_err
    job = new_job(ip, "image", user["id"] if user else None, key, "(слика или скица)")
    asyncio.create_task(run_job(job, pipeline_image(job, img, ftype, ctype, material, height)))
    return {"status": "processing", "job_id": job["id"], "stages": [{"key": k, "label": l} for k, l in STAGES], "quota": quota_public(key, user)}


JOB_ID_RE = re.compile(r"^[0-9a-f]{8,32}$")


def load_result(model_id: str):
    if not MODEL_ID_RE.match(model_id or ""):
        return None
    path = os.path.join(MODELS_DIR, f"{model_id}.result.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@app.get("/api/job/{job_id}")
async def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        # серверот се рестартирал: ако моделот веќе е готов, врати го од диск
        res = load_result(job_id[:8]) if JOB_ID_RE.match(job_id) else None
        if res:
            res.update({"job_id": job_id})
            return res
        return {"status": "failed", "lost": True,
                "message": "Задачата не е пронајдена (серверот можеби се рестартирал). Пробај повторно."}
    return job_public(job)


@app.get("/api/model/{model_id}")
async def get_shared_model(model_id: str, request: Request):
    """Јавен линк за споделување (?m=...). Моделите се чуваат MODEL_TTL_DAYS дена."""
    if not rate_ok("share:" + client_ip(request), limit=120):
        return _err("Премногу барања.")
    res = load_result(model_id)
    if not res:
        return {"status": "expired", "message": f"Моделот не постои или е избришан (се чуваат {MODEL_TTL_DAYS} дена)."}
    return res


@app.post("/api/feedback")
async def post_feedback(fb: FeedbackRequest, request: Request):
    if not rate_ok("fb:" + client_ip(request), limit=40):
        return {"status": "error", "message": "Премногу барања."}
    if not MODEL_ID_RE.match(fb.model_id) or fb.rating not in (-1, 1):
        return {"status": "error", "message": "Невалидна оценка."}
    rec = _RECORDS.get(fb.model_id)
    if rec is not None:
        rec["rating"] = fb.rating
        global _LESSONS
        _LESSONS = update_lessons(list(_RECORDS.values())[-2000:])
    _append_learn({"feedback": True, "id": fb.model_id, "rating": fb.rating, "reason": (fb.reason or "")[:200], "ts": int(time.time())})
    return {"status": "ok"}


def _notify_telegram(text: str):
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        return
    try:
        http_json_request(f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage", {"Content-Type": "application/json"},
                          {"chat_id": TELEGRAM_CHAT_ID, "text": text[:3500]}, 15)
    except Exception as e:
        log("TELEGRAM", str(e)[:200])


@app.post("/api/order")
async def create_order(order: OrderRequest, request: Request):
    ip = client_ip(request)
    user = current_user(request)
    if REQUIRE_LOGIN_ORDER and not user:
        return {"status": "error", "auth_required": True, "message": "Најави се за да нарачаш."}
    if not rate_ok("order:" + ip, limit=15):
        return {"status": "error", "message": "Премногу нарачки од оваа адреса. Пробај подоцна."}
    if not order.consent:
        return {"status": "error", "message": "Мора да се согласиш со политиката за приватност."}
    name = order.customer_name.strip()
    contact = order.customer_contact.strip()
    digits = re.sub(r"\D", "", contact)
    if not (2 <= len(name) <= 80):
        return {"status": "error", "message": "Внеси име (2–80 знаци)."}
    if not ("@" in contact or len(digits) >= 7) or len(contact) > 120:
        return {"status": "error", "message": "Внеси валиден телефон или email."}
    if not MODEL_ID_RE.match(order.model_id):
        return {"status": "error", "message": "Невалиден модел."}
    stl = os.path.join(MODELS_DIR, f"{order.model_id}_verified.stl")
    meta_path = os.path.join(MODELS_DIR, f"{order.model_id}.meta.json")
    if not os.path.exists(stl) or not os.path.exists(meta_path):
        return {"status": "error", "message": "Моделот не постои (можеби е истечен). Генерирај го повторно."}
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return {"status": "error", "message": "Податоците за моделот недостасуваат."}
    material = order.material if order.material in MATERIALS else "PLA"
    qty = min(max(int(order.quantity or 1), 1), 50)
    mode = norm_service(order.service_mode)
    unit = int(meta["prices"][material]["price_mkd"])
    total = 0 if mode == "software" else unit * qty
    order_id = "MD-" + time.strftime("%y%m%d") + "-" + uuid.uuid4().hex[:5].upper()
    record = {
        "order_id": order_id, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "model_id": order.model_id,
        "material": material, "quantity": qty, "service_mode": mode, "unit_price_mkd": unit, "total_price_mkd": total,
        "price_is_estimate": bool(meta.get("is_estimate")), "customer_name": name, "customer_contact": contact,
        "note": order.note.strip()[:500], "consent": True, "verified_file": stl,
    }
    with open(ORDERS_PATH, "a", encoding="utf-8") as db:
        db.write(json.dumps(record, ensure_ascii=False) + "\n")
    try:
        await asyncio.to_thread(auth.save_order, record, user["id"] if user else None)
        if user:
            auth.update_profile(user["id"], name=None if user.get("name") else name, contact=contact)
    except Exception as e:
        log("ORDER", "db", e)
    asyncio.create_task(asyncio.to_thread(
        _notify_telegram,
        f"🆕 Нарачка {order_id}\n{name} · {contact}\n{material} × {qty} · {'само фајлови' if mode == 'software' else 'целосна услуга'}\n"
        f"Цена: {total} ден.{' (проценка)' if record['price_is_estimate'] else ''}\nМодел: {order.model_id}\n{record['note']}\n{'Корисник: ' + user['email'] if user else 'Гостин'}"))
    return {
        "status": "confirmed", "order_id": order_id, "price_mkd": total, "service_mode": mode,
        "message": "Нарачката е примена. Ќе те контактираме на оставениот контакт.",
    }
