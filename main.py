import os
import re
import ssl
import json
import uuid
import base64
import time
import shutil
from collections import defaultdict, deque
import math
import asyncio
import subprocess
import traceback
import urllib.request
import urllib.error
import trimesh
import numpy as np
try:
    import pymeshfix
except Exception:
    pymeshfix = None
from groq import AsyncGroq
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Model D — AI 3D CAD & Slicer Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# На Railway: додај Volume (на пр. /data) и постави променлива DATA_DIR=/data, инаку нарачките и моделите се бришат при секој deploy
DATA_DIR = os.environ.get("DATA_DIR", ".")
MODELS_DIR = os.path.join(DATA_DIR, "generated_models")
os.makedirs(MODELS_DIR, exist_ok=True)
app.mount("/models", StaticFiles(directory=MODELS_DIR), name="models")
ADMIN_TOKEN = (os.environ.get("ADMIN_TOKEN") or "").strip()
SLICER_BIN = (os.environ.get("SLICER_BIN") or "prusa-slicer").strip()   # на Windows: целата патека до prusa-slicer-console.exe
MAX_PER_DAY = int(os.environ.get("MAX_PER_DAY") or 60)                  # вкупно генерирања дневно (заштита на Tripo кредити)

_hits = defaultdict(deque)
def rate_ok(ip: str, limit: int = 30, window: int = 3600) -> bool:
    now = time.time()
    q = _hits[ip]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True

_day = {"d": "", "n": 0}
def daily_ok() -> bool:
    today = time.strftime("%Y-%m-%d")
    if _day["d"] != today:
        _day["d"], _day["n"] = today, 0
    if _day["n"] >= MAX_PER_DAY:
        return False
    _day["n"] += 1
    return True

GROQ_API_KEY = (os.environ.get("GROQ_API_KEY") or "").strip()
TRIPO_API_KEY = (os.environ.get("TRIPO_API_KEY") or "").strip()

groq_client = AsyncGroq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# Директен HTTPS + HTTP opener без системски proxy променливи
ssl_ctx = ssl.create_default_context()
no_proxy_opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    urllib.request.HTTPHandler(),
    urllib.request.HTTPSHandler(context=ssl_ctx)
)

BROWSER_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

def clean_url(raw_url: str) -> str:
    u = str(raw_url).strip()
    m = re.search(r"https?://[^\s\]\)\"']+", u)
    return m.group(0) if m else u.strip("[]()\"' ")

def http_json_request(url: str, headers: dict, payload: dict | None = None, timeout: int = 60) -> dict:
    target_url = clean_url(url)
    req_headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "application/json",
        **headers
    }
    data_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        target_url,
        data=data_bytes,
        headers=req_headers,
        method="POST" if payload is not None else "GET"
    )
    try:
        with no_proxy_opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {e.code}: {err_body}")

def http_download_bytes(url: str, timeout: int = 90) -> bytes:
    target_url = clean_url(url)
    req = urllib.request.Request(
        target_url,
        headers={
            "User-Agent": BROWSER_USER_AGENT,
            "Accept": "*/*"
        }
    )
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
            **headers
        },
        method="POST"
    )
    try:
        with no_proxy_opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')}")

MATERIAL_PRICES_MKD_PER_G = {
    "PLA": 1.5,
    "PETG": 1.8,
    "ABS": 1.7,
    "TPU": 2.6
}

PURE_CAD_KEYWORDS = [
    "kocka", "коцка", "kvadar", "квадар", "prsten", "прстен",
    "cilindar", "цилиндар", "plocka", "плочка", "cevka", "цевка",
    "konus", "конус", "podloska", "подлошка", "kapak", "капак"
]

SYSTEM_PROMPT = """
Ти си главен 3D CAD инженер и консултант за 3D печатење на платформата Model D.
Кога корисникот бара 3D модел, провери дали ги има следните информации:
1. Точни димензии (висина, ширина/дијаметар во mm или cm).
2. Намена / услови на користење (топлина, тежина, надворешна употреба, контакт со течности).
3. Специфични делови (пр. рачка, дупки за штрафови, дебелина на ѕид).

Ако НЕШТО фали, врати JSON:
{
  "status": "needs_info",
  "message": "Кратко, јасно прашање на македонски за деталите што фалат."
}

Ако СЕ е јасно и физички возможно за печатење, одлучи кој генератор е подобар:
- Користи `"mode": "tripo"` за 95% од предметите: СЕКОЈ реален, ергономски, уметнички, органски или детален објект (маска за телефон, држач за телефон, новогодишна елка, украс, фигура, животно, скулптура, статуа, играчка, карактер, цвет, автомобил, сноуборд везови, кацига, вазна, чаша со релјеф, резервен дел).
- Користи `"mode": "cad"` ИСКЛУЧИВО за наједноставна геометрија од 1 форма: обичен прстен, цилиндар, коцка, рамна плочка, цевка, конус.

КРИТИЧНИ ПРАВИЛА ЗА `tripo_prompt`:
- Дури и ако корисникот напише долг текст со барања за STEP фајлови, технички цртежи, документација или милиметри, во `tripo_prompt` НИКОГАШ не ги вклучувај тие зборови и НИКОГАШ не ставај бројки!
- `tripo_prompt` МОРА да го именува точниот предмет што го побарал корисникот во првата порака (пр. куче, змеј, маска), преведен на англиски. НИКОГАШ генерички збор како "object" или "item". Не го губи предметот кога корисникот само одговара со димензии.
- НИКОГАШ не користи зборови "flat", "silhouette", "plate", "relief", "plaque", "2D" освен ако корисникот изречно бара рамна плочка. Објектот мора да е полн 3D волумен со вистинска длабочина (пр. куче: целосна 3D фигура на куче што седи).
- Напиши САМО краток, чист визуелен опис на самиот 3D објект во 10-20 зборови на англиски (пр. "A protective smartphone case shell with camera cutout, button openings, and textured grip back").
- Во `cad_script` напиши ИСКЛУЧИВО краток, 100% валиден Python код со `trimesh` кој ја дефинира `final_mesh`.
- Во `target_height_mm` стави ја висината во милиметри (минимум 15.0, максимум 220.0).

Врати JSON со ТОЧНО овие имиња на полиња:
{
  "status": "ready",
  "mode": "tripo" | "cad",
  "message": "Потврда на македонски дека моделот е физички проверен, поправен (Watertight) и подготвен за 3D печатење.",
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
  "cad_script": "final_mesh = trimesh.creation.box(extents=[80.0, 80.0, 100.0])"
}
Одговори ИСКЛУЧИВО со валиден JSON објект, без никаков дополнителен текст пред или после него.
"""

class ChatRequest(BaseModel):
    history: list[dict]
    service_mode: str = "full"
    printer_bed: str | None = None
    slicer_software: str | None = None

class OrderRequest(BaseModel):
    model_id: str
    material: str
    customer_name: str
    customer_contact: str
    total_price_mkd: float

@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "Model D Backend",
        "tripo_enabled": bool(TRIPO_API_KEY),
        "groq_enabled": bool(GROQ_API_KEY),
        "slicer_found": bool(shutil.which(SLICER_BIN) or os.path.exists(SLICER_BIN)),
        "xvfb_found": bool(shutil.which("xvfb-run")),
        "pymeshfix": pymeshfix is not None
    }

@app.get("/test-tripo")
async def test_tripo_connection(token: str = ""):
    if not ADMIN_TOKEN or token != ADMIN_TOKEN:
        return {"ok": False, "error": "Забранет пристап (постави ADMIN_TOKEN и повикај /test-tripo?token=...)."}
    if not TRIPO_API_KEY:
        return {"ok": False, "error": "TRIPO_API_KEY не е поставен во Railway Variables!"}
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {TRIPO_API_KEY}"
    }
    try:
        bal = await asyncio.to_thread(
            http_json_request,
            "https://api.tripo3d.ai/v2/openapi/user/balance",
            headers,
            None,
            25
        )
        task = await asyncio.to_thread(
            http_json_request,
            "https://api.tripo3d.ai/v2/openapi/task",
            headers,
            {"type": "text_to_model", "prompt": "a simple small star ornament"},
            25
        )
        return {
            "ok": task.get("code") == 0,
            "balance": bal,
            "task": task
        }
    except Exception as e:
        return {"ok": False, "exception": str(e)}

def extract_json_object(text: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start:end + 1]
    return json.loads(cleaned)

async def call_groq(history: list[dict]) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history:
        role = "assistant" if m.get("role") in ["assistant", "model", "ai"] else "user"
        messages.append({"role": role, "content": m.get("content", "")})

    groq_models = [
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-120b",
        "llama-3.1-8b-instant"
    ]
    last_error = None

    for model_name in groq_models:
        try:
            completion = await groq_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.2,
                max_tokens=4096
            )
            content = (completion.choices[0].message.content or "").strip()
            if content:
                return content
        except Exception as e:
            last_error = f"{model_name}: {str(e)}"
            print("GROQ MODEL RETRY:", last_error)

    raise RuntimeError(last_error)

async def generate_with_tripo(prompt: str, output_stl_path: str, target_height_mm: float, payload: dict | None = None):
    clean_prompt = str(prompt).strip()[:300]
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {TRIPO_API_KEY}"
    }
    res_data = await asyncio.to_thread(
        http_json_request,
        "https://api.tripo3d.ai/v2/openapi/task",
        headers,
        payload or {"type": "text_to_model", "prompt": clean_prompt},
        30
    )
    if res_data.get("code") != 0:
        raise RuntimeError(f"Tripo API одби ({res_data.get('code')}): {res_data.get('message')}")
    task_id = res_data["data"]["task_id"]

    model_url = None
    for _ in range(100):
        await asyncio.sleep(2)
        status_res = await asyncio.to_thread(
            http_json_request,
            f"https://api.tripo3d.ai/v2/openapi/task/{task_id}",
            headers,
            None,
            25
        )
        s_data = status_res.get("data", {})
        st = s_data.get("status")
        if st == "success":
            out = s_data.get("output", {})
            model_url = out.get("model") or out.get("pbr_model") or out.get("base_model")
            break
        elif st in ["failed", "cancelled", "banned"]:
            raise RuntimeError(f"Tripo статус: {st}")

    if not model_url:
        raise RuntimeError("Tripo истече времето (timeout).")

    glb_path = output_stl_path.replace(".stl", ".glb")
    glb_bytes = await asyncio.to_thread(http_download_bytes, model_url, 90)
    with open(glb_path, "wb") as f:
        f.write(glb_bytes)

    loaded = trimesh.load(glb_path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))

    rot_x = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    loaded.apply_transform(rot_x)

    current_height = loaded.extents[2] if loaded.extents[2] > 0 else 1.0
    clamped_height = min(max(target_height_mm, 15.0), 220.0)
    scale_factor = clamped_height / current_height
    loaded.apply_scale(scale_factor)

    max_xy = max(loaded.extents[0], loaded.extents[1])
    if max_xy > 285.0:
        loaded.apply_scale(285.0 / max_xy)

    return loaded

_B = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
SAFE_BUILTINS = {n: _B[n] for n in ["abs", "min", "max", "sum", "len", "range", "float", "int", "round", "list", "tuple", "enumerate", "zip", "pow"]}
FORBIDDEN = re.compile(r"__|import|open\s*\(|eval|exec|compile|getattr|setattr|globals|locals|\bos\b|\bsys\b|subprocess|environ|input\s*\(", re.I)

def run_cad_script(cad_script: str):
    if len(cad_script) > 4000 or FORBIDDEN.search(cad_script):
        raise RuntimeError("CAD скриптата содржи забранети команди.")
    exec_globals = {
        "__builtins__": SAFE_BUILTINS,
        "trimesh": trimesh,
        "np": np,
        "numpy": np,
        "math": math
    }
    exec(cad_script, exec_globals)
    if "final_mesh" in exec_globals:
        return exec_globals["final_mesh"]
    for val in reversed(list(exec_globals.values())):
        if isinstance(val, (trimesh.Trimesh, trimesh.Scene)):
            return val
    raise RuntimeError("CAD скриптата не врати 3D објект.")

def extract_support_segments(gcode_path: str, max_segments: int = 6000):
    """Ги вади потпорите (support) од G-code на слајсерот како линии [x1,y1,z1,x2,y2,z2] во координати на моделот (центар 0,0)."""
    segs = []
    cur_type = ""
    x = y = z = 0.0
    e = 0.0
    rel = False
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
                    v = float(p[1:])
                except ValueError:
                    continue
                c = p[0]
                if c == "X": nx = v
                elif c == "Y": ny = v
                elif c == "Z": nz = v
                elif c == "E": ne = v
            extruding = ne is not None and ((ne > 0) if rel else (ne > e))
            if nz is not None:
                z = nz
            if nx is not None or ny is not None:
                px, py = x, y
                x = nx if nx is not None else x
                y = ny if ny is not None else y
                if extruding and cur_type.startswith("Support"):
                    segs.append([px - 150.0, py - 150.0, z, x - 150.0, y - 150.0, z])
            if ne is not None and not rel:
                e = ne
    if len(segs) > max_segments:
        step = len(segs) // max_segments + 1
        segs = segs[::step]
    return [[round(v, 1) for v in sg] for sg in segs]

async def finalize_and_slice(final_mesh, model_id: str, ai_data: dict, tripo_debug_note: str = "", is_fallback: bool = False):
    """Поправка, слајсер, потпори и цена. Го користат и текст и слика/скица."""
    verified_stl_path = os.path.join(MODELS_DIR, f"{model_id}_verified.stl")
    gcode_path = os.path.join(MODELS_DIR, f"{model_id}.gcode")
    if isinstance(final_mesh, trimesh.Scene):
        final_mesh = trimesh.util.concatenate(tuple(final_mesh.geometry.values()))

    if len(final_mesh.vertices) == 0 or max(final_mesh.extents) <= 0.1:
        final_mesh = trimesh.creation.box(extents=[50.0, 50.0, 20.0])

    try:
        trimesh.repair.fill_holes(final_mesh)
        trimesh.repair.fix_normals(final_mesh)
    except Exception as repair_err:
        print("MESH REPAIR WARNING:", str(repair_err))
    # ако сѐ уште не е затворена, пробај pymeshfix (вистинска поправка на дупки)
    if not final_mesh.is_watertight and pymeshfix is not None:
        try:
            v2, f2 = pymeshfix.clean_from_arrays(np.asarray(final_mesh.vertices, dtype=float), np.asarray(final_mesh.faces))
            fixed = trimesh.Trimesh(v2, f2, process=True)
            if len(fixed.faces) > 0 and abs(float(fixed.volume)) > 0:
                final_mesh = fixed
        except Exception as fix_err:
            print("PYMESHFIX WARNING:", str(fix_err))

    # центар на bounding box (исто како слајсерот со --center), за да се поклопат потпорите со моделот
    final_mesh.apply_translation([
        -(final_mesh.bounds[0][0] + final_mesh.bounds[1][0]) / 2.0,
        -(final_mesh.bounds[0][1] + final_mesh.bounds[1][1]) / 2.0,
        -final_mesh.bounds[0][2]
    ])
    final_mesh.export(verified_stl_path)

    slicer_cmd = [
        SLICER_BIN,
        "--export-gcode",
        "--center", "150,150",
        "--bed-shape", "0x0,300x0,300x300,0x300",
        "--max-print-height", "300",
        "--support-material",
        "--support-material-auto",
        "--layer-height", "0.2",
        "--fill-density", "20%",
        "-o", gcode_path,
        verified_stl_path
    ]
    if not os.environ.get("DISPLAY") and shutil.which("xvfb-run"):
        slicer_cmd = ["xvfb-run", "-a"] + slicer_cmd

    grams_used = 0.0
    print_time_str = ""
    slicer_ok = False
    slicer_err = ""
    try:
        proc = await asyncio.to_thread(
            lambda: subprocess.run(slicer_cmd, capture_output=True, text=True, timeout=180)
        )
        if proc.returncode != 0:
            slicer_err = (proc.stderr or proc.stdout or "")[-300:].strip()
            print("SLICER STDERR:", slicer_err)
        elif os.path.exists(gcode_path):
            # статистиката е пред големиот config блок на крајот, затоа читаме ~400KB, не 100 линии
            size = os.path.getsize(gcode_path)
            with open(gcode_path, "rb") as f:
                f.seek(max(0, size - 400000))
                tail = f.read().decode("latin1")
            g = re.findall(r"filament used \[g\]\s*=\s*([\d.]+)", tail)
            t = re.search(r"estimated printing time \(normal mode\)\s*=\s*([^\r\n]+)", tail)
            if g:
                grams_used = float(g[-1])
            if t:
                print_time_str = t.group(1).strip()
            slicer_ok = grams_used > 0
    except Exception as slice_err:
        slicer_err = str(slice_err)[:300]
        print("SLICER ERROR:", slice_err)

    support_segments = []
    if slicer_ok:
        try:
            support_segments = await asyncio.to_thread(extract_support_segments, gcode_path)
        except Exception as sup_err:
            print("SUPPORT PARSE ERROR:", sup_err)

    if grams_used <= 0.1:
        vol_cm3 = abs(float(final_mesh.volume)) / 1000.0
        grams_used = max(round(vol_cm3 * 1.24 * 0.45, 1), 1.5)

    if not print_time_str:
        est_mins = max(int(grams_used * 3.5), 12)
        hrs, mins = divmod(est_mins, 60)
        print_time_str = f"{hrs}h {mins}m" if hrs > 0 else f"{mins}m"

    rec_mat = ai_data.get("recommended_material", "PLA")
    material_cost = max(round(grams_used * MATERIAL_PRICES_MKD_PER_G.get(rec_mat, 1.5), 0), 10)
    selling_price = max(round(material_cost * 3, 0), 150)

    default_slicer = {
        "layer_height": "0.20 mm",
        "infill": "20% (Gyroid)",
        "walls": "3 периметри (1.2 mm)",
        "supports": "Auto (Touching buildplate)",
        "nozzle_temp": "210°C (PLA) / 240°C (PETG)",
        "bed_temp": "60°C (PLA) / 80°C (PETG)",
        "print_speed": "50 mm/s",
        "adhesion": "Brim 5 mm"
    }
    slicer_settings = ai_data.get("slicer_settings") or default_slicer

    base_msg = "Моделот е генериран."
    if is_fallback:
        base_msg += " ⚠ AI генераторот не успеа, па ова е УПРОСТЕН облик, не она што го опиша. Пробај повторно."
    if not final_mesh.is_watertight:
        base_msg += " ⚠ Мрежата не е целосно затворена, потребен е преглед од оператор пред печатење."
    if not slicer_ok:
        base_msg += " ⚠ Слајсерот не успеа: грамажата, времето и цената се груба проценка."
        if slicer_err:
            base_msg += f" [слајсер: {slicer_err[-160:]}]"
    if final_mesh.is_watertight and slicer_ok and not is_fallback:
        base_msg += " ✔ Мрежата е затворена и успешно слајсирана."
    return {
        "status": "ready",
        "model_id": model_id,
        "stl_url": f"/models/{model_id}_verified.stl",
        "gcode_url": f"/models/{model_id}.gcode" if slicer_ok else None,
        "supports": support_segments,
        "message": base_msg + tripo_debug_note,
        "recommended_material": rec_mat,
        "material_reason": ai_data.get("material_reason", "Оптимален материјал според намената и оптоварувањето."),
        "slicer_settings": slicer_settings,
        "stats": {
            "grams": round(grams_used, 1),
            "print_time": print_time_str,
            "material_cost_mkd": material_cost,
            "selling_price_mkd": selling_price,
            "is_watertight": bool(final_mesh.is_watertight),
            "repair_status": "ok" if (final_mesh.is_watertight and slicer_ok) else "needs_review",
            "is_fallback": is_fallback,
            "slicer_ok": slicer_ok,
            "dimensions_mm": [round(x, 1) for x in final_mesh.extents]
        }
    }

@app.post("/api/generate")
async def generate_3d(req: ChatRequest, request: Request):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "x")).split(",")[0].strip()
    if not rate_ok(ip):
        return {"status": "needs_info", "message": "Премногу барања од оваа адреса. Пробај повторно подоцна."}
    if not daily_ok():
        return {"status": "needs_info", "message": "Дневниот лимит на генерирања е достигнат. Пробај утре."}
    if not groq_client:
        return {"status": "needs_info", "message": "Грешка: Нема поставено GROQ_API_KEY на серверот."}

    try:
        raw_text = await call_groq(req.history)
    except Exception as e:
        print("GROQ ERROR:", traceback.format_exc())
        return {"status": "needs_info", "message": f"Groq AI грешка: {str(e)}"}

    try:
        ai_data = extract_json_object(raw_text)
    except Exception as e:
        print("RAW AI TEXT:", raw_text)
        return {"status": "needs_info", "message": f"AI JSON грешка: {str(e)}"}

    if ai_data.get("status") == "needs_info":
        return ai_data

    model_id = str(uuid.uuid4())[:8]
    os.makedirs(MODELS_DIR, exist_ok=True)
    verified_stl_path = os.path.join(MODELS_DIR, f"{model_id}_verified.stl")
    gcode_path = os.path.join(MODELS_DIR, f"{model_id}.gcode")

    try:
        final_mesh = None
        tripo_debug_note = ""
        is_fallback = False
        full_user_text = " ".join([m.get("content", "").lower() for m in req.history if m.get("role") == "user"])
        is_pure_simple_cad = any(kw in full_user_text for kw in PURE_CAD_KEYWORDS) and len(full_user_text) < 90

        tripo_prompt = (ai_data.get("tripo_prompt") or ai_data.get("prompt") or "").strip()
        if not tripo_prompt:
            first_user = next((m.get("content", "") for m in req.history if m.get("role") == "user"), "")
            tripo_prompt = ("3D printable model, clean geometry, white clay: " + first_user)[:300]

        use_tripo = bool(TRIPO_API_KEY) and (ai_data.get("mode") == "tripo" or not is_pure_simple_cad)

        if use_tripo:
            try:
                final_mesh = await generate_with_tripo(
                    tripo_prompt,
                    verified_stl_path,
                    float(ai_data.get("target_height_mm") or 80.0)
                )
            except Exception as tripo_err:
                tripo_debug_note = f" (Tripo забелешка: {str(tripo_err)})"
                print("TRIPO FALLBACK:", traceback.format_exc())
                is_fallback = True

        if final_mesh is None:
            script_code = (
                ai_data.get("cad_script")
                or ai_data.get("script")
                or ai_data.get("code")
                or ai_data.get("python_code")
                or ""
            ).strip()

            if script_code:
                try:
                    final_mesh = run_cad_script(script_code)
                except Exception:
                    print("CAD FALLBACK:", traceback.format_exc())

            if final_mesh is None:
                is_fallback = True
                h = min(max(float(ai_data.get("target_height_mm") or 60.0), 15.0), 200.0)
                if "konus" in full_user_text or "конус" in full_user_text or "elka" in full_user_text or "елка" in full_user_text:
                    final_mesh = trimesh.creation.cone(radius=h * 0.35, height=h)
                elif "cilindar" in full_user_text or "цилиндар" in full_user_text or "casa" in full_user_text or "чаша" in full_user_text:
                    final_mesh = trimesh.creation.cylinder(radius=h * 0.4, height=h)
                else:
                    final_mesh = trimesh.creation.box(extents=[h, h * 0.6, max(h * 0.3, 10.0)])

        result = await finalize_and_slice(final_mesh, model_id, ai_data, tripo_debug_note, is_fallback)
        result["tripo_prompt"] = tripo_prompt
        result["message"] += f" [Испратено до генераторот: \"{tripo_prompt[:140]}\"]"
        return result
    except Exception as e:
        print("3D/SLICER ERROR:", traceback.format_exc())
        return {
            "status": "needs_info",
            "message": f"Техничка грешка при 3D генерација: {str(e)}"
        }

class ImageRequest(BaseModel):
    image: str                      # data URL (data:image/png;base64,...) или чист base64
    target_height_mm: float = 80.0
    material: str = "PLA"

@app.post("/api/generate-image")
async def generate_from_image(req: ImageRequest, request: Request):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "x")).split(",")[0].strip()
    if not rate_ok(ip, limit=10):
        return {"status": "needs_info", "message": "Премногу барања од оваа адреса. Пробај повторно подоцна."}
    if not daily_ok():
        return {"status": "needs_info", "message": "Дневниот лимит на генерирања е достигнат. Пробај утре."}
    if not TRIPO_API_KEY:
        return {"status": "needs_info", "message": "Грешка: Нема поставено TRIPO_API_KEY на серверот."}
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

    material = req.material if req.material in MATERIAL_PRICES_MKD_PER_G else "PLA"
    height = min(max(float(req.target_height_mm or 80.0), 15.0), 220.0)
    model_id = str(uuid.uuid4())[:8]
    os.makedirs(MODELS_DIR, exist_ok=True)
    verified_stl_path = os.path.join(MODELS_DIR, f"{model_id}_verified.stl")
    try:
        auth = {"Authorization": f"Bearer {TRIPO_API_KEY}"}
        up = await asyncio.to_thread(
            http_upload_file, "https://api.tripo3d.ai/v2/openapi/upload", auth, f"image.{ftype}", img, ctype, 60
        )
        data = up.get("data") or {}
        token = data.get("image_token") or data.get("file_token")
        if up.get("code") != 0 or not token:
            raise RuntimeError(f"Upload одбиен: {str(up)[:200]}")
        payload = {"type": "image_to_model", "file": {"type": ftype, "file_token": token}}
        final_mesh = await generate_with_tripo("", verified_stl_path, height, payload=payload)
    except Exception as e:
        print("IMAGE TO 3D ERROR:", traceback.format_exc())
        return {"status": "needs_info", "message": f"Грешка при генерирање од слика: {str(e)}"}
    try:
        ai_data = {
            "recommended_material": material,
            "material_reason": "Избрана од корисникот.",
            "message": "3D моделот е направен од твојата слика, поправен и пресметан во слајсер.",
        }
        return await finalize_and_slice(final_mesh, model_id, ai_data, "")
    except Exception as e:
        print("3D/SLICER ERROR:", traceback.format_exc())
        return {"status": "needs_info", "message": f"Техничка грешка при 3D генерација: {str(e)}"}

@app.post("/api/order")
async def create_order(order: OrderRequest):
    if not re.fullmatch(r"[0-9a-f\-]{8}", order.model_id) or not os.path.exists(os.path.join(MODELS_DIR, f"{order.model_id}_verified.stl")):
        return {"status": "error", "message": "Моделот не постои. Генерирај го повторно пред да нарачаш."}
    order_record = order.model_dump()
    order_record["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    order_record["verified_file"] = os.path.join(MODELS_DIR, f"{order.model_id}_verified.stl")
    with open(os.path.join(DATA_DIR, "orders_database.jsonl"), "a", encoding="utf-8") as db:
        db.write(json.dumps(order_record, ensure_ascii=False) + "\n")
    return {"status": "confirmed", "message": "Нарачката е примена! Проверениот STL фајл е подготвен за 3D печатач."}
