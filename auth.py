"""
Model D — корисници и најава (само stdlib, без нови пакети).

* SQLite (DATA_DIR/modeld.db): корисници, сесии, токени, историја на модели, нарачки, дневна употреба
* Лозинки: scrypt со сол. Сесии: случаен токен, во базата само SHA-256 од него.
* Email потврда и ресет на лозинка: Brevo (HTTP API) или SMTP; без конфигурација линковите се само во логот.
* Google најава: ID токенот се проверува кај Google (tokeninfo), се проверува audience, истек и email_verified.

Променливи: BREVO_API_KEY, MAIL_FROM, MAIL_FROM_NAME, SMTP_HOST/PORT/USER/PASS, GOOGLE_CLIENT_ID, FRONTEND_URL
"""
import os
import re
import json
import time
import hmac
import hashlib
import secrets
import sqlite3
import smtplib
import threading
import urllib.parse
import urllib.request
import urllib.error
from collections import defaultdict
from email.message import EmailMessage

DB_PATH = None
_lock = threading.RLock()

SESSION_TTL = 30 * 86400
VERIFY_TTL = 24 * 3600
RESET_TTL = 3600
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[^@\s.]{2,}$")


def cfg(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def frontend_url() -> str:
    return cfg("FRONTEND_URL", "https://5dweb.vercel.app").rstrip("/")


# ---------------------------------------------------------------- база
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  email TEXT NOT NULL UNIQUE COLLATE NOCASE,
  name TEXT DEFAULT '',
  pw_hash TEXT,
  google_sub TEXT UNIQUE,
  email_verified INTEGER NOT NULL DEFAULT 0,
  contact TEXT DEFAULT '',
  created INTEGER, last_login INTEGER, consent_at INTEGER
);
CREATE TABLE IF NOT EXISTS sessions(
  token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created INTEGER, expires INTEGER, ua TEXT
);
CREATE INDEX IF NOT EXISTS ix_sessions_user ON sessions(user_id);
CREATE TABLE IF NOT EXISTS tokens(
  token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, kind TEXT NOT NULL, expires INTEGER
);
CREATE TABLE IF NOT EXISTS generations(
  model_id TEXT PRIMARY KEY, user_id INTEGER, created INTEGER, kind TEXT, title TEXT,
  material TEXT, price_mkd INTEGER, grams REAL, minutes INTEGER, ok INTEGER
);
CREATE INDEX IF NOT EXISTS ix_gen_user ON generations(user_id, created);
CREATE TABLE IF NOT EXISTS orders(
  order_id TEXT PRIMARY KEY, user_id INTEGER, created INTEGER, model_id TEXT, material TEXT, quantity INTEGER,
  service_mode TEXT, total_price_mkd INTEGER, is_estimate INTEGER, name TEXT, contact TEXT, note TEXT,
  status TEXT DEFAULT 'new'
);
CREATE INDEX IF NOT EXISTS ix_orders_user ON orders(user_id, created);
CREATE TABLE IF NOT EXISTS usage(
  key TEXT NOT NULL, day TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(key, day)
);
"""


def init_db(path: str):
    global DB_PATH
    DB_PATH = path
    with _lock:
        c = sqlite3.connect(DB_PATH, timeout=10)
        try:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)
            c.commit()
        finally:
            c.close()


def q(sql: str, args: tuple = (), *, one: bool = False, write: bool = False):
    """Едно барање до базата. Враќа dict / листа од dict, или lastrowid при запишување."""
    with _lock:
        c = sqlite3.connect(DB_PATH, timeout=10)
        c.row_factory = sqlite3.Row
        try:
            cur = c.execute(sql, args)
            if write:
                c.commit()
                return cur.lastrowid if cur.lastrowid else cur.rowcount
            rows = cur.fetchall()
            if one:
                return dict(rows[0]) if rows else None
            return [dict(r) for r in rows]
        finally:
            c.close()


# ---------------------------------------------------------------- лозинки
def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    n, r, p = 2 ** 14, 8, 1
    dk = hashlib.scrypt(pw.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${salt.hex()}${dk.hex()}"


_DUMMY = None


def verify_password(pw: str, stored: str) -> bool:
    global _DUMMY
    if _DUMMY is None:
        _DUMMY = hash_password("dummy-password-for-timing")
    try:
        _, n, r, p, salt, h = (stored or _DUMMY).split("$")
        dk = hashlib.scrypt(pw.encode("utf-8"), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=len(h) // 2)
        return bool(stored) and hmac.compare_digest(dk.hex(), h)
    except Exception:
        return False


def valid_email(e: str) -> bool:
    return bool(e) and len(e) <= 120 and bool(EMAIL_RE.match(e))


def check_password_rules(pw: str, email: str = "") -> str:
    if len(pw) < 8:
        return "Лозинката мора да има најмалку 8 знаци."
    if len(pw) > 128:
        return "Лозинката е предолга (макс. 128 знаци)."
    if email and pw.lower() == email.lower():
        return "Лозинката не смее да биде иста како email."
    if pw.isdigit() or pw.lower() in ("password", "12345678", "qwertyui", "11111111"):
        return "Лозинката е премногу лесна. Додади букви и бројки."
    return ""


# ---------------------------------------------------------------- корисници
def public_user(u: dict) -> dict:
    return {
        "id": u["id"], "email": u["email"], "name": u.get("name") or "", "verified": bool(u.get("email_verified")),
        "contact": u.get("contact") or "", "has_password": bool(u.get("pw_hash")), "google": bool(u.get("google_sub")),
        "created": u.get("created"),
    }


def get_user(uid: int):
    return q("SELECT * FROM users WHERE id=?", (uid,), one=True)


def get_user_by_email(email: str):
    return q("SELECT * FROM users WHERE email=?", ((email or "").strip(),), one=True)


def create_user(email: str, name: str = "", password: str | None = None, google_sub: str | None = None, verified: bool = False) -> dict:
    email = email.strip()
    if get_user_by_email(email):
        raise ValueError("exists")
    now = int(time.time())
    uid = q("INSERT INTO users(email,name,pw_hash,google_sub,email_verified,created,consent_at) VALUES(?,?,?,?,?,?,?)",
            (email, (name or "").strip()[:60], hash_password(password) if password else None, google_sub, 1 if verified else 0, now, now),
            write=True)
    return get_user(uid)


def set_password(uid: int, pw: str):
    q("UPDATE users SET pw_hash=? WHERE id=?", (hash_password(pw), uid), write=True)


def mark_verified(uid: int):
    q("UPDATE users SET email_verified=1 WHERE id=?", (uid,), write=True)


def update_profile(uid: int, name: str | None = None, contact: str | None = None):
    if name is not None:
        q("UPDATE users SET name=? WHERE id=?", (name.strip()[:60], uid), write=True)
    if contact is not None:
        q("UPDATE users SET contact=? WHERE id=?", (contact.strip()[:120], uid), write=True)


# ---------------------------------------------------------------- сесии и токени
def _h(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(uid: int, ua: str = "") -> str:
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    q("INSERT INTO sessions(token_hash,user_id,created,expires,ua) VALUES(?,?,?,?,?)", (_h(token), uid, now, now + SESSION_TTL, (ua or "")[:200]), write=True)
    q("UPDATE users SET last_login=? WHERE id=?", (now, uid), write=True)
    q("DELETE FROM sessions WHERE expires<?", (now,), write=True)
    return token


def session_user(token: str):
    if not token:
        return None
    s = q("SELECT * FROM sessions WHERE token_hash=?", (_h(token),), one=True)
    if not s or s["expires"] < time.time():
        return None
    return get_user(s["user_id"])


def delete_session(token: str):
    q("DELETE FROM sessions WHERE token_hash=?", (_h(token),), write=True)


def delete_all_sessions(uid: int):
    q("DELETE FROM sessions WHERE user_id=?", (uid,), write=True)


def create_token(uid: int, kind: str, ttl: int) -> str:
    raw = secrets.token_urlsafe(32)
    q("DELETE FROM tokens WHERE user_id=? AND kind=?", (uid, kind), write=True)
    q("INSERT INTO tokens(token_hash,user_id,kind,expires) VALUES(?,?,?,?)", (_h(raw), uid, kind, int(time.time()) + ttl), write=True)
    return raw


def consume_token(raw: str, kind: str):
    """Враќа user_id и го брише токенот (еднократен), или None."""
    if not raw:
        return None
    t = q("SELECT * FROM tokens WHERE token_hash=? AND kind=?", (_h(raw), kind), one=True)
    if not t:
        return None
    q("DELETE FROM tokens WHERE token_hash=?", (t["token_hash"],), write=True)
    return t["user_id"] if t["expires"] >= time.time() else None


# ---------------------------------------------------------------- заштита од погодување
_fails = defaultdict(list)
_sent = defaultdict(list)


def login_blocked(key: str, limit: int = 6, window: int = 900) -> bool:
    now = time.time()
    _fails[key] = [t for t in _fails[key] if now - t < window]
    return len(_fails[key]) >= limit


def login_failed(key: str):
    _fails[key].append(time.time())


def login_ok(key: str):
    _fails.pop(key, None)


def mail_rate_ok(key: str, limit: int = 3, window: int = 3600) -> bool:
    now = time.time()
    _sent[key] = [t for t in _sent[key] if now - t < window]
    if len(_sent[key]) >= limit:
        return False
    _sent[key].append(now)
    return True


# ---------------------------------------------------------------- Google
def _default_fetch(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "ModelD/5", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def verify_google_credential(credential: str, client_id: str, fetch=None) -> dict:
    """Проверува Google ID токен. Враќа {email,name,sub}. Фрла ValueError ако не е валиден."""
    if not client_id:
        raise ValueError("Google најавата не е подесена.")
    if not credential or len(credential) > 4096:
        raise ValueError("Невалиден Google токен.")
    try:
        d = (fetch or _default_fetch)("https://oauth2.googleapis.com/tokeninfo?id_token=" + urllib.parse.quote(credential))
    except Exception:
        raise ValueError("Google не го потврди токенот.")
    if d.get("aud") != client_id:
        raise ValueError("Токенот не е за оваа страна.")
    if d.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
        raise ValueError("Невалиден издавач.")
    try:
        if int(d.get("exp", 0)) < time.time():
            raise ValueError("Токенот е истечен.")
    except (TypeError, ValueError):
        raise ValueError("Токенот е истечен.")
    if str(d.get("email_verified")).lower() != "true" or not d.get("email") or not d.get("sub"):
        raise ValueError("Google email не е потврден.")
    return {"email": d["email"], "name": d.get("name") or "", "sub": d["sub"]}


def login_with_google(info: dict) -> dict:
    """Најдува или создава корисник за Google профил."""
    u = q("SELECT * FROM users WHERE google_sub=?", (info["sub"],), one=True)
    if u:
        return u
    u = get_user_by_email(info["email"])
    if u:
        q("UPDATE users SET google_sub=?, email_verified=1 WHERE id=?", (info["sub"], u["id"]), write=True)
        if not u.get("name") and info.get("name"):
            update_profile(u["id"], name=info["name"])
        return get_user(u["id"])
    return create_user(info["email"], info.get("name", ""), None, info["sub"], True)


# ---------------------------------------------------------------- email
def mail_configured() -> bool:
    return bool(cfg("BREVO_API_KEY") or cfg("SMTP_HOST"))


def send_mail(to: str, subject: str, text: str, html: str = "") -> bool:
    sender = cfg("MAIL_FROM", "modeld.printing@gmail.com")
    sender_name = cfg("MAIL_FROM_NAME", "Model D")
    try:
        if cfg("BREVO_API_KEY"):
            body = json.dumps({"sender": {"name": sender_name, "email": sender}, "to": [{"email": to}], "subject": subject,
                               "textContent": text, "htmlContent": html or text.replace("\n", "<br>")}).encode()
            req = urllib.request.Request("https://api.brevo.com/v3/smtp/email", data=body, method="POST",
                                         headers={"api-key": cfg("BREVO_API_KEY"), "Content-Type": "application/json", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return 200 <= r.status < 300
        if cfg("SMTP_HOST"):
            msg = EmailMessage()
            msg["From"] = f"{sender_name} <{sender}>"
            msg["To"] = to
            msg["Subject"] = subject
            msg.set_content(text)
            if html:
                msg.add_alternative(html, subtype="html")
            port = int(cfg("SMTP_PORT", "587"))
            if port == 465:
                s = smtplib.SMTP_SSL(cfg("SMTP_HOST"), port, timeout=20)
            else:
                s = smtplib.SMTP(cfg("SMTP_HOST"), port, timeout=20)
                s.starttls()
            if cfg("SMTP_USER"):
                s.login(cfg("SMTP_USER"), cfg("SMTP_PASS"))
            s.send_message(msg)
            s.quit()
            return True
    except Exception as e:
        print("[MAIL] грешка:", str(e)[:200], flush=True)
        return False
    print(f"[MAIL] (нема провајдер) до {to}: {subject}\n{text}", flush=True)
    return False


def _mail_html(title: str, intro: str, btn: str, link: str, outro: str) -> str:
    return (f'<div style="font-family:system-ui,Segoe UI,sans-serif;max-width:480px;margin:auto;color:#14181d">'
            f'<h2 style="margin:0 0 12px">{title}</h2><p>{intro}</p>'
            f'<p><a href="{link}" style="display:inline-block;background:#2457e6;color:#fff;text-decoration:none;padding:12px 20px;border-radius:10px;font-weight:600">{btn}</a></p>'
            f'<p style="color:#566069;font-size:13px">{outro}<br>Ако копчето не работи, копирај го линкот: {link}</p>'
            f'<p style="color:#566069;font-size:13px">Model D</p></div>')


def send_verification(user: dict) -> bool:
    raw = create_token(user["id"], "verify", VERIFY_TTL)
    link = f"{frontend_url()}/?verify={raw}"
    text = f"Здраво{(' ' + user['name']) if user.get('name') else ''},\n\nПотврди го email-от за Model D со овој линк (важи 24 часа):\n{link}\n\nАко не си се регистрирал ти, игнорирај ја пораката."
    return send_mail(user["email"], "Потврди го твојот email за Model D", text,
                     _mail_html("Потврди го email-от", "Скоро е готово. Потврди дека овој email е твој.", "Потврди email", link, "Линкот важи 24 часа. Ако не си се регистрирал ти, игнорирај ја пораката."))


def send_reset(user: dict) -> bool:
    raw = create_token(user["id"], "reset", RESET_TTL)
    link = f"{frontend_url()}/?reset={raw}"
    text = f"Побаравме нова лозинка за твојата сметка на Model D.\n\nПостави нова лозинка (линкот важи 1 час):\n{link}\n\nАко не си побарал ти, игнорирај ја пораката. Лозинката останува иста."
    return send_mail(user["email"], "Нова лозинка за Model D", text,
                     _mail_html("Нова лозинка", "Побаравме нова лозинка за твојата сметка.", "Постави лозинка", link, "Линкот важи 1 час. Ако не си побарал ти, игнорирај ја пораката."))


# ---------------------------------------------------------------- употреба (лимити; 0 = без лимит)
def usage_today(key: str) -> int:
    r = q("SELECT count FROM usage WHERE key=? AND day=?", (key, time.strftime("%Y-%m-%d")), one=True)
    return r["count"] if r else 0


def usage_try(key: str, limit: int) -> bool:
    """Зголемува бројач ако е под лимитот. limit<=0 значи без лимит (само се брои)."""
    day = time.strftime("%Y-%m-%d")
    with _lock:
        used = usage_today(key)
        if limit > 0 and used >= limit:
            return False
        q("INSERT INTO usage(key,day,count) VALUES(?,?,1) ON CONFLICT(key,day) DO UPDATE SET count=count+1", (key, day), write=True)
        return True


def usage_refund(key: str):
    q("UPDATE usage SET count=MAX(count-1,0) WHERE key=? AND day=?", (key, time.strftime("%Y-%m-%d")), write=True)


# ---------------------------------------------------------------- историја и нарачки
def save_generation(uid: int, result: dict, title: str, kind: str = "text"):
    st = result.get("stats", {})
    rec = result.get("recommended_material", "PLA")
    price = (result.get("prices", {}).get(rec) or {}).get("price_mkd", 0)
    q("INSERT OR REPLACE INTO generations(model_id,user_id,created,kind,title,material,price_mkd,grams,minutes,ok) VALUES(?,?,?,?,?,?,?,?,?,?)",
      (result["model_id"], uid, int(time.time()), kind, (title or "")[:120], rec, price, st.get("grams", 0), st.get("print_minutes", 0),
       1 if st.get("repair_status") == "ok" else 0), write=True)


def list_generations(uid: int, limit: int = 50):
    return q("SELECT * FROM generations WHERE user_id=? ORDER BY created DESC LIMIT ?", (uid, limit))


def generation_owner(model_id: str):
    r = q("SELECT user_id FROM generations WHERE model_id=?", (model_id,), one=True)
    return r["user_id"] if r else None


def save_order(rec: dict, uid: int | None):
    q("INSERT INTO orders(order_id,user_id,created,model_id,material,quantity,service_mode,total_price_mkd,is_estimate,name,contact,note,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
      (rec["order_id"], uid, int(time.time()), rec["model_id"], rec["material"], rec["quantity"], rec["service_mode"], rec["total_price_mkd"],
       1 if rec.get("price_is_estimate") else 0, rec["customer_name"], rec["customer_contact"], rec.get("note", ""), "new"), write=True)


def list_orders(uid: int, limit: int = 50):
    return q("SELECT order_id,created,model_id,material,quantity,service_mode,total_price_mkd,is_estimate,status FROM orders WHERE user_id=? ORDER BY created DESC LIMIT ?", (uid, limit))


def export_user(uid: int) -> dict:
    u = get_user(uid)
    return {"profile": public_user(u), "generations": list_generations(uid, 1000),
            "orders": q("SELECT * FROM orders WHERE user_id=? ORDER BY created DESC", (uid,))}


def delete_user(uid: int):
    """Ги брише сметката, сесиите и историјата. Нарачките остануваат (законска обврска), но се одврзуваат од сметката."""
    q("DELETE FROM sessions WHERE user_id=?", (uid,), write=True)
    q("DELETE FROM tokens WHERE user_id=?", (uid,), write=True)
    q("DELETE FROM generations WHERE user_id=?", (uid,), write=True)
    q("UPDATE orders SET user_id=NULL WHERE user_id=?", (uid,), write=True)
    q("DELETE FROM usage WHERE key=?", (f"u:{uid}",), write=True)
    q("DELETE FROM users WHERE id=?", (uid,), write=True)
