"""
Model D — CAD мотор за ТОЧНИ модели (во милиметри).

* Помошни функции (box, rounded_box, cylinder, tube, hollow_box, hole, ...) што AI ги користи
  наместо суров trimesh код -> помалку грешки, точни мерки.
* Безбедно извршување на скриптата (без import, без while, ограничен range).
* Валидација: затворена мрежа, волумен, лебдечки делови, и дали надворешните мерки
  се совпаѓаат со бараните (толеранција 0.5 mm или 1%).
* fit_to_dims: Tripo моделите се скалираат да ги погодат бараните Ш × Д × В.
* Учење: успешните CAD скрипти се чуваат како примери, а последните грешки како предупредувања.
"""
import io
import os
import re
import json
import tokenize
import math
import time

import numpy as np
import trimesh

AXES = ("X", "Y", "Z")
DIM_TOL_ABS = 0.5     # mm
DIM_TOL_REL = 0.01    # 1 %
MAX_RANGE = 500
MAX_SCRIPT_LEN = 8000


class CadError(RuntimeError):
    pass


# ------------------------------------------------------------------ помошни функции (API за AI)
def _as_mesh(m):
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    if not isinstance(m, trimesh.Trimesh):
        raise CadError(f"expected a mesh, got {type(m).__name__}")
    return m


def _pos(v, name):
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise CadError(f"{name} must be a number")
    if not (v > 0):
        raise CadError(f"{name} must be > 0 (got {v})")
    return v


def _bottom(m):
    m.apply_translation([0, 0, -m.bounds[0][2]])
    return m


def box(x, y, z):
    x, y, z = _pos(x, "x"), _pos(y, "y"), _pos(z, "z")
    return _bottom(trimesh.creation.box(extents=[x, y, z]))


def cylinder(d, h, segments=96):
    d, h = _pos(d, "d"), _pos(h, "h")
    return _bottom(trimesh.creation.cylinder(radius=d / 2.0, height=h, sections=int(max(6, min(segments, 256)))))


def hex_prism(across_flats, h):
    af, h = _pos(across_flats, "across_flats"), _pos(h, "h")
    return cylinder(af / math.cos(math.pi / 6), h, segments=6)


def frustum(d_bottom, d_top, h, segments=96):
    r1 = max(float(d_bottom), 0.0) / 2.0
    r2 = max(float(d_top), 0.0) / 2.0
    h = _pos(h, "h")
    if r1 <= 0 and r2 <= 0:
        raise CadError("frustum needs at least one diameter > 0")
    n = int(max(8, min(segments, 256)))
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = []
    for r, z in ((r1, 0.0), (r2, h)):
        if r <= 0:
            pts.append([0.0, 0.0, z])
        else:
            pts.extend(np.column_stack([r * np.cos(a), r * np.sin(a), np.full(n, z)]).tolist())
    return trimesh.convex.convex_hull(np.array(pts))


def sphere(d):
    d = _pos(d, "d")
    return _bottom(trimesh.creation.icosphere(subdivisions=4, radius=d / 2.0))


def move(m, x=0, y=0, z=0):
    m = _as_mesh(m).copy()
    m.apply_translation([float(x), float(y), float(z)])
    return m


def rotate(m, deg, axis="z"):
    m = _as_mesh(m).copy()
    ax = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}.get(str(axis).lower())
    if ax is None:
        raise CadError("axis must be 'x', 'y' or 'z'")
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(float(deg)), ax))
    return m


def scale(m, sx=1, sy=1, sz=1):
    m = _as_mesh(m).copy()
    m.apply_transform(np.diag([float(sx), float(sy), float(sz), 1.0]))
    return m


def _boolean(op, meshes):
    meshes = [_as_mesh(m) for m in meshes]
    if len(meshes) == 1:
        return meshes[0].copy()
    fn = getattr(trimesh.boolean, op)
    try:
        out = fn(meshes, engine="manifold")
    except TypeError:
        out = fn(meshes)
    except Exception as e:
        raise CadError(f"{op} failed: {e}")
    out = _as_mesh(out)
    if len(out.faces) == 0:
        raise CadError(f"{op} produced an empty result (do the parts overlap?)")
    return out


def union(*meshes):
    if len(meshes) == 1 and isinstance(meshes[0], (list, tuple)):
        meshes = tuple(meshes[0])
    if not meshes:
        raise CadError("union() needs at least one mesh")
    return _boolean("union", meshes)


def diff(base, *cutters):
    if len(cutters) == 1 and isinstance(cutters[0], (list, tuple)):
        cutters = tuple(cutters[0])
    if not cutters:
        return _as_mesh(base).copy()
    return _boolean("difference", [base, *cutters])


def intersect(*meshes):
    return _boolean("intersection", meshes)


def rounded_box(x, y, z, r=0):
    x, y, z = _pos(x, "x"), _pos(y, "y"), _pos(z, "z")
    r = min(float(r or 0), x / 2.0 - 0.01, y / 2.0 - 0.01)
    if r <= 0.05:
        return box(x, y, z)
    parts = [box(x - 2 * r, y, z), box(x, y - 2 * r, z)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(move(cylinder(2 * r, z, 64), sx * (x / 2 - r), sy * (y / 2 - r), 0))
    return union(*parts)


def tube(d_out, d_in, h, segments=96):
    d_out, d_in, h = _pos(d_out, "d_out"), _pos(d_in, "d_in"), _pos(h, "h")
    if d_in >= d_out:
        raise CadError("tube: d_in must be smaller than d_out")
    return diff(cylinder(d_out, h, segments), move(cylinder(d_in, h + 2, segments), 0, 0, -1))


def hollow_box(x, y, z, wall=2.0, floor=2.0, r=0):
    """Отворен сад (кутија без капак). Надворешните мерки се точно x × y × z."""
    x, y, z = _pos(x, "x"), _pos(y, "y"), _pos(z, "z")
    wall, floor = _pos(wall, "wall"), _pos(floor, "floor")
    if 2 * wall >= min(x, y) or floor >= z:
        raise CadError("hollow_box: wall/floor too thick for the size")
    outer = rounded_box(x, y, z, r)
    inner = move(rounded_box(x - 2 * wall, y - 2 * wall, z, max(float(r or 0) - wall, 0)), 0, 0, floor)
    return diff(outer, inner)


def hole(d, depth, x=0, y=0, z=0, segments=64):
    """Вертикален цилиндар за одземање (дупка). z е дното на дупката."""
    return move(cylinder(d, depth, segments), x, y, z)


HELPERS = {
    "box": box, "rounded_box": rounded_box, "cylinder": cylinder, "tube": tube, "frustum": frustum,
    "sphere": sphere, "hex_prism": hex_prism, "hollow_box": hollow_box, "hole": hole,
    "move": move, "rotate": rotate, "scale": scale, "union": union, "diff": diff, "intersect": intersect,
}

HELPER_DOC = """\
Units: millimetres. Axes: X = width, Y = depth, Z = height (up).
Every primitive is created CENTERED on X/Y at the origin with its BOTTOM at z = 0.
box(x, y, z)
rounded_box(x, y, z, r)                    # vertical edges rounded with radius r
cylinder(d, h, segments=96)
tube(d_out, d_in, h)                       # pipe / ring
frustum(d_bottom, d_top, h)                # cone or truncated cone (d_top=0 -> cone)
sphere(d)                                  # bottom at z=0
hex_prism(across_flats, h)                 # nut trap
hollow_box(x, y, z, wall=2, floor=2, r=0)  # open-top container, OUTER size exactly x*y*z
hole(d, depth, x=0, y=0, z=0)              # vertical cylinder to subtract; z = bottom of the hole
move(m, x=0, y=0, z=0)
rotate(m, deg, axis="z")                   # about the origin
scale(m, sx=1, sy=1, sz=1)
union(*meshes)   diff(base, *cutters)   intersect(*meshes)
math is available (math.pi, math.sin, ...). for-loops OK, no while, no import, no def class tricks.
"""


# ------------------------------------------------------------------ извршување
_FORBIDDEN = re.compile(r"__|\bimport\b|open\s*\(|\beval\b|\bexec\b|compile|getattr|setattr|delattr|globals|locals|"
                        r"vars\s*\(|\bos\b|\bsys\b|subprocess|environ|input\s*\(|\bwhile\b|breakpoint", re.I)


def _safe_range(*a):
    r = range(*[int(x) for x in a])
    if len(r) > MAX_RANGE:
        raise CadError(f"range too large (max {MAX_RANGE})")
    return r


_SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "range": _safe_range, "float": float, "int": int,
    "round": round, "list": list, "tuple": tuple, "enumerate": enumerate, "zip": zip, "pow": pow, "bool": bool,
    "True": True, "False": False, "None": None, "dict": dict, "sorted": sorted, "reversed": reversed,
}


def extract_code(text: str) -> str:
    """Код од одговорот на AI: ```python ...```, JSON {"cad_script": ...} или суров текст."""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e > s:
        try:
            d = json.loads(text[s:e + 1])
            code = d.get("cad_script") or d.get("code") or ""
            if code:
                return str(code).strip()
        except Exception:
            pass
    return text.strip() if "final_mesh" in text else ""


def _check_attributes(code: str):
    """Дозволен е само пристап до math.<нешто>. Така скриптата не може да повика .export(), .load() итн."""
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline)
                if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)]
    except (tokenize.TokenError, IndentationError, SyntaxError) as e:
        raise CadError(f"syntax error: {e}")
    for i in range(1, len(toks) - 1):
        if toks[i].type == tokenize.OP and toks[i].string == ".":
            prev = toks[i - 1]
            if not (prev.type == tokenize.NAME and prev.string == "math"):
                raise CadError(f"attribute access '.{toks[i + 1].string}' is not allowed; use only the helper "
                               "functions and math.* (line {0})".format(toks[i].start[0]))


def run_script(code: str):
    if not code or not code.strip():
        raise CadError("empty script")
    if len(code) > MAX_SCRIPT_LEN:
        raise CadError("script too long")
    bad = _FORBIDDEN.search(code)
    if bad:
        raise CadError(f"forbidden construct: {bad.group(0)!r}")
    _check_attributes(code)
    g = {"__builtins__": _SAFE_BUILTINS, "math": math}
    g.update(HELPERS)
    try:
        exec(compile(code, "<cad>", "exec"), g)
    except CadError:
        raise
    except Exception as e:
        raise CadError(f"{type(e).__name__}: {e}")
    m = g.get("final_mesh")
    if m is None:
        raise CadError("final_mesh was not assigned")
    return _as_mesh(m)


# ------------------------------------------------------------------ мерки и валидација
def clean_dims(raw, max_xy: float, max_z: float):
    """{"x":..,"y":..,"z":..} или [x,y,z] -> [x|None, y|None, z|None] во mm."""
    vals = [None, None, None]
    if isinstance(raw, dict):
        src = [raw.get("x", raw.get("width")), raw.get("y", raw.get("depth")), raw.get("z", raw.get("height"))]
    elif isinstance(raw, (list, tuple)):
        src = list(raw)[:3] + [None] * (3 - len(raw))
    else:
        return vals
    for i, v in enumerate(src):
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        lim = max_z if i == 2 else max_xy
        if 1.0 <= v <= lim:
            vals[i] = round(v, 2)
    return vals


def _tol(req):
    return max(DIM_TOL_ABS, DIM_TOL_REL * req)


def dims_report(extents, req) -> dict:
    """Споредба на добиените со бараните мерки."""
    ext = [round(float(e), 1) for e in extents]
    axes, ok, max_err = [], True, 0.0
    for i in range(3):
        if req[i] is None:
            continue
        err = abs(float(extents[i]) - req[i])
        good = err <= _tol(req[i])
        ok = ok and good
        max_err = max(max_err, err)
        axes.append({"axis": AXES[i], "requested": req[i], "actual": ext[i], "error_mm": round(err, 2), "ok": good})
    return {"checked": bool(axes), "ok": ok if axes else None, "max_error_mm": round(max_err, 2), "axes": axes,
            "actual": ext, "requested": list(req)}


def _swap_xy_if_better(mesh, req):
    """Ако ширината и длабочината се заменети, ротирај 90° околу Z.
    Се споредува ОДНОСОТ ширина/длабочина (не апсолутните мерки), за да работи и пред скалирање
    (Tripo моделите доаѓаат во големина ~1 единица)."""
    if req[0] is None or req[1] is None:
        return mesh
    e = mesh.extents
    if e[0] <= 1e-9 or e[1] <= 1e-9:
        return mesh
    want = math.log(req[0] / req[1])
    now = abs(math.log(e[0] / e[1]) - want)
    swapped = abs(math.log(e[1] / e[0]) - want)
    if swapped + 1e-6 < now:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 0, 1]))
    return mesh


def validate(mesh, req, max_xy: float, max_z: float):
    """Враќа (mesh, problems[list[str] на англиски за AI], report)."""
    problems = []
    mesh = _as_mesh(mesh)
    if len(mesh.faces) == 0:
        return mesh, ["the mesh is empty"], dims_report([0, 0, 0], req)
    mesh = _swap_xy_if_better(mesh, req)
    if not mesh.is_watertight:
        problems.append("the mesh is not watertight (use only the helper primitives and booleans; cutters must overlap by 1 mm)")
    try:
        vol = abs(float(mesh.volume))
    except Exception:
        vol = 0.0
    if vol < 1.0:
        problems.append("the solid has no volume")
    e = mesh.extents
    if max(e[0], e[1]) > max_xy or e[2] > max_z:
        problems.append(f"too big for the printer: {e[0]:.1f} x {e[1]:.1f} x {e[2]:.1f} mm (max {max_xy} x {max_xy} x {max_z})")
    try:
        bodies = mesh.split(only_watertight=False)
        if len(bodies) > 1:
            zmin = mesh.bounds[0][2]
            floating = [b for b in bodies if b.bounds[0][2] - zmin > 0.3]
            if floating:
                problems.append(f"{len(floating)} part(s) are floating in the air; every part must connect to the main body or sit on z=0")
    except Exception:
        pass
    rep = dims_report(e, req)
    if rep["checked"] and not rep["ok"]:
        bad = ", ".join(f"{a['axis']}: got {a['actual']} mm, need {a['requested']} mm" for a in rep["axes"] if not a["ok"])
        problems.append(f"wrong outer dimensions ({bad}). The bounding box must match exactly.")
    return mesh, problems, rep


def fit_to_dims(mesh, req, max_stretch: float = 0.12):
    """За Tripo (органски) модели: униформно скалирање да собере во бараната кутија,
    па мало истегнување (до 12%) по оските што се зададени за да ги погоди точно."""
    given = [i for i in range(3) if req[i]]
    if not given:
        return mesh
    mesh = _swap_xy_if_better(mesh, req)
    e = mesh.extents
    if min(e[i] for i in given) <= 0:
        return mesh
    s = min(req[i] / e[i] for i in given)
    mesh.apply_scale(s)
    e = mesh.extents
    f = [1.0, 1.0, 1.0]
    for i in given:
        r = req[i] / e[i]
        if 1.0 <= r <= 1.0 + max_stretch:
            f[i] = r
    if f != [1.0, 1.0, 1.0]:
        mesh.apply_transform(np.diag(f + [1.0]))
    return mesh


# ------------------------------------------------------------------ ориентација за печатење
def _rot(axis: str, deg: float):
    a = math.radians(deg)
    c, s_ = round(math.cos(a)), round(math.sin(a))
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]], dtype=float)
    return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]], dtype=float)


ORIENTATIONS = [("x180", _rot("x", 180)), ("x90", _rot("x", 90)), ("x-90", _rot("x", -90)),
                ("y90", _rot("y", 90)), ("y-90", _rot("y", -90))]
ORIENT_LABEL = {"x180": "наопаку", "x90": "на страна", "x-90": "на страна", "y90": "на страна", "y-90": "на страна"}


def overhang_metrics(v, f):
    """(површина на надвиси под 45° што не лежат на плочата, површина што лежи на плочата) во mm²."""
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    a2 = np.linalg.norm(n, axis=1)
    area = a2 / 2.0
    nz = np.where(a2 > 1e-12, n[:, 2] / np.where(a2 > 1e-12, a2, 1.0), 0.0)
    zmin = float(v[:, 2].min())
    over = (nz < -0.7071) & (tri[:, :, 2].min(axis=1) > zmin + 0.6)
    bed = (nz < -0.99) & (tri[:, :, 2].max(axis=1) < zmin + 0.05)
    return float(area[over].sum()), float(area[bed].sum())


def orient_for_print(mesh, max_xy: float, max_z: float, min_gain: float = 0.3, min_area: float = 40.0):
    """Ги проба 6-те положби (по 90°) и ја избира онаа со најмалку надвиси (па најголем контакт со плочата).
    Врти само ако заштедата е барем 30%. Враќа (mesh, име_на_ротација или "")."""
    v = np.asarray(mesh.vertices, dtype=float)
    f = np.asarray(mesh.faces, dtype=int)
    base_o, base_b = overhang_metrics(v, f)
    if base_o < min_area:
        return mesh, ""
    best = ("", base_o, base_b, None)
    for name, R in ORIENTATIONS:
        v2 = v @ R.T
        ext = v2.max(axis=0) - v2.min(axis=0)
        if max(ext[0], ext[1]) > max_xy or ext[2] > max_z:
            continue
        o, b = overhang_metrics(v2, f)
        if (o, -b) < (best[1] - 1e-6, -best[2]):
            best = (name, o, b, R)
    if best[0] and best[1] <= (1.0 - min_gain) * base_o:
        T = np.eye(4)
        T[:3, :3] = best[3]
        mesh.apply_transform(T)
        return mesh, best[0]
    return mesh, ""


# ------------------------------------------------------------------ учење (примери и грешки)
_WORD = re.compile(r"[a-zа-шѓѕјљњќџ0-9]+", re.I)


def _tokens(text: str) -> set:
    return {w for w in _WORD.findall((text or "").lower()) if len(w) > 2 and not w.isdigit()}


class CadMemory:
    def __init__(self, path: str, max_examples: int = 200, max_errors: int = 40):
        self.path = path
        self.max_examples = max_examples
        self.max_errors = max_errors
        self.examples, self.errors = [], []
        try:
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.examples = d.get("examples", [])[-max_examples:]
            self.errors = d.get("errors", [])[-max_errors:]
        except Exception:
            pass

    def _save(self):
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"examples": self.examples, "errors": self.errors}, f, ensure_ascii=False)
            os.replace(tmp, self.path)
        except Exception:
            pass

    def add_example(self, brief: str, req, code: str):
        self.examples.append({"brief": (brief or "")[:400], "dims": list(req), "code": code[:MAX_SCRIPT_LEN], "t": int(time.time())})
        self.examples = self.examples[-self.max_examples:]
        self._save()

    def add_error(self, problem: str):
        key = re.sub(r"[\d.]+", "#", problem)[:160]
        self.errors = [e for e in self.errors if e.get("key") != key]
        self.errors.append({"key": key, "text": problem[:300], "t": int(time.time())})
        self.errors = self.errors[-self.max_errors:]
        self._save()

    def similar(self, brief: str, k: int = 2) -> list:
        q = _tokens(brief)
        if not q:
            return []
        scored = []
        for ex in self.examples:
            s = len(q & _tokens(ex.get("brief", "")))
            if s:
                scored.append((s, ex.get("t", 0), ex))
        scored.sort(key=lambda t: (-t[0], -t[1]))
        return [ex for _, _, ex in scored[:k]]

    def prompt_block(self, brief: str) -> str:
        out = []
        for ex in self.similar(brief):
            out.append(f"\nWORKING EXAMPLE (similar request: {ex['brief'][:150]}):\n```python\n{ex['code'][:2500]}\n```")
        if self.errors:
            out.append("\nMISTAKES THAT HAPPENED BEFORE (avoid them):\n" +
                       "\n".join(f"- {e['text'][:200]}" for e in self.errors[-6:]))
        return "\n".join(out)
