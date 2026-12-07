"""
Model D — брз софтверски преглед на 3D модел (само numpy + zlib, без GPU и без нови пакети).

Точки од површината (со нормали) се проектираат од два агли, со z-buffer и едноставно осветлување,
и се враќа сива PNG слика. Се користи за AI проверка дали моделот личи на побараниот предмет.
"""
import math
import zlib
import struct

import numpy as np


def _rot(azim_deg: float, elev_deg: float) -> np.ndarray:
    a, e = math.radians(azim_deg), math.radians(elev_deg)
    rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(e), -math.sin(e)], [0.0, math.sin(e), math.cos(e)]])
    return rx @ rz


def render_view(pts: np.ndarray, nrm: np.ndarray, size: int, azim: float, elev: float) -> np.ndarray:
    """Една слика size×size (uint8, бела позадина). Камерата гледа по +y, x десно, z горе."""
    R = _rot(azim, elev)
    c = (pts.max(axis=0) + pts.min(axis=0)) / 2.0
    p = (pts - c) @ R.T
    n = nrm @ R.T
    x, depth, z = p[:, 0], p[:, 1], p[:, 2]
    span = max(float(np.ptp(x)), float(np.ptp(z)), 1e-9)
    k = 0.88 * size / span
    cx, cz = (x.max() + x.min()) / 2.0, (z.max() + z.min()) / 2.0
    front = n[:, 1] < 0.05                     # само површини свртени кон камерата (без темни точки од задната страна)
    if front.sum() > 100:
        x, depth, z, n = x[front], depth[front], z[front], n[front]
    u = ((x - cx) * k + size / 2.0).astype(np.int64)
    v = (size / 2.0 - (z - cz) * k).astype(np.int64)
    light = np.array([-0.35, -0.8, 0.5])
    light /= np.linalg.norm(light)
    shade = 0.16 + 0.84 * np.clip(n @ light, 0.0, 1.0)
    # 2×2 точка за да нема дупки
    uu = np.concatenate([u, u + 1, u, u + 1])
    vv = np.concatenate([v, v, v + 1, v + 1])
    dd = np.tile(depth, 4)
    ss = np.tile(shade, 4)
    ok = (uu >= 0) & (uu < size) & (vv >= 0) & (vv < size)
    uu, vv, dd, ss = uu[ok], vv[ok], dd[ok], ss[ok]
    pix = vv * size + uu
    order = np.lexsort((dd, pix))            # по пиксел, па најблиската точка прва
    pix_s = pix[order]
    first = np.ones(len(pix_s), dtype=bool)
    first[1:] = pix_s[1:] != pix_s[:-1]
    sel = order[first]
    img = np.full(size * size, 255, dtype=np.uint8)
    img[pix[sel]] = (40 + 190 * ss[sel]).astype(np.uint8)
    return _fill_holes(img.reshape(size, size))


def _fill_holes(img: np.ndarray, passes: int = 2) -> np.ndarray:
    """Бел пиксел опкружен со модел (≥5 од 8 соседи) добива просечна вредност од соседите."""
    out = img.astype(np.int32)
    for _ in range(passes):
        pad = np.pad(out, 1, constant_values=255)
        nb = [pad[1 + dy:1 + dy + out.shape[0], 1 + dx:1 + dx + out.shape[1]]
              for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
        stack = np.stack(nb)
        filled = stack < 255
        cnt = filled.sum(axis=0)
        mean = np.where(cnt > 0, (np.where(filled, stack, 0)).sum(axis=0) // np.maximum(cnt, 1), 255)
        hole = (out == 255) & (cnt >= 5)
        out = np.where(hole, mean, out)
    return out.astype(np.uint8)


def png_gray(img: np.ndarray) -> bytes:
    """Минимален PNG енкодер (сиво, 8 бита)."""
    h, w = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def render_points_png(pts, nrm, size: int = 320, views=((-35.0, 22.0), (145.0, 22.0))) -> bytes:
    """Два погледа еден до друг (предна-лева и задна-десна страна)."""
    pts = np.asarray(pts, dtype=float)
    nrm = np.asarray(nrm, dtype=float)
    gap = 10
    imgs = [render_view(pts, nrm, size, a, e) for a, e in views]
    out = np.full((size, size * len(imgs) + gap * (len(imgs) - 1)), 255, dtype=np.uint8)
    for i, im in enumerate(imgs):
        x0 = i * (size + gap)
        out[:, x0:x0 + size] = im
    return png_gray(out)


def render_mesh_png(mesh, samples: int = 140000, size: int = 320) -> bytes:
    """trimesh.Trimesh -> PNG. (Увозот е тука за модулот да може да се тестира и без trimesh.)"""
    import trimesh
    pts, fidx = trimesh.sample.sample_surface(mesh, samples)
    nrm = np.asarray(mesh.face_normals)[fidx]
    return render_points_png(pts, nrm, size=size)
