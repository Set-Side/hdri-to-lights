"""Set-Side HDRI to Lights: analysis (numpy only, no bpy).

Pixel arrays are (h, w, 3) float32 linear, rows bottom-up (Blender order).
Equirect convention matches Cycles:
    u = 0.5 - atan2(y, x) / (2 pi)
    v = atan2(z, hypot(x, y)) / pi + 0.5
"""

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
LUMA_709 = LUMA.copy()

# working space -> linear Rec.709 (white-adapted the way Blender and OCIO do it, so a neutral
# stays neutral). Kelvin and tint readouts are worked out in Rec.709 whatever the space.
TO_709 = {
    'Linear Rec.709': np.eye(3),
    'Linear Rec.2020': np.array([[1.66049, -0.58764, -0.07284],
                                 [-0.12455, 1.13290, -0.00835],
                                 [-0.01815, -0.10058, 1.11873]]),
    'ACEScg': np.array([[1.70505, -0.62179, -0.08326],
                        [-0.13026, 1.14080, -0.01055],
                        [-0.02400, -0.12897, 1.15297]]),
}
SPACE = 'Linear Rec.709'
_W2R = np.eye(3)
_R2W = np.eye(3)


def set_working_space(name):
    """Tell the analysis which RGB the pixels are in (Blender's scene-linear space)."""
    global SPACE, _W2R, _R2W, LUMA
    if name not in TO_709:
        name = 'Linear Rec.709'
    if name == SPACE:
        return
    SPACE = name
    _W2R = TO_709[name]
    _R2W = np.linalg.inv(_W2R)
    LUMA = (LUMA_709 @ _W2R).astype(np.float32)   # luminance of a working-space colour


def to_709(rgb):
    return np.asarray(rgb, float) @ _W2R.T


def from_709(rgb):
    return np.asarray(rgb, float) @ _R2W.T


# ---------------------------------------------------------------- geometry

def dir_from_uv(u, v):
    phi = (0.5 - u) * 2.0 * np.pi
    theta = (v - 0.5) * np.pi
    return np.stack([np.cos(phi) * np.cos(theta),
                     np.sin(phi) * np.cos(theta),
                     np.sin(theta)], axis=-1)


def uv_from_dir(d):
    d = np.asarray(d, dtype=np.float64)
    u = 0.5 - np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi)
    v = np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])) / np.pi + 0.5
    return u % 1.0, v


def pixel_grid(h, w):
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    uu, vv = np.meshgrid(u, v)
    dirs = dir_from_uv(uu, vv).astype(np.float32)
    domega = (2 * np.pi / w) * (np.pi / h) * np.cos((vv - 0.5) * np.pi)
    return dirs, domega.astype(np.float32)


def downsample(rgb, max_width=2048):
    """Area-average by a power-of-two factor so the width is <= max_width."""
    h, w, c = rgb.shape
    f = 1
    while w // f > max_width:
        f *= 2
    if f == 1:
        return rgb, 1
    h2, w2 = h // f, w // f
    a = rgb[:h2 * f, :w2 * f].reshape(h2, f, w2, f, c).mean(axis=(1, 3))
    return a.astype(np.float32), f


# ---------------------------------------------------------------- masks

def label_components(mask):
    """4-connected components with horizontal wrap-around (BFS over mask pixels)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    ys, xs = np.nonzero(mask)
    n = 0
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        labels[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, (x + 1) % w), (y, (x - 1) % w)):
                if 0 <= yy < h and mask[yy, xx] and not labels[yy, xx]:
                    labels[yy, xx] = n
                    stack.append((yy, xx))
    return labels, n


def dilate(mask, r):
    m = mask.copy()
    for _ in range(r):
        n = m.copy()
        n[1:] |= m[:-1]
        n[:-1] |= m[1:]
        n |= np.roll(m, 1, axis=1)
        n |= np.roll(m, -1, axis=1)
        m = n
    return m


# ---------------------------------------------------------------- analysis

def is_clipped(L):
    """True when the brightest point is too dim to be a real sun or lamp (an unclipped
    sun is thousands of times brighter than the sky). Either the sun was clipped in
    capture or the sky is overcast: the lights found will be soft patches of sky."""
    return bool(L.max() < 100.0)


def _describe(sel, rgb, L, dirs, domega):
    wgt = (L * domega)[sel]
    e = float(wgt.sum())
    d = (dirs[sel] * wgt[:, None]).sum(0)
    d = d / np.linalg.norm(d)
    up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.99 else np.array([1.0, 0, 0])
    t1 = np.cross(up, d); t1 /= np.linalg.norm(t1)
    t2 = np.cross(d, t1)
    dd = dirs[sel]
    a, b = dd @ t1, dd @ t2
    if sel.sum() > 2:
        cov = np.cov(np.stack([a, b]), aweights=np.maximum(wgt, 1e-12))
        ev, evec = np.linalg.eigh(cov)
    else:
        ev, evec = np.array([0.0, 0.0]), np.eye(2)
    ev = np.clip(ev, 0, None)
    widths = 2 * np.sqrt(3 * ev)
    widths = np.maximum(widths, np.pi / L.shape[0])
    major = evec[:, 1][0] * t1 + evec[:, 1][1] * t2
    # the middle of the source's extent (for long sources this differs from the
    # brightness-weighted centre, which shifts towards the nearer end)
    ma, mi = dd @ major, dd @ np.cross(d, major)
    mid = d + 0.5 * (ma.max() + ma.min()) * major + 0.5 * (mi.max() + mi.min()) * np.cross(d, major)
    mid = mid / np.linalg.norm(mid)
    rgb_e = np.clip((rgb[sel] * domega[sel][:, None]).sum(0), 0, None)
    return dict(direction=d, middle=mid, energy=e, rgb_energy=rgb_e,
                colour=rgb_e / max(float(rgb_e @ LUMA), 1e-12),
                width=float(widths[1]), height=float(widths[0]), major_axis=major,
                solid_angle=float(domega[sel].sum()), pixels=int(sel.sum()),
                peak=float(L[sel].max()))


def analyse(rgb, max_lights=8, sensitivity=6.0, merge_deg=6.0, min_share=0.01, core=0.02, seeds=()):
    """Find light sources.

    sensitivity: a pixel is part of a source when brighter than sensitivity x
                 the 90th percentile of luminance (lower = more sources).
    merge_deg:   sources closer than this (edge gap, degrees) become one.
    min_share:   ignore sources carrying less than this share of all light.
    core:        keep only pixels brighter than core x the source's peak; the
                 glow around a sun stays in the HDRI as fill.
    Returns (lights, labels, info). labels marks the pixels each light came from.
    """
    h, w, _ = rgb.shape
    dirs, domega = pixel_grid(h, w)
    L = rgb @ LUMA
    E_total = float((L * domega).sum())
    p90 = float(np.percentile(L, 90))
    thresh = max(sensitivity * p90, 1e-6)
    labels, n = label_components(L > thresh)

    core_mask = np.zeros((h, w), bool)
    if n:
        peaks = np.zeros(n + 1, np.float32)
        np.maximum.at(peaks, labels.ravel(), L.ravel())
        core_mask = (labels > 0) & (L > core * peaks[labels])
    # lights added by hand: grow a region round the brightest pixel near each seed (u, v)
    forced = np.zeros((h, w), bool)
    for su, sv in seeds:
        x, y = int(su * w) % w, min(h - 1, max(0, int(sv * h)))
        r = max(2, int(h * 4 / 180))                      # look within ~4 degrees
        ys = slice(max(0, y - r), min(h, y + r + 1))
        xs = (np.arange(x - r, x + r + 1)) % w
        win = L[ys][:, xs]
        py, px = np.unravel_index(int(np.argmax(win)), win.shape)
        py += ys.start; px = xs[px]
        if L[py, px] <= 0:
            continue                                      # nothing there to make a light from
        near = np.zeros((h, w), bool)                     # grow no further than ~20 degrees
        r2 = max(4, int(h * 20 / 180))
        near[max(0, py - r2):min(h, py + r2 + 1)][:, (np.arange(px - 2 * r2, px + 2 * r2 + 1)) % w] = True
        lab_s, _ = label_components(near & (L > 0.25 * L[py, px]))
        forced |= (lab_s == lab_s[py, px]) & (lab_s > 0)
    core_mask |= forced
    labels, n = label_components(core_mask)

    comps = []
    for i in range(1, n + 1):
        sel = labels == i
        c = _describe(sel, rgb, L, dirs, domega)
        c["ids"] = [i]
        c["forced"] = bool((sel & forced).any())
        comps.append(c)
    comps = [c for c in comps if c["forced"] or c["energy"] >= 0.2 * min_share * E_total]  # drop specks early
    merge = np.radians(merge_deg)
    changed = True
    while changed and len(comps) > 1:
        changed = False
        comps.sort(key=lambda c: -c["energy"])
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                a, b = comps[i], comps[j]
                gap = np.arccos(np.clip(a["direction"] @ b["direction"], -1, 1)) \
                    - 0.5 * max(a["width"], a["height"]) - 0.5 * max(b["width"], b["height"])
                if gap < merge:
                    ids = a["ids"] + b["ids"]
                    if a["peak"] > 10 * b["peak"]:
                        # a sun with dim fragments (leaves, haze): keep the sun's shape,
                        # take on the fragments' light
                        m = dict(a)
                        m["rgb_energy"] = a["rgb_energy"] + b["rgb_energy"]
                        m["energy"] = a["energy"] + b["energy"]
                        m["colour"] = m["rgb_energy"] / max(float(m["rgb_energy"] @ LUMA), 1e-12)
                    else:
                        m = _describe(np.isin(labels, ids), rgb, L, dirs, domega)
                    m["ids"] = ids
                    m["forced"] = a.get("forced", False) or b.get("forced", False)
                    comps[i] = m
                    del comps[j]
                    changed = True
                    break
            if changed:
                break

    comps = [c for c in comps if c["forced"] or c["energy"] >= min_share * E_total]
    comps.sort(key=lambda c: (not c["forced"], -c["energy"]))
    comps = comps[:max(max_lights, sum(c["forced"] for c in comps))]
    comps.sort(key=lambda c: -c["energy"])
    out = np.zeros((h, w), np.int32)
    for k, c in enumerate(comps, 1):
        out[np.isin(labels, c["ids"])] = k
        c["id"] = k
        c["share"] = c["energy"] / max(E_total, 1e-12)
    up = np.clip(dirs[..., 2], 0, None) * domega
    e_up_rgb = (rgb * up[..., None]).reshape(-1, 3).sum(0)
    iy, ix = np.unravel_index(int(np.argmax(L)), L.shape)
    info = dict(E_total=E_total, thresh=thresh, p90=p90, clipped=is_clipped(L),
                max_dir=tuple(float(c) for c in dirs[iy, ix]),
                e_up=float((L * up).sum()), e_up_rgb=tuple(float(c) for c in e_up_rgb),
                E_lights=sum(c["energy"] for c in comps))
    return comps, out, info


# ---------------------------------------------------------------- removal

def _laplace_fill(img, hole, iters):
    out = img.copy()
    known = ~hole
    for _ in range(iters):
        avg = (np.roll(out, 1, 1) + np.roll(out, -1, 1) +
               np.vstack([out[:1], out[:-1]]) + np.vstack([out[1:], out[-1:]])) * 0.25
        out = np.where(known[..., None], img, avg)
    return out


def _fill_pyramid(img, hole):
    """Multi-resolution membrane fill of one cropped window."""
    h, w, _ = img.shape
    if min(h, w) <= 8 or hole.sum() < 16:
        ring = dilate(hole, 2) & ~hole
        start = img.copy()
        start[hole] = img[ring].mean(0) if ring.any() else 0
        return _laplace_fill(start, hole, 60)
    h2, w2 = h // 2, w // 2
    small = img[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2, 3)
    hs = hole[:h2 * 2, :w2 * 2].reshape(h2, 2, w2, 2)
    known = (~hs)[..., None].astype(np.float32)
    cnt = known.sum(axis=(1, 3))
    small_img = (small * known).sum(axis=(1, 3)) / np.maximum(cnt, 1)
    small_hole = cnt[..., 0] == 0
    coarse = _fill_pyramid(small_img.astype(np.float32), small_hole)
    up = np.repeat(np.repeat(coarse, 2, 0), 2, 1)
    start = img.copy()
    hh, ww = up.shape[:2]
    sub = hole[:hh, :ww]
    start[:hh, :ww][sub] = up[sub]
    if hh < h or ww < w:  # odd edge row/column: seed from neighbours
        edge = hole.copy(); edge[:hh, :ww] = False
        if edge.any():
            start[edge] = up.reshape(-1, 3).mean(0)
    return _laplace_fill(start, hole, 20)


def remove_sources(rgb, labels, grow=2):
    """Return a copy of rgb with every labelled source filled from its surroundings.
    labels may be at a lower resolution than rgb (power-of-two factor)."""
    h, w, _ = rgb.shape
    f = max(1, h // labels.shape[0])
    out = rgb.copy()
    for k in range(1, int(labels.max()) + 1):
        m = labels == k
        if not m.any():
            continue
        if f > 1:
            m = np.repeat(np.repeat(m, f, 0), f, 1)
            m = np.pad(m, ((0, h - m.shape[0]), (0, w - m.shape[1])))
        m = dilate(m, grow * f)
        ys, xs = np.nonzero(m)
        cx = int(np.round(np.angle(np.exp(2j * np.pi * xs / w).mean()) / (2 * np.pi) * w)) % w
        shift = w // 2 - cx
        rolled = np.roll(out, shift, 1)
        mr = np.roll(m, shift, 1)
        ys, xs = np.nonzero(mr)
        pad = max(8, int(0.5 * max(np.ptp(ys) + 1, np.ptp(xs) + 1)))
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
        rolled[y0:y1, x0:x1] = _fill_pyramid(rolled[y0:y1, x0:x1], mr[y0:y1, x0:x1])
        out = np.roll(rolled, -shift, 1)
    return out


# ---------------------------------------------------------------- colour

def _kelvin_to_709(kelvin):
    """Linear Rec.709 colour of a black body (Kim et al. Planckian locus), max channel 1."""
    t = max(1667.0, min(25000.0, float(kelvin)))
    if t <= 4000.0:
        x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t**3 + 2.1070379e6 / t**2 + 0.2226347e3 / t + 0.240390
    if t <= 2222.0:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t <= 4000.0:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    X, Y, Z = x / y, 1.0, (1.0 - x - y) / y
    rgb = np.array([3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z,
                    -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z,
                    0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z])
    rgb = np.clip(rgb, 0, None)
    return rgb / rgb.max()


def kelvin_to_rgb(kelvin):
    """Colour of a black body in the working space, max channel 1."""
    c = np.clip(from_709(_kelvin_to_709(kelvin)), 0, None)
    return c / max(float(c.max()), 1e-12)


def _uv1960(rgb):
    r, g, b = (float(c) for c in to_709(rgb))
    X = 0.4124 * r + 0.3576 * g + 0.1805 * b
    Y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    Z = 0.0193 * r + 0.1192 * g + 0.9505 * b
    d = X + 15 * Y + 3 * Z
    if d <= 0:
        return None
    return 4 * X / d, 6 * Y / d


def _planck_uv(t):
    u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t) / (1 + 8.42420235e-4 * t + 7.08145163e-7 * t * t)
    v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t) / (1 - 2.89741816e-5 * t + 1.61456053e-7 * t * t)
    return u, v


def colour_temperature(rgb):
    """(kelvin, duv) of a linear Rec.709 colour: the nearest point on the black-body
    line and the distance from it (+ = greenish, - = magenta/pinkish).
    kelvin is 0 when the colour is too far from white for a temperature to mean anything."""
    uv = _uv1960(rgb)
    if uv is None:
        return 0, 0.0
    u, v = uv
    ts = np.exp(np.linspace(np.log(1000), np.log(25000), 400))
    pu, pv = _planck_uv(ts)
    d2 = (pu - u) ** 2 + (pv - v) ** 2
    i = int(np.argmin(d2))
    lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, len(ts) - 1)]
    fine = np.linspace(lo, hi, 200)
    fu, fv = _planck_uv(fine)
    fd = (fu - u) ** 2 + (fv - v) ** 2
    j = int(np.argmin(fd))
    t = float(fine[j])
    # sign: above the locus (towards green) is positive
    du, dv = _planck_uv(t + 1.0)
    tu, tv = du - fu[j], dv - fv[j]
    side = np.sign(tu * (v - fv[j]) - tv * (u - fu[j]))
    duv = float(-side * np.sqrt(fd[j]))
    if abs(duv) > 0.02 or t < 1000 or t > 20000:
        return 0, duv
    return int(round(t / 50.0) * 50), duv


# ---------------------------------------------------------------- distance



def srgb_to_linear(a):
    a = np.clip(a, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(a):
    a = np.clip(a, 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055).astype(np.float32)




def guess_place(rgb):
    """'OUTDOOR' or 'INDOOR': a first guess for the one-click setup, which the user
    confirms. Open blue sky over a fair share of the upper half means outdoors."""
    small, _ = downsample(rgb, 512)
    h, w, _ = small.shape
    dirs, dom = pixel_grid(h, w)
    L = small @ LUMA
    up = dirs[..., 2] > 0.05
    med = float(np.median(L[up]))
    blue = small[..., 2] > small[..., 0] * 1.05
    sky = float(dom[up & blue & (L > 0.5 * med)].sum() / dom[up].sum())
    logL = np.log(L + 1e-4)
    g = np.zeros_like(L)
    g[:-1] += np.abs(np.diff(logL, axis=0))
    g[:, :-1] += np.abs(np.diff(logL, axis=1))
    flat = float(dom[(g < 0.03) & up & (L > 0.5 * med)].sum() / dom[up].sum())
    return 'OUTDOOR' if (sky >= 0.3 and flat >= 0.2) else 'INDOOR'


