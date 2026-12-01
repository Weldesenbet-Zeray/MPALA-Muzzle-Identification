"""MPALA preprocessing: memory-safe decoding, square muzzle ROI crop, CLAHE + unsharp mask, quality metrics."""
import cv2
import numpy as np

_REDUCED = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


def decode_reduced(data, width, height, min_long_side=2400):
    """Decode a photo at 1/1, 1/2, 1/4 or 1/8 scale. libjpeg does the scaling in the DCT domain, so the
    full-size bitmap (about 72 MB for 24 MP) is never allocated. Chooses the smallest scale whose long side
    is still >= min_long_side. `data` = bytes or a path. Returns (rgb uint8, scale = decoded_w / original_w)."""
    f = 1
    for cand in (8, 4, 2):
        if max(width, height) / cand >= min_long_side:
            f = cand
            break
    buf = np.frombuffer(data, np.uint8) if isinstance(data, (bytes, bytearray)) else np.fromfile(str(data), np.uint8)
    bgr = cv2.imdecode(buf, _REDUCED[f] | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError("could not decode image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bgr.shape[1] / width


def resize_long(rgb, long_side):
    """Downscale so the long side is <= long_side. Returns (img, scale)."""
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return rgb, 1.0
    out = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return out, out.shape[1] / w


def square_crop(rgb, box, pad=0.10, size=300):
    """Square ROI centred on box (x1, y1, x2, y2 in rgb pixels), enlarged by `pad` per side, resized to size x size.
    Regions outside the photo are padded black, so the aspect ratio is never squashed.
    box=None gives a centre square (used only when the detector finds nothing)."""
    h, w = rgb.shape[:2]
    if box is None:
        side, cx, cy = min(h, w), w / 2, h / 2
    else:
        x1, y1, x2, y2 = box
        cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    side = max(int(round(side)), 2)
    x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x2, y2 = x1 + side, y1 + side
    crop = rgb[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    t, b, l, r = max(0, -y1), max(0, y2 - h), max(0, -x1), max(0, x2 - w)
    if t or b or l or r:
        crop = cv2.copyMakeBorder(crop, t, b, l, r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp)


def apply_clahe(rgb, clip_limit=2.0, tile_grid=8):
    """CLAHE on the LAB L-channel: local contrast up, colour kept for the ImageNet weights, noise capped by clip_limit."""
    l, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def unsharp_mask(rgb, sigma=1.5, amount=1.0):
    """out = (1 + amount) * img - amount * GaussianBlur(img): lifts bead and ridge edges."""
    if amount <= 0:
        return rgb
    return cv2.addWeighted(rgb, 1.0 + amount, cv2.GaussianBlur(rgb, (0, 0), sigma), -amount, 0)


class MuzzlePreprocessor:
    """CLAHE -> unsharp mask (-> optional resize). Callable on an RGB uint8 array."""
    def __init__(self, clip_limit=2.0, tile_grid=8, sigma=1.5, amount=1.0, size=None):
        self.clip_limit, self.tile_grid, self.sigma, self.amount, self.size = clip_limit, tile_grid, sigma, amount, size

    def __call__(self, rgb):
        x = unsharp_mask(apply_clahe(rgb, self.clip_limit, self.tile_grid), self.sigma, self.amount)
        if self.size and x.shape[:2] != (self.size, self.size):
            x = cv2.resize(x, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return x

    def __repr__(self):
        return f"MuzzlePreprocessor(CLAHE clip={self.clip_limit}, tile={self.tile_grid}; unsharp sigma={self.sigma}, amount={self.amount})"


def roi_quality(rgb):
    """Focus (Laplacian variance), brightness, glare fraction (>=250) and RMS contrast of an ROI."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return dict(sharp=float(cv2.Laplacian(g, cv2.CV_64F).var()), bright=float(g.mean()),
                glare=float((g >= 250).mean()), contrast=float(g.std()))


def dhash(rgb):
    """64-bit difference hash (hex string); near-identical images differ by only a few bits."""
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"