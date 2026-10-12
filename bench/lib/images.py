"""图像素材：真实截图 + 合成图（多种分辨率/格式），base64 缓存。"""
import base64
import hashlib
import os
from pathlib import Path

REAL_DIR = Path("/home/cloud/bench/data/real_imgs")
CACHE_DIR = Path("/home/cloud/bench/data/imgs")
_b64_cache = {}


def real_images():
    return sorted(REAL_DIR.glob("*.png")) + sorted(REAL_DIR.glob("*.jpg"))


def synth(width, height, fmt="png", seed=0):
    """合成一张有内容差异的图（渐变+噪点+色块），缓存到磁盘。"""
    from PIL import Image, ImageDraw
    import random
    key = f"synth_{width}x{height}_{fmt}_{seed}"
    path = CACHE_DIR / f"{key}.{fmt}"
    if not path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        rng = random.Random(seed)
        img = Image.new("RGB", (width, height))
        px = img.load()
        for y in range(height):
            for x in range(0, width, max(1, width // 64)):
                for dx in range(max(1, width // 64)):
                    if x + dx < width:
                        px[x + dx, y] = ((x * 255) // width, (y * 255) // height,
                                         rng.randrange(256))
        d = ImageDraw.Draw(img)
        for _ in range(12):
            x0, y0 = rng.randrange(width), rng.randrange(height)
            d.rectangle([x0, y0, x0 + width // 5, y0 + height // 5],
                        fill=(rng.randrange(256), rng.randrange(256), rng.randrange(256)))
        d.text((8, 8), f"{width}x{height} seed={seed}", fill=(255, 255, 255))
        img.save(path, quality=88)
    return path


def b64(path):
    p = str(path)
    if p not in _b64_cache:
        _b64_cache[p] = base64.b64encode(open(p, "rb").read()).decode()
    return _b64_cache[p]


def data_url(path):
    mime = "image/jpeg" if str(path).lower().endswith((".jpg", ".jpeg")) else "image/png"
    return f"data:{mime};base64,{b64(path)}"


def info(path):
    raw = open(path, "rb").read()
    from PIL import Image
    import io
    try:
        im = Image.open(io.BytesIO(raw))
        wh = im.size
    except Exception:
        wh = None
    return {"file": Path(path).name, "bytes": len(raw), "b64_chars": len(b64(path)),
            "wh": wh, "sha1": hashlib.sha1(raw).hexdigest()[:10]}
