"""Picture helpers: hero faces cut from the group photo + optional example photos."""
from __future__ import annotations

import base64
import io

from PIL import Image

from . import config

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def to_uri(img: Image.Image, max_side: int = 500) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def hero_images():
    """Returns dict(full=..., boy=..., girl=..., boy_img=PIL) or None if the picture is missing."""
    if not config.HERO_IMAGE.exists():
        return None
    im = Image.open(config.HERO_IMAGE).convert("RGB")
    w, h = im.size

    def crop(a, b, c, d):
        return im.crop((int(a * w), int(b * h), int(c * w), int(d * h)))

    boy = crop(.27, .03, .50, .34)       # Knowli Hero face
    girl = crop(.50, .16, .76, .43)      # Knowli Shero face
    return {"full": to_uri(im, 520), "boy": to_uri(boy, 220), "girl": to_uri(girl, 220), "boy_img": boy}


def example_photo_uri(name: str):
    key = name.lower().replace(" ", "_")
    for ext in IMG_EXT:
        p = config.EXAMPLE_IMG_DIR / (key + ext)
        if p.exists():
            return to_uri(Image.open(p), 300)
    return None
