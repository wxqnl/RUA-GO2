"""模拟机头灯在相机中的近场光斑。只改变模拟视频，不改原始深度帧。"""
import base64
import io
from functools import lru_cache

import numpy as np
from PIL import Image


@lru_cache(maxsize=3)
def beam(width, height):
    y, x = np.ogrid[:height, :width]
    radius = ((x / width - .5) / .29) ** 2 + ((y / height - .64) / .43) ** 2
    return (.56 * np.exp(-radius)[:, :, None]).astype(np.float32)


def illuminate(jpeg, level):
    with Image.open(io.BytesIO(base64.b64decode(jpeg))) as frame:
        rgb = np.asarray(frame.convert("RGB"), dtype=np.float32)
        gain = beam(*frame.size) * (level / 10.)
        bright = rgb + (255 - rgb) * gain * (1 - np.exp(-rgb / 45))
    out = io.BytesIO()
    Image.fromarray(bright.astype(np.uint8)).save(out, format="JPEG", quality=90)
    return base64.b64encode(out.getvalue()).decode()
