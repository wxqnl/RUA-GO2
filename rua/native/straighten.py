"""把头部相机的画面拉直成没有畸变、没有装歪的画面，之后所有代码都能当成简单的针孔相机来用。"""
import base64

import numpy as np


class Straighten:
    def __init__(self, camera):
        import cv2
        from ..calib.lens import Lens, maps
        self.cv2, self.delay = cv2, camera.get("delay") or 0.
        self.size = camera["width"], camera["height"]
        self.source = tuple(camera["size"])
        x, y = maps(Lens(camera["K"], camera["dist"], camera["size"]), camera["focal"], *self.size, np.array(camera["turn"]))
        x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
        w, h = self.source
        # 走动时狗只传长宽减半的小图，拉直后也减半，视角不变
        half = [((m[::2, ::2] + m[1::2, ::2] + m[::2, 1::2] + m[1::2, 1::2]) / 4 - .5) / 2 for m in (x, y)]
        self.maps = {(w, h): cv2.convertMaps(x, y, cv2.CV_16SC2), (w // 2, h // 2): cv2.convertMaps(*half, cv2.CV_16SC2)}

    def __call__(self, jpeg):
        cv2 = self.cv2
        image = cv2.imdecode(np.frombuffer(base64.b64decode(jpeg), np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[1::-1] not in self.maps:
            raise ValueError("画面尺寸和标定时不一样")
        flat = cv2.remap(image, *self.maps[image.shape[1::-1]], cv2.INTER_LINEAR)
        return base64.b64encode(cv2.imencode(".jpg", flat, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()
