import numpy as np, cv2, asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from PIL import Image
from io import BytesIO

_executor = ThreadPoolExecutor(max_workers=4)


def _detect_shape_basic(arr: np.ndarray) -> str:
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, max_area = "other", 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 300:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if area > max_area:
            max_area = area
            if len(approx) == 4:
                best = "rectangle"
            elif len(approx) > 6:
                best = "circle"
            else:
                best = "other"
    return best


def _dominant_color_name(arr: np.ndarray) -> str:
    small = cv2.resize(arr, (32, 32), interpolation=cv2.INTER_AREA)
    rgb = small.reshape(-1, 3).astype(np.float32)
    K, criteria = 3, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(rgb, K, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centers = centers.astype(int)
    dom = centers[np.bincount(labels.flatten()).argmax()]
    r, g, b = map(int, dom)
    if r > 180 and g < 80 and b < 80:
        return "red"
    if g > 160 and r < 120 and b < 120:
        return "green"
    if b > 160 and r < 120 and g < 120:
        return "blue"
    if r > 200 and g > 200 and b > 200:
        return "white"
    if r < 60 and g < 60 and b < 60:
        return "black"
    if r > 200 and g > 180 and b < 100:
        return "yellow"
    return f"rgb({r},{g},{b})"


class ImageAnalyzer:
    async def load_array(self, content: bytes) -> np.ndarray:
        def _open(_content: bytes) -> np.ndarray:
            img = Image.open(BytesIO(_content)).convert("RGB")
            return np.array(img)

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, partial(_open, content))

    async def detect_shape(self, arr: np.ndarray) -> str:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, partial(_detect_shape_basic, arr))

    async def dominant_color(self, arr: np.ndarray) -> str:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, partial(_dominant_color_name, arr))
