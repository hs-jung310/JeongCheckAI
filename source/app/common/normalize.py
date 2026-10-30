"""사진 입력 전처리: 방향(0/90/180/270°)과 작은 기울기(±15°)를 바로잡는다.

기울어진 줄을 수평 박스로 가리면 박스가 커져 옆 줄까지 덮고, 90° 누운 서류는 OCR이 제대로 읽지 못한다.
바로 세운 이미지가 곧 마스킹본이 되고, 입력 좌표 → 바로 세운 좌표 행렬(3x3)을 함께 돌려준다.
"""

import os
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

MIN_ORIENTATION_SCORE = 0.6
MIN_SKEW_DEG = 0.3  # 이보다 작은 기울기는 그대로 둔다
MAX_SKEW_DEG = 15.0


@dataclass
class Normalized:
    image: np.ndarray
    transform: np.ndarray  # 입력 픽셀 → 출력 픽셀
    orientation: int  # 바로잡은 방향 (0/90/180/270)
    skew: float  # 바로잡은 기울기 (도, 반시계 +)


@lru_cache(maxsize=1)
def _orientation_model():
    from paddleocr import DocImgOrientationClassification

    return DocImgOrientationClassification(device=os.environ.get("OCR_DEVICE", "gpu:0"))


def _rotate_quarter(img: np.ndarray, label: int) -> tuple[np.ndarray, np.ndarray]:
    """분류 결과 label(°)만큼 시계 방향으로 돌아간 이미지를 반시계로 되돌린다."""
    h, w = img.shape[:2]
    if label == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), np.array([[0, 1, 0], [-1, 0, w - 1], [0, 0, 1.0]])
    if label == 180:
        return cv2.rotate(img, cv2.ROTATE_180), np.array([[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1.0]])
    if label == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), np.array([[0, -1, h - 1], [1, 0, 0], [0, 0, 1.0]])
    return img, np.eye(3)


def estimate_skew(img: np.ndarray) -> float:
    """글줄이 수평이 되도록 돌려야 할 각도(반시계 +). 줄별 잉크 합의 분산이 최대인 각도를 찾는다."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    scale = 1000 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(small, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15).astype(np.float32)
    h, w = ink.shape
    center = (w / 2, h / 2)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        return float(cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST).sum(axis=1).var())

    coarse = max(np.arange(-MAX_SKEW_DEG, MAX_SKEW_DEG + 0.1, 1.0), key=score)
    return float(max(np.arange(coarse - 1, coarse + 1.01, 0.1), key=score))


def _rotate_small(img: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """잘리지 않게 캔버스를 넓혀 angle만큼(반시계 +) 돌린다. 빈 곳은 가장자리 색으로 채운다."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(w * cos + h * sin), int(w * sin + h * cos)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    out = cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, np.vstack([m, [0, 0, 1.0]])


def normalize_image(img: np.ndarray) -> Normalized:
    res = _orientation_model().predict(img)[0]
    label = int(res["label_names"][0])
    if float(res["scores"][0]) < MIN_ORIENTATION_SCORE:
        label = 0
    img, t1 = _rotate_quarter(img, label)

    skew = estimate_skew(img)
    if abs(skew) < MIN_SKEW_DEG:
        return Normalized(img, t1, label, 0.0)
    img, t2 = _rotate_small(img, skew)
    return Normalized(img, t2 @ t1, label, round(skew, 1))
