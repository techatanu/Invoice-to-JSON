"""Image cleaning before OCR: deskew, denoise, adaptive threshold.

Each stage can be switched off through `Stages`, so the eval can run the
preprocessing ablation (all on vs. all off) on the OCR-based approaches.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Stages:
    deskew: bool = True
    denoise: bool = True
    threshold: bool = True


ALL_ON = Stages()
ALL_OFF = Stages(deskew=False, denoise=False, threshold=False)

_MIN_TEXT_PIXELS = 50
_MIN_ROTATION_DEG = 0.3


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _text_mask(gray: np.ndarray) -> np.ndarray:
    """Dark-ink pixels as 255. Adaptive, so shadows are not mistaken for text."""
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 31, 15)
    # drop isolated specks so they don't stretch the bounding rectangle
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def deskew_angle(img: np.ndarray) -> float:
    """How far the page is rotated, in degrees, counter-clockwise positive
    (the `cv2.getRotationMatrix2D` convention). 0.0 if there is no text."""
    pts = cv2.findNonZero(_text_mask(to_gray(img)))
    if pts is None or len(pts) < _MIN_TEXT_PIXELS:
        return 0.0
    angle = cv2.minAreaRect(pts)[-1]
    # the rectangle angle's range differs across OpenCV versions ([-90, 0) vs
    # (0, 90]); a rectangle is the same every 90 degrees, so fold to [-45, 45)
    angle = (angle + 45) % 90 - 45
    return -float(angle)


def deskew(img: np.ndarray, stages: Stages = ALL_ON) -> np.ndarray:
    if not stages.deskew:
        return img
    angle = deskew_angle(img)
    if abs(angle) < _MIN_ROTATION_DEG:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    # grow the canvas so rotated corners are not cut off
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def denoise(img: np.ndarray, stages: Stages = ALL_ON) -> np.ndarray:
    if not stages.denoise:
        return img
    gray = to_gray(img)
    return cv2.fastNlMeansDenoising(gray, None, h=15, templateWindowSize=7,
                                    searchWindowSize=21)


def threshold(img: np.ndarray, stages: Stages = ALL_ON) -> np.ndarray:
    if not stages.threshold:
        return img
    # local mean per 31px block copes with phone-photo shadows, where a single
    # global (Otsu) cutoff blacks out the darker half of the page
    return cv2.adaptiveThreshold(to_gray(img), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 15)


def trim_blank(img: np.ndarray, white: int = 245) -> np.ndarray:
    """Crop near-white margins."""
    ink = to_gray(img) < white
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    if rows.size == 0:
        return img
    return img[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


def run(img: np.ndarray, stages: Stages = ALL_ON) -> np.ndarray:
    """Full chain on an RGB or grayscale array; returns grayscale (binary if
    the threshold stage is on)."""
    out = trim_blank(to_gray(img))
    out = deskew(out, stages)
    out = denoise(out, stages)
    return threshold(out, stages)
