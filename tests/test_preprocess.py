import cv2
import numpy as np
import pytest

from invoice2json.preprocess import (
    Stages,
    denoise,
    deskew,
    deskew_angle,
    run,
    threshold,
    trim_blank,
)


def _text_page(angle: float) -> np.ndarray:
    """White page with several lines of dark text, rotated by `angle` degrees."""
    page = np.full((400, 560), 255, np.uint8)
    for i, line in enumerate(["TAX INVOICE  No. INV-0042", "GSTIN 27AAPFU0939F1ZV",
                              "CGST 9%   1,234.00", "SGST 9%   1,234.00",
                              "TOTAL    16,180.00"]):
        cv2.putText(page, line, (40, 90 + 55 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    m = cv2.getRotationMatrix2D((280, 200), angle, 1.0)
    return cv2.warpAffine(page, m, (560, 400), borderValue=255)


@pytest.mark.parametrize("angle", [5.0, -5.0, 2.0])
def test_deskew_angle_recovers_rotation_within_one_degree(angle):
    assert deskew_angle(_text_page(angle)) == pytest.approx(angle, abs=1.0)


def test_deskew_angle_of_level_page_is_zero():
    assert abs(deskew_angle(_text_page(0.0))) < 1.0


def test_deskew_straightens_a_tilted_page():
    tilted = _text_page(5.0)
    assert abs(deskew_angle(deskew(tilted))) < 1.0


def test_deskew_of_blank_page_is_noop():
    blank = np.full((50, 50), 255, np.uint8)
    assert deskew_angle(blank) == 0.0
    assert np.array_equal(deskew(blank), blank)


def test_each_stage_can_be_switched_off():
    img = _text_page(5.0)
    off = Stages(deskew=False, denoise=False, threshold=False)
    assert np.array_equal(deskew(img, off), img)
    assert np.array_equal(denoise(img, off), img)
    assert np.array_equal(threshold(img, off), img)


def test_stages_run_by_default_when_called_alone():
    img = _text_page(5.0)
    assert not np.array_equal(deskew(img), img)
    assert not np.array_equal(threshold(img), img)


def test_threshold_output_is_binary():
    out = threshold(_text_page(0.0))
    assert out.dtype == np.uint8
    assert set(np.unique(out).tolist()) == {0, 255}


def test_threshold_handles_uneven_lighting():
    """A shadow across half the page must not swallow the text there."""
    clean = _text_page(0.0)
    shadowed = clean.astype(np.int16)
    shadowed[:, 280:] -= 90  # dark right half, like a phone-photo shadow
    out = threshold(np.clip(shadowed, 0, 255).astype(np.uint8))
    ink_clean = (clean[:, 300:] < 128).mean()
    ink_out = (out[:, 300:] == 0).mean()
    # a global Otsu cutoff turns this whole half black (ink fraction 1.0)
    assert ink_out == pytest.approx(ink_clean, abs=0.01)


def test_denoise_removes_speckle():
    rng = np.random.default_rng(0)
    clean = np.full((60, 60), 200, np.uint8)
    noisy = np.clip(clean + rng.normal(0, 25, clean.shape), 0, 255).astype(np.uint8)
    out = denoise(noisy)
    assert np.abs(out.astype(int) - 200).mean() < np.abs(noisy.astype(int) - 200).mean() / 2


def test_trim_blank_crops_margins():
    img = np.full((50, 80), 255, np.uint8)
    img[10:40, 20:60] = 0
    assert trim_blank(img).shape == (30, 40)


def test_trim_blank_leaves_blank_page_unchanged():
    img = np.full((20, 20), 255, np.uint8)
    assert trim_blank(img).shape == img.shape


def test_run_accepts_rgb_and_returns_binary_grayscale():
    rgb = cv2.cvtColor(_text_page(4.0), cv2.COLOR_GRAY2RGB)
    out = run(rgb)
    assert out.ndim == 2 and out.dtype == np.uint8
    assert set(np.unique(out).tolist()) <= {0, 255}


def test_run_on_a_generated_scan_invoice():
    from invoice2json.corpora.gst import iter_gst

    sample = next(iter_gst("scan"), None)
    if sample is None:
        pytest.skip("no generated GST scans; run scripts/make_gst_dataset.py")
    out = run(np.asarray(sample.image))
    assert set(np.unique(out).tolist()) <= {0, 255}
