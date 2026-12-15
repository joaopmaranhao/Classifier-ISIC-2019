import cv2 as cv
import numpy as np
import pytest

from projeto_pdi import filter as f

SKIN = (200, 160, 140)


def skin(h=450, w=450):
    return np.full((h, w, 3), SKIN, np.uint8)


def lesion(center=(225, 225), radius=60, h=450, w=450):
    img = skin(h, w)
    cv.circle(img, center, radius, (90, 60, 50), -1)
    return img


def vignette(h=450, w=600, radius=250):
    img = np.zeros((h, w, 3), np.uint8)
    cv.circle(img, (w // 2, h // 2), radius, SKIN, -1)
    return img


def test_shades_of_gray_reduces_color_cast():
    img = np.random.default_rng(0).integers(40, 160, (64, 64, 3)).astype(np.uint8)
    img[..., 0] += 80  # dominante vermelha
    out = f.shades_of_gray(img)
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert np.ptp(out.mean(axis=(0, 1))) < 0.2 * np.ptp(img.mean(axis=(0, 1)))


def test_shades_of_gray_black_image_unchanged():
    img = np.zeros((8, 8, 3), np.uint8)
    assert np.array_equal(f.shades_of_gray(img), img)


def test_crop_vignette_removes_black_border():
    img = vignette()
    out = f.crop_vignette(img)
    dark = lambda x: (x.sum(axis=2) == 0).mean()
    assert dark(out) < dark(img) / 4


def test_crop_vignette_ignores_images_without_border():
    img = lesion()
    assert f.crop_vignette(img) is img


def test_remove_hair_erases_thin_dark_line():
    img = skin()
    cv.line(img, (20, 30), (420, 400), (30, 20, 20), 3)
    out = f.remove_hair(img)
    assert np.abs(out.astype(int) - skin()).mean() < 0.1 * np.abs(img.astype(int) - skin()).mean()


def test_remove_hair_keeps_lesion_and_dots():
    img = lesion()
    cv.circle(img, (60, 60), 4, (30, 20, 20), -1)
    assert np.array_equal(f.remove_hair(img), img)


def test_crop_lesion_centers_on_lesion():
    img = lesion(center=(130, 300), radius=50)
    out = f.crop_lesion(img)
    h, w = out.shape[:2]
    assert h == w < 450
    ys, xs = np.nonzero(out[..., 0] < 150)
    assert abs(xs.mean() - w / 2) < 6 and abs(ys.mean() - h / 2) < 6


def test_crop_lesion_without_lesion_unchanged():
    img = skin()
    assert f.crop_lesion(img) is img


def test_apply_respects_stage_and_rejects_unknown():
    img = vignette()
    assert f.apply(img, ["cor"], f.GEOMETRIC) is img
    assert f.apply(img, ["vinheta"], f.GEOMETRIC).shape != img.shape
    with pytest.raises(ValueError):
        f.apply(img, ["vinhetta"], f.PIXEL)


def test_shades_of_gray_matches_reference_formula():
    img = np.random.default_rng(1).integers(0, 256, (50, 60, 3)).astype(np.uint8)
    x = img.astype(np.float64)
    illum = np.power(np.power(x, 6).mean(axis=(0, 1)), 1 / 6)
    gain = np.linalg.norm(illum) / (np.sqrt(3) * illum)
    assert np.array_equal(f.shades_of_gray(img), np.clip(x * gain, 0, 255).round().astype(np.uint8))


def test_crop_vignette_on_large_image_matches_circle():
    img = vignette(h=1536, w=2048, radius=700)
    out = f.crop_vignette(img, keep=1.0)
    assert abs(out.shape[0] - 1400) < 24 and abs(out.shape[1] - 1400) < 24


def test_dark_hair_touching_vignette_is_not_border():
    img = vignette()
    cv.line(img, (60, 40), (540, 420), (15, 10, 10), 3)  # pelo escuro que atravessa a borda
    on_hair = f.hair_mask(cv.resize(f.crop_vignette(img), (450, 450), interpolation=cv.INTER_AREA))
    assert on_hair.mean() > 0
    assert not f.border_mask(img)[225, 300]  # centro do pelo, dentro do círculo


def test_hair_removed_after_lesion_crop():
    img = vignette(h=600, w=800, radius=290)
    cv.circle(img, (400, 300), 80, (50, 60, 90), -1)
    cv.line(img, (150, 120), (650, 480), (20, 20, 20), 3)
    zoomed = cv.resize(f.crop_lesion(img), (450, 450), interpolation=cv.INTER_AREA)
    assert f.hair_mask(zoomed).mean() / 255 > 0.01
