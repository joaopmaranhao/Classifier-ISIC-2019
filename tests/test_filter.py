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
    img = lesion(center=(450, 550), radius=60, h=1000, w=1000)
    out = f.crop_lesion(img)
    h, w = out.shape[:2]
    assert h == w < 1000
    ys, xs = np.nonzero(out[..., 0] < 150)
    assert abs(xs.mean() - w / 2) < 6 and abs(ys.mean() - h / 2) < 6


def test_crop_lesion_without_lesion_unchanged():
    img = skin()
    assert f.crop_lesion(img) is img


def test_apply_respects_stage_and_rejects_unknown():
    img = vignette()
    assert f.apply(img, ["pelos"], f.GEOMETRIC) is img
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


def network(img, center=(225, 225), radius=110, n=450, seed=0):
    """Rede pigmentar sintética: traços escuros curtos (8-16 px) em direções aleatórias num disco.

    Com densidade muito maior (n=900, o disco quase todo coberto) alinhamentos por acaso já passam como pelo
    (~1% da imagem): é o limite conhecido do critério de segmento reto.
    """
    rng = np.random.default_rng(seed)
    for _ in range(n):
        r, t = radius * np.sqrt(rng.random()), 2 * np.pi * rng.random()
        x, y = center[0] + r * np.cos(t), center[1] + r * np.sin(t)
        a, length = np.pi * rng.random(), rng.uniform(8, 16)
        dx, dy = length / 2 * np.cos(a), length / 2 * np.sin(a)
        cv.line(img, (round(x - dx), round(y - dy)), (round(x + dx), round(y + dy)), (70, 45, 40), 2)
    return img


def test_hair_mask_ignores_pigment_network():
    img = network(lesion(radius=110))
    assert (f.hair_mask(img) > 0).mean() < 0.005


def test_hair_mask_finds_hair_over_network():
    img = network(lesion(radius=110))
    cv.line(img, (10, 60), (440, 400), (25, 20, 20), 3)
    mask = f.hair_mask(img) > 0
    assert mask[60:400, 10:440].any()
    assert 0.005 < mask.mean() < 0.03


def test_hair_mask_gives_up_when_too_much_is_marked():
    img = skin()
    for y in range(10, 440, 8):
        cv.line(img, (0, y), (449, y), (30, 20, 20), 3)
    assert not f.hair_mask(img, max_frac=0.15).any()
    assert f.hair_mask(img, max_frac=1.0).any()


def test_shades_of_gray_strength():
    img = np.random.default_rng(2).integers(40, 160, (64, 64, 3)).astype(np.uint8)
    img[..., 0] += 80
    assert np.array_equal(f.shades_of_gray(img, strength=0), img)
    full, half = f.shades_of_gray(img).mean((0, 1)), f.shades_of_gray(img, strength=0.5).mean((0, 1))
    assert np.allclose(half, (full + img.mean((0, 1))) / 2, atol=1.5)


def test_crop_lesion_keeps_scale_for_small_lesion():
    img = lesion(radius=20)
    assert f.crop_lesion(img).shape[0] >= 0.7 * 450 - 1


def test_crop_lesion_prefers_lesion_over_dark_edge_strip():
    img = lesion(center=(200, 225), radius=40)
    img[:, 400:] = (60, 40, 60)  # faixa escura na borda, maior que a lesão
    box = f.segment_lesion(img)
    assert box is not None and box[0] < 300


def test_pipeline_filters():
    assert f.FILTERS == ("vinheta", "pelos", "pelos_freq")


# ----------------------------------------------------------------------------- pelos no domínio da frequência
def test_hair_freq_erases_thin_dark_line():
    img = skin()
    cv.line(img, (20, 30), (420, 400), (30, 20, 20), 3)
    out = f.remove_hair_freq(img)
    assert np.abs(out.astype(int) - skin()).mean() < 0.1 * np.abs(img.astype(int) - skin()).mean()


def test_hair_freq_finds_thick_hair():
    img = skin()
    cv.line(img, (20, 400), (430, 60), (40, 30, 30), 7)
    assert (f.hair_mask_freq(img) > 0).mean() > 0.01


def test_hair_freq_ignores_lesion_edge_and_dots():
    img = lesion(radius=110)
    cv.circle(img, (60, 60), 4, (30, 20, 20), -1)
    assert not f.hair_mask_freq(img).any()


def test_hair_freq_ignores_pigment_network():
    assert not f.hair_mask_freq(network(lesion(radius=110))).any()


def test_hair_freq_finds_hair_over_network():
    img = network(lesion(radius=110))
    cv.line(img, (10, 60), (440, 400), (25, 20, 20), 3)
    mask = f.hair_mask_freq(img) > 0
    assert 0.005 < mask.mean() < 0.03


def test_hair_freq_without_candidates():
    # imagem sem nenhum candidato a pelo (regressão: falhava no remap com lista vazia)
    for img in (skin(), np.zeros((450, 450, 3), np.uint8), np.full((450, 450, 3), 255, np.uint8)):
        assert not f.hair_mask_freq(img).any()
        assert np.array_equal(f.remove_hair_freq(img), img)


def test_hair_freq_many_candidates():
    # muitos candidatos (regressão: o remap do OpenCV limitava o mapa a 32767 pontos)
    img = skin()
    for y in range(10, 440, 8):
        cv.line(img, (0, y), (449, y), (30, 20, 20), 3)
    assert not f.hair_mask_freq(img, max_frac=0.15).any()  # cobre demais: desiste
    assert (f.hair_mask_freq(img, max_frac=1.0) > 0).mean() > 0.15


def test_hair_freq_non_square_and_other_sizes():
    for h, w in ((300, 400), (600, 450)):
        img = skin(h, w)
        cv.line(img, (10, 10), (w - 10, h - 10), (30, 20, 20), max(2, round(3 * min(h, w) / 450)))
        assert f.hair_mask_freq(img).shape == (h, w)
        assert (f.hair_mask_freq(img) > 0).mean() > 0.003


def test_hair_freq_via_apply():
    img = skin()
    cv.line(img, (20, 30), (420, 400), (30, 20, 20), 3)
    assert not np.array_equal(f.apply(img, ["pelos_freq"], f.PIXEL), img)


def test_apply_refuses_both_hair_removers():
    img = np.full((64, 64, 3), 128, np.uint8)
    with pytest.raises(ValueError, match="pelos"):
        f.apply(img, ["pelos", "pelos_freq"], f.PIXEL)


def test_inpaint_without_mask_returns_copy():
    img = np.full((32, 32, 3), 90, np.uint8)
    out = f.inpaint(img, np.zeros((32, 32), np.uint8))
    assert out is not img and np.array_equal(out, img)
    mask = np.zeros((32, 32), bool)
    mask[10:12, :] = True
    img[10:12, :] = 0
    assert f.inpaint(img, mask)[11, 16].min() > 60
