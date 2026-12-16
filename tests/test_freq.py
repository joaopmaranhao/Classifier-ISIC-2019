import cv2 as cv
import numpy as np
import pytest

from projeto_pdi import freq


def disk_image(color, bg, h=128, w=160):
    img = np.full((h, w, 3), bg, np.uint8)
    cv.circle(img, (w // 2, h // 2), 30, color, -1)
    return img


def textured(seed, h=128, w=160, mean=(150, 110, 100)):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(0, 12, (h, w, 3)) + mean, 0, 255).astype(np.uint8)
    return cv.GaussianBlur(img, (5, 5), 0)


def test_low_freq_mask_size():
    assert freq.low_freq_mask(64, 80, 0).sum() == 1  # só o DC
    m = freq.low_freq_mask(64, 80, 0.05)  # meio-lado floor(0.05 * 64) = 3
    assert m.sum() == 7 * 7 and m[0, 0] and m[3, 3] and m[-3, -3] and not m[4, 0]


def test_low_freq_mask_is_symmetric():
    # simetria hermitiana: a máscara precisa conter f e -f, senão a imagem de volta não seria real
    m = freq.low_freq_mask(50, 70, 0.07)
    assert np.array_equal(m, np.roll(m[::-1, ::-1], (1, 1), axis=(0, 1)))


def test_fda_lam_zero_is_identity():
    src, tgt = textured(0), textured(1, mean=(90, 140, 200))
    assert np.abs(freq.fda(src, tgt, 0.05, lam=0, max_gain=None).astype(int) - src).max() <= 1


def test_fda_takes_target_mean_color():
    src, tgt = textured(0), textured(1, mean=(90, 140, 200))
    out = freq.fda(src, tgt, 0.05, lam=1, max_gain=None)
    # o DC (média de cada canal) é trocado pelo do alvo
    assert np.allclose(out.mean((0, 1)), tgt.mean((0, 1)), atol=1.0)


def test_fda_half_mix_is_in_between():
    src, tgt = textured(0), textured(1, mean=(90, 140, 200))
    mid = freq.fda(src, tgt, 0.05, lam=0.5, max_gain=None).mean((0, 1))
    assert np.allclose(mid, (src.mean((0, 1)) + tgt.mean((0, 1))) / 2, atol=1.0)


def test_fda_keeps_structure_of_source():
    src = disk_image((60, 40, 40), (200, 160, 140))
    tgt = disk_image((90, 120, 200), (220, 230, 240), h=128, w=160)[:, ::-1]  # outro estilo
    tgt = np.roll(tgt, 40, axis=1)  # e o disco do alvo em outro lugar
    out = freq.fda(src, tgt, 0.03, lam=1, max_gain=None)
    # a borda do disco continua onde estava na origem: as bordas de alta frequência são as da origem
    edges = lambda im: cv.Laplacian(cv.cvtColor(im, cv.COLOR_RGB2GRAY).astype(np.float32), cv.CV_32F)
    corr = np.corrcoef(edges(out).ravel(), edges(src).ravel())[0, 1]
    corr_tgt = np.corrcoef(edges(out).ravel(), edges(tgt).ravel())[0, 1]
    assert corr > 0.9 and corr_tgt < 0.3


def test_fda_keeps_high_frequency_amplitude():
    src, tgt = textured(0), textured(1, mean=(90, 140, 200))
    out = freq.fda(src, tgt, 0.05, lam=1, max_gain=None).astype(float)
    a_out = np.abs(np.fft.fft2(out, axes=(0, 1)))
    a_src = np.abs(np.fft.fft2(src.astype(float), axes=(0, 1)))
    a_tgt = np.abs(np.fft.fft2(tgt.astype(float), axes=(0, 1)))
    low = freq.low_freq_mask(128, 160, 0.05)[..., None] & np.ones(3, bool)
    # fora do quadrado: amplitude da origem (a diferença vem só do arredondamento para uint8)
    assert np.median(np.abs(a_out - a_src)[~low] / (a_src[~low] + 1)) < 0.2
    # dentro: amplitude do alvo
    assert np.allclose(a_out[low], a_tgt[low], rtol=0.05, atol=0.05 * a_tgt[low].max())


def test_fda_shape_mismatch():
    with pytest.raises(ValueError):
        freq.fda(textured(0), textured(1, h=100))


def lesion_and_vignette(seed=0):
    """Origem: lesão escura em pele; alvo: dermatoscópio com vinheta preta e tom diferente."""
    rng = np.random.default_rng(seed)
    src = np.full((300, 300, 3), (205, 160, 150), np.float32) + rng.normal(0, 8, (300, 300, 3))
    cv.circle(src, (160, 150), 50, (90, 60, 55), -1)
    src = np.clip(cv.GaussianBlur(src, (7, 7), 0), 0, 255).astype(np.uint8)
    tgt = np.zeros((300, 300, 3), np.float32)
    cv.circle(tgt, (150, 150), 130, (200, 205, 225), -1)
    tgt = np.clip(cv.GaussianBlur(tgt, (41, 41), 0) + rng.normal(0, 8, (300, 300, 3)), 0, 255).astype(np.uint8)
    return src, tgt


def test_fda_original_destroys_lesion_contrast():
    # documenta o problema que motivou manter a luminância: a lesão (68 níveis) vai a 0
    src, tgt = lesion_and_vignette()
    out = freq.fda(src, tgt, 0.01, lam=0.3, max_gain=None).astype(float)
    assert out[140:160, 150:170].mean() < 0.5 * src[140:160, 150:170].mean()


def test_fda_bounded_gain_limits_amplitude_change():
    src, tgt = lesion_and_vignette()
    out = freq.fda(src, tgt, 0.03, lam=1.0, max_gain=1.25).astype(float)
    a_out = np.abs(np.fft.fft2(out, axes=(0, 1)))
    a_src = np.abs(np.fft.fft2(src.astype(float), axes=(0, 1)))
    low = freq.low_freq_mask(300, 300, 0.03)[..., None] & np.ones(3, bool)
    big = low & (a_src > 0.01 * a_src.max())  # frequências com energia (o arredondamento domina nas outras)
    ratio = a_out[big] / a_src[big]
    assert ratio.min() > 1 / 1.25 - 0.03 and ratio.max() < 1.25 + 0.03
    assert np.abs(ratio - 1).max() > 0.2  # e muda de fato


def test_fda_bounded_keeps_lesion_contrast():
    src, tgt = lesion_and_vignette()
    contrast = lambda im: im[60:80, 60:80].mean() - im[140:160, 150:170].mean()
    out = freq.fda(src, tgt, 0.01, lam=1.0).astype(float)
    assert abs(contrast(out) / contrast(src.astype(float)) - 1) < 0.3


def test_fda_bounded_moves_tint_towards_target():
    src, tgt = lesion_and_vignette()
    out = freq.fda(src, tgt, 0.01, lam=1.0).astype(float)
    tint = lambda im: im[..., 2].mean() - im[..., 0].mean()  # azul - vermelho
    assert tint(src.astype(float)) < tint(out) < tint(tgt.astype(float))


def test_gain_below_one_is_rejected():
    a = textured(0)
    with pytest.raises(ValueError):
        freq.fda(a, textured(1), max_gain=0.8)
