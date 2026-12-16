import csv
import os

import cv2 as cv
import numpy as np

from projeto_pdi import mosaico

C = mosaico.CLASSES


def fake_isic(root, n=4):
    d = root / "train" / "ISIC_2019_Training_Input"
    os.makedirs(d)
    rows = []
    for i in range(n):
        img = np.zeros((600, 800, 3), np.uint8)
        cv.circle(img, (400, 300), 290, (140, 160, 200), -1)
        cv.circle(img, (400, 300), 80, (50, 60, 90), -1)
        cv.line(img, (150, 120), (650, 480), (20, 20, 20), 5)  # ~4 px no cache, como no ISIC
        cv.imwrite(str(d / f"im{i}.jpg"), img)
        rows.append([f"im{i}", *[1.0 if k == i % 2 else 0.0 for k in range(8)], 0.0])
    with open(root / "train" / "ISIC_2019_Training_GroundTruth.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", *C, "UNK"])
        w.writerows(rows)


def test_mosaico_end_to_end(tmp_path):
    fake_isic(tmp_path / "isic")
    out = tmp_path / "out"
    mosaico.main(["--data-root", str(tmp_path / "isic"), "--out", str(out), "--per-class", "5", "--rows", "1"])
    names = sorted(os.listdir(out))
    assert "estatisticas.csv" in names and "resumo.txt" in names
    assert [n for n in names if n.startswith("mosaico_MEL")] == ["mosaico_MEL_1.png", "mosaico_MEL_2.png"]
    sheet = cv.imread(str(out / "mosaico_MEL_1.png"))
    assert sheet.shape[1] == 150 + len(mosaico.COLUMNS) * mosaico.TILE
    with open(out / "estatisticas.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert all(r["vinheta_agiu"] == "1" and r["lesao_encontrada"] == "1" for r in rows)
    assert all(float(r["pelos_frac"]) > 0 for r in rows)
