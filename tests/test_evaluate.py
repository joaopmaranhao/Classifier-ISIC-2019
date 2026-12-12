import numpy as np
import pytest

from projeto_pdi import evaluate as ev

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def save(path, classes, y, p, activation="softmax", ids=None):
    ids = np.array(ids or [f"img{i}" for i in range(len(y))])
    np.savez(path, classes=np.array(classes), activation=activation,
             ids_val=ids, y_val=y, p_val=p, ids_test=ids, y_test=y, p_test=p)


def test_multiclass_score_sums_malignant_and_drops_ak(tmp_path):
    y = np.eye(8)[[0, 1, 2, 3]]  # MEL, NV, BCC, AK
    p = np.full((4, 8), 0.125)
    save(tmp_path / "preds.npz", CLASSES, y, p)
    data = ev.load(str(tmp_path), "val")
    assert sorted(data) == ["img0", "img1", "img2"]
    assert data["img0"] == (1, pytest.approx(0.375))
    assert data["img1"][0] == 0


def test_sigmoid_scores_are_normalized(tmp_path):
    y = np.eye(8)[[0]]
    p = np.full((1, 8), 0.5)
    save(tmp_path / "a.npz", CLASSES, y, p, "sigmoid")
    assert ev.load(str(tmp_path / "a.npz"), "val")["img0"][1] == pytest.approx(0.375)


def test_perfect_separation():
    y, s = np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    assert ev.auc(y, s) == 1.0
    assert ev.youden_threshold(y, s) == 0.8
    assert ev.metrics(y, s, 0.8)["bacc"] == 1.0


def test_auc_with_ties():
    assert ev.auc(np.array([0, 1]), np.array([0.5, 0.5])) == 0.5


def test_threshold_comes_from_validation():
    val = {"a": (0, 0.1), "b": (1, 0.9)}
    test = {"c": (0, 0.2), "d": (1, 0.5)}
    assert ev.evaluate(val, test)["test"]["sens"] == 0.0


def test_ensemble_averages_by_id_and_checks_images():
    a, b = {"x": (1, 0.2), "y": (0, 0.4)}, {"y": (0, 0.0), "x": (1, 0.8)}
    assert ev.ensemble([a, b])["x"] == (1, pytest.approx(0.5))
    with pytest.raises(ValueError):
        ev.ensemble([a, {"x": (1, 0.2)}])
