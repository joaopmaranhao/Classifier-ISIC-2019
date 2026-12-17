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


def test_max_score_and_unknown_score(tmp_path):
    y = np.eye(8)[[0]]
    p = np.array([[0.3, 0.1, 0.2, 0.0, 0.1, 0.1, 0.1, 0.1]])
    save(tmp_path / "a.npz", CLASSES, y, p)
    assert ev.load(str(tmp_path / "a.npz"), "val", score="max")["img0"][1] == pytest.approx(0.3)
    assert ev.load(str(tmp_path / "a.npz"), "val")["img0"][1] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        ev.load(str(tmp_path / "a.npz"), "val", score="media")


def test_binary_and_multiclass_runs_share_images(tmp_path):
    y8 = np.eye(8)[[0, 1, 3]]  # MEL, NV, AK: o AK some no binário
    save(tmp_path / "m.npz", CLASSES, y8, np.full((3, 8), 0.125))
    save(tmp_path / "b.npz", ["MALIG"], np.array([[1], [0]]), np.array([[0.9], [0.2]]), "sigmoid",
         ids=["img0", "img1"])
    runs = [ev.load(str(tmp_path / f), "val") for f in ("m.npz", "b.npz")]
    assert sorted(ev.ensemble(runs)) == ["img0", "img1"]


def test_rank_ensemble_ignores_scale():
    # a execução b tem a mesma ordem que a, mas escala comprimida: nos postos as duas pesam igual
    a = {"x": (0, 0.1), "y": (1, 0.9), "z": (1, 0.5)}
    b = {"x": (0, 0.50), "y": (1, 0.52), "z": (1, 0.51)}
    r = ev.ranks(a)
    assert [r[i][1] for i in "xzy"] == pytest.approx([1 / 3, 2 / 3, 1.0])
    e = ev.ensemble([a, b], rank=True)
    assert e["x"][1] < e["z"][1] < e["y"][1]


def test_greedy_picks_best_and_stops():
    y = {f"i{k}": int(k >= 5) for k in range(10)}
    good = {i: (v, v * 0.8 + 0.1 * (int(i[1:]) % 2)) for i, v in y.items()}  # separa perfeito
    noise = {i: (v, (int(i[1:]) * 7 % 10) / 10) for i, v in y.items()}       # aleatório
    chosen, steps = ev.greedy([noise, good, noise])
    assert chosen == [1] and steps == [1.0]


def test_bootstrap_identical_runs_have_zero_difference():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = y * 0.3 + rng.random(200)
    run = {f"i{k}": (int(a), float(b)) for k, (a, b) in enumerate(zip(y, s))}
    better = {i: (a, b + 0.5 * a) for i, (a, b) in run.items()}
    thr = [ev.youden_threshold(*ev.arrays(r, sorted(r))) for r in (run, run, better)]
    bs = ev.bootstrap([run, run, better], thr, n=200)
    assert bs[1]["d_auc"] == (0.0, 0.0) and bs[1]["d_bacc"] == (0.0, 0.0)
    assert bs[2]["d_auc"][0] > 0 and bs[2]["p_melhor_auc"] == 1.0
    lo, hi = bs[0]["auc"]
    assert lo < ev.auc(y, s) < hi


def test_main_runs_end_to_end(tmp_path, capsys):
    rng = np.random.default_rng(1)
    lab = rng.integers(0, 8, 60)
    y = np.eye(8)[lab]
    for k in range(3):
        p = rng.dirichlet(np.ones(8), 60) + y * (k + 1)
        save(tmp_path / f"r{k}.npz", CLASSES, y, p / p.sum(1, keepdims=True))
    ev.main([str(tmp_path / f"r{k}.npz") for k in range(3)]
            + ["--ensemble", "--greedy", "--rank", "--bootstrap", "50", "--test"])
    out = capsys.readouterr().out
    assert "ensemble guloso (postos)" in out and "bootstrap (test" in out


def test_other_scores(tmp_path):
    y = np.eye(8)[[0]]
    p = np.array([[0.5, 0.2, 0.5, 0.9, 0.2, 0.0, 0.0, 0.0]])  # sigmoides (não somam 1)
    save(tmp_path / "a.npz", CLASSES, y, p, "sigmoid")
    f = str(tmp_path / "a.npz")
    assert ev.load(f, "val", score="raw")["img0"][1] == pytest.approx(1.0)
    assert ev.load(f, "val", score="noisyor")["img0"][1] == pytest.approx(0.75)
    # benignas: NV, BKL, DF, VASC (AK fica fora das duas somas)
    assert ev.load(f, "val", score="logratio")["img0"][1] == pytest.approx(np.log(1 + 1e-6) - np.log(0.4 + 1e-6))
