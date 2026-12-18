"""Gera docs/img/ensemble_auc.png a partir das previsões em results/.

    uv run python scripts/figuras.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from projeto_pdi import evaluate as ev

ROOT = Path(__file__).resolve().parent.parent
REFERENCIA = 0.911  # melhor AUC binária do classifier-ISIC2019 (Villeneve), snapshot de 27/11/2026
AZUL, CINZA, TEXTO, SUAVE = "#257de0", "#8a8a8a", "#191919", "#666666"


def main():
    pastas = sorted(p.parent for p in (ROOT / "results").glob("*/preds.npz"))
    nomes = [p.name.removesuffix("_tmp_vinheta_pelos") for p in pastas]
    runs = [ev.load(str(p), "test", score="logratio") for p in pastas]
    runs.append(ev.ensemble(runs))
    nomes.append("Ensemble (7 modelos)")
    aucs = [ev.auc(*ev.arrays(r, sorted(r))) for r in runs]
    ics = [b["auc"] for b in ev.bootstrap(runs, [0.0] * len(runs), n=2000)]
    ordem = sorted(range(len(runs)), key=lambda k: aucs[k])

    fig, ax = plt.subplots(figsize=(8, 4), dpi=160)
    for y, k in enumerate(ordem):
        cor = AZUL if k == len(runs) - 1 else CINZA
        ax.plot(ics[k], [y, y], color=cor, lw=2, solid_capstyle="round")
        ax.plot(aucs[k], y, "o", color=cor, ms=9, mec="white", mew=1.5)
        ax.text(ics[k][1] + 0.0008, y, f"{aucs[k]:.3f}".replace(".", ","), va="center", color=TEXTO, fontsize=9)
    ax.axvline(REFERENCIA, color=SUAVE, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(REFERENCIA + 0.001, 3, "melhor modelo de\nreferência: 0,911", color=SUAVE, fontsize=8.5, va="center")
    ax.set_yticks(range(len(ordem)), [nomes[k] for k in ordem], color=TEXTO, fontsize=9)
    ax.set_xlim(0.865, 0.938)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.set_xlabel("AUC no teste, maligno × benigno (barra: IC 95%, bootstrap)", color=SUAVE, fontsize=9)
    ax.tick_params(length=0, colors=SUAVE)
    ax.tick_params(axis="y", labelcolor=TEXTO)
    ax.grid(axis="x", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    saida = ROOT / "docs" / "img" / "ensemble_auc.png"
    saida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(saida)
    print(saida)


if __name__ == "__main__":
    main()
