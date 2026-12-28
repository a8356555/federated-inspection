"""Draw docs/results-2026-12-27.png from the results JSON: average AP per company and approach."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results-2026-12-27.json"
COMPANIES = {"deck": "橋面", "wall": "牆面", "pavement": "路面"}
# Blue, orange, aqua: distinguishable with colour-blind vision. Every bar also carries its name.
METHODS = {"local": ("各自訓練", "#257de0"), "federated": ("聯邦訓練", "#f47230"), "central": ("集中訓練", "#00b894")}
FONTS = ("Noto Sans CJK TC", "Noto Sans TC", "PingFang TC", "Microsoft JhengHei")


def main() -> None:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in FONTS if name in installed), None)
    if font is None:
        raise SystemExit(f"找不到繁體中文字型，請先安裝其中一種：{'、'.join(FONTS)}")
    plt.rcParams["font.family"] = font

    rows = json.loads(RESULTS.read_text())["rows"]
    # 3.9 inches at 200 dpi is 780 px: sharp on a phone that shows it 390 px wide.
    figure, axes = plt.subplots(len(COMPANIES), 1, figsize=(3.9, 4.4), dpi=200, sharex=True)
    for ax, (company, company_name) in zip(axes, COMPANIES.items(), strict=True):
        for position, (method, (method_name, colour)) in enumerate(METHODS.items()):
            aps = [r["ap"] for r in rows if (r["company"], r["method"]) == (company, method)]
            mean = sum(aps) / len(aps)
            ax.barh(position, mean, height=0.68, color=colour)
            ax.text(mean + 0.015, position, f"{mean:.3f}", va="center", fontsize=10.5, color="#191919")
        ax.set_title(company_name, loc="left", fontsize=12, fontweight="bold", color="#191919", pad=3)
        ax.set_yticks(range(len(METHODS)), [name for name, _ in METHODS.values()], fontsize=10.5, color="#191919")
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb")
    figure.suptitle("辨識裂縫的分數（滿分 1，越長越好）", x=0.03, ha="left", fontsize=11.5, color="#191919")
    figure.tight_layout(rect=(0, 0, 1, 0.99), h_pad=1.0)
    figure.savefig(RESULTS.with_suffix(".png"), facecolor="white")


if __name__ == "__main__":
    main()
