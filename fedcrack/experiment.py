"""The whole experiment: check, split, train three ways, then score the exams once at the end."""

import hashlib
import json
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from fedcrack.data import COMPANIES, Tile, load_part, part_folder, read_images, scan_zip, summary, write_split
from fedcrack.federated import fit_federated
from fedcrack.metrics import Exam, at_threshold, best_f1_threshold, bootstrap_gap, interval, verdict
from fedcrack.model import CrackNet, fit, predict

SEEDS = (0, 1, 2)
EPOCHS = 20
DRAWS = 1000
METHODS = ("local", "federated", "central")


def fingerprint(zip_path: Path, seeds: Sequence[int], epochs: int) -> str:
    """Same data, code and settings -> same folder, so finished training is never mixed with older code."""
    digest = hashlib.sha256(repr((tuple(seeds), epochs)).encode())
    for path in [zip_path, *sorted(Path(__file__).parent.glob("*.py"))]:
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()[:12]


def prepare(zip_path: Path, tiles: list[Tile], seeds: Sequence[int], data: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        for company in COMPANIES.values():
            own = [t for t in tiles if t.company == company]
            images = read_images(archive, own)
            for seed in seeds:
                write_split(own, images, company, seed, data / f"seed{seed}")


def train(method: str, seed_dir: Path, workspace: Path, seed: int, epochs: int) -> dict[str, CrackNet]:
    """Return the model each company would use."""
    sites = seed_dir / "sites"
    companies = list(COMPANIES.values())
    if method == "federated":
        return dict.fromkeys(companies, fit_federated(sites, workspace, seed, epochs))
    val = {c: load_part(sites / c, "val") for c in companies}

    def score(model: CrackNet, company: str) -> float:
        x, y = val[company]
        return float(average_precision_score(y, predict(model, x)))

    parts = [load_part(sites / c, "train") for c in companies]
    if method == "local":
        return {
            c: fit(x, y, lambda model, c=c: score(model, c), seed, epochs)
            for c, (x, y) in zip(companies, parts, strict=True)
        }
    x, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    del parts
    return dict.fromkeys(companies, fit(x, y, lambda m: float(np.mean([score(m, c) for c in companies])), seed, epochs))


def save_scores(models: dict[str, CrackNet], seed_dir: Path, out: Path) -> None:
    scores = {}
    for company, model in models.items():
        for part in ("val", "exam"):
            scores[f"{company}_{part}"] = predict(model, load_part(part_folder(seed_dir, company, part), part)[0])
    partial = out.with_suffix(".partial.npz")
    np.savez(partial, **scores)
    partial.rename(out)


def evaluate(data: Path, scores: Path, seeds: Sequence[int], draws: int) -> dict:
    exams: dict[str, list[Exam]] = {c: [] for c in COMPANIES.values()}
    rows = []
    for seed in seeds:
        saved = {m: np.load(scores / f"seed{seed}-{m}.npz") for m in METHODS}
        for company in COMPANIES.values():
            sites, exam = (part_folder(data / f"seed{seed}", company, part) for part in ("val", "exam"))
            val_y, y = np.load(sites / "val_y.npy"), np.load(exam / "exam_y.npy")
            answers = {m: saved[m][f"{company}_exam"] for m in METHODS}
            exams[company].append(Exam(y, np.load(exam / "exam_photo.npy"), answers))
            for method in METHODS:
                threshold = best_f1_threshold(val_y, saved[method][f"{company}_val"])
                ap = float(average_precision_score(y, answers[method]))
                row = {"seed": seed, "company": company, "method": method, "cracked_share": float(y.mean()), "ap": ap}
                rows.append(row | at_threshold(y, answers[method], threshold))

    ap = {(r["seed"], r["company"], r["method"]): r["ap"] for r in rows}
    comparisons = {}
    for better, worse in (("federated", "local"), ("central", "federated")):
        gaps = np.array([[ap[s, c, better] - ap[s, c, worse] for c in exams] for s in seeds])
        average, per_company = bootstrap_gap(exams, better, worse, draws)
        comparisons[f"{better} - {worse}"] = {
            "gap": float(gaps.mean()),
            "interval95": interval(average),
            "by_seed": gaps.mean(axis=1).tolist(),
            "by_company": {
                c: {"gap": float(g), "interval95": interval(per_company[c])}
                for c, g in zip(exams, gaps.mean(axis=0), strict=True)
            },
        }
    main = comparisons["federated - local"]
    company_gaps = [c["gap"] for c in main["by_company"].values()]
    low, high = main["interval95"]
    answer = verdict(main["gap"], low, high, main["by_seed"], company_gaps)
    return {"verdict": answer, "comparisons": comparisons, "rows": rows}


def report(results: dict) -> str:
    lines = [f"{'公司':8}{'做法':10}   AP（三個種子平均）  F1     精確率  召回率  裂縫比例"]
    for company in COMPANIES.values():
        for method in METHODS:
            own = [r for r in results["rows"] if (r["company"], r["method"]) == (company, method)]
            mean = {k: np.mean([r[k] for r in own]) for k in ("ap", "f1", "precision", "recall", "cracked_share")}
            lines.append(f"{company:10}{method:12}" + "".join(f"{v:8.3f}" for v in mean.values()))
    for name, c in results["comparisons"].items():
        low, high = c["interval95"]
        seeds = "、".join(f"{g:+.3f}" for g in c["by_seed"])
        lines.append(f"{name}：AP 差距 {c['gap']:+.3f}，95% 區間 {low:+.3f} 到 {high:+.3f}，各種子 {seeds}")
    lines.append(f"聯邦訓練比各自訓練：{results['verdict']}")
    return "\n".join(lines)


def run(zip_path: Path, work: Path, seeds: Sequence[int] = SEEDS, epochs: int = EPOCHS, draws: int = DRAWS) -> dict:
    tiles = scan_zip(zip_path)
    print(summary(tiles), flush=True)
    print("請先拿上表的大照片數對照資料集說明；對不上就停下來，檢查 source_photo()。", flush=True)
    out = work / f"run-{fingerprint(zip_path, seeds, epochs)}"
    data, scores = out / "data", out / "scores"
    scores.mkdir(parents=True, exist_ok=True)

    prepare(zip_path, tiles, seeds, data)

    for seed in seeds:
        for method in METHODS:
            saved = scores / f"seed{seed}-{method}.npz"
            if saved.exists():
                print(f"種子 {seed} {method}：之前跑完了，沿用", flush=True)
                continue
            started = time.monotonic()
            models = train(method, data / f"seed{seed}", out / "sim" / f"seed{seed}", seed, epochs)
            save_scores(models, data / f"seed{seed}", saved)
            print(f"種子 {seed} {method}：訓練完成，{(time.monotonic() - started) / 60:.1f} 分鐘", flush=True)

    results = evaluate(data, scores, seeds, draws)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(report(results))
    print(f"完整結果：{out / 'results.json'}")
    return results
