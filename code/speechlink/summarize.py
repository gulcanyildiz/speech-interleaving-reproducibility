"""Speaker-level bootstrap summaries; paired depth contrasts against D=1."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

from .core import seed_for

METRICS = ["decoded_ber", "payload_word_error_rate", "mse", "snr_db", "segsnr_db", "stoi", "raw_ber"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    args = p.parse_args()
    root = Path(args.folder)
    config = json.loads((root / "config.json").read_text())
    with (root / "trials.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = len(config["inputs"])*config["repeats"]*len(config["bers"])*len(config["bad_means"])*len(config["depths"])
    if len(rows) != expected:
        raise ValueError(f"Incomplete run: {len(rows)}/{expected} rows. Resume run before summary.")
    grouped = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in rows:
        key = (float(row["target_ber"]), int(row["bad_mean"]), int(row["depth"]))
        unique = key + (row["clip_id"], int(row["repeat"]))
        if unique in seen:
            raise ValueError("Duplicate trial row.")
        seen.add(unique)
        grouped[key][row["speaker_id"]].append([float(row[m]) for m in METRICS])
    averages = {}
    for key, speakers in grouped.items():
        if len(speakers) != len(config["inputs"]) or any(len(v) != config["repeats"] for v in speakers.values()):
            raise ValueError("Unbalanced speaker/repeat groups.")
        averages[key] = {s: np.mean(v, axis=0) for s, v in speakers.items()}
    summary = []
    for key in sorted(averages):
        pber, bad, depth = key
        speakers = sorted(averages[key])
        values = np.asarray([averages[key][s] for s in speakers])
        baseline = np.asarray([averages[(pber, bad, 1)][s] for s in speakers])
        idx = np.random.default_rng(seed_for(20261120, "bootstrap", pber, bad)).integers(
            0, len(speakers), size=(2000, len(speakers)))
        row = {"target_ber": pber, "bad_mean": bad, "depth": depth,
               "independent_speakers": len(speakers), "repeats_per_speaker": config["repeats"]}
        for j, metric in enumerate(METRICS):
            column = values[:, j]
            if not np.isfinite(column).all():
                row[metric] = row[metric + "_lo"] = row[metric + "_hi"] = float("nan")
            else:
                lo, hi = np.quantile(column[idx].mean(axis=1), [.025, .975])
                row[metric], row[metric+"_lo"], row[metric+"_hi"] = float(column.mean()), float(lo), float(hi)
        for metric in ["stoi", "decoded_ber"]:
            j = METRICS.index(metric)
            diff = values[:, j] - baseline[:, j]
            if np.isfinite(diff).all():
                lo, hi = np.quantile(diff[idx].mean(axis=1), [.025, .975])
                delta = float(diff.mean())
            else:
                delta = lo = hi = float("nan")
            row[metric+"_delta_D1"] = delta
            row[metric+"_delta_D1_lo"], row[metric+"_delta_D1_hi"] = float(lo), float(hi)
        summary.append(row)
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    demo = not config["publication_data"]
    for metric in (["decoded_ber", "segsnr_db"] if demo else ["decoded_ber", "stoi", "segsnr_db"]):
        fig, axes = plt.subplots(1, len(config["bad_means"]), figsize=(4*len(config["bad_means"]), 3.6), squeeze=False, sharey=True)
        for ax, bad in zip(axes.ravel(), config["bad_means"]):
            for depth in config["depths"]:
                points = sorted((r for r in summary if r["bad_mean"] == bad and r["depth"] == depth), key=lambda r:r["target_ber"])
                ys = np.asarray([r[metric] for r in points])
                # A zero error estimate is not replaced by an invented positive BER.
                ys = np.where(ys > 0, ys, np.nan) if metric == "decoded_ber" else ys
                ax.plot([r["target_ber"] for r in points], ys, marker="o", label=f"D={depth}")
            ax.set_xscale("log")
            ax.set_xticks(config["bers"])
            ax.set_xticklabels([f"{v:g}" for v in config["bers"]])
            ax.xaxis.set_minor_formatter(NullFormatter())
            if metric == "decoded_ber":
                ax.set_yscale("log")
            ax.set_title("Independent BSC" if bad == 0 else f"GE: mean bad-state duration {bad} bits")
            ax.set_xlabel("Target raw BER")
            ax.set_ylabel({"decoded_ber":"Decoded payload BER", "stoi":"STOI", "segsnr_db":"Segmental SNR (dB)"}[metric])
            ax.grid(True, alpha=.25)
        axes.ravel()[-1].legend(fontsize=8)
        fig.suptitle("SYNTHETIC TECHNICAL DEMO — NOT RESEARCH RESULTS" if demo else "Speech transmission: speaker-averaged results", fontsize=10)
        fig.tight_layout()
        fig.savefig(figures / f"{metric}.png", dpi=160)
        fig.savefig(figures / f"{metric}.pdf")
        plt.close(fig)
    if not demo:
        fig, ax = plt.subplots(figsize=(6,4))
        target = max(config["bers"])
        for bad in config["bad_means"]:
            points = sorted((r for r in summary if r["target_ber"] == target and r["bad_mean"] == bad), key=lambda r:r["depth"])
            # At 62 kb/s declared extra block wait is (D-1) ms.
            x = [r["depth"]-1 for r in points]
            y = np.asarray([r["stoi"] for r in points])
            low = y - np.asarray([r["stoi_lo"] for r in points])
            high = np.asarray([r["stoi_hi"] for r in points]) - y
            ax.errorbar(x, y, yerr=[np.maximum(low,0),np.maximum(high,0)], marker="o", capsize=3,
                        label="BSC" if bad==0 else f"GE {bad}")
        ax.set(xlabel="Modeled extra block wait vs D=1 (ms)", ylabel="STOI",
               title=f"Quality / modeled buffering tradeoff; target BER={target}")
        ax.legend()
        ax.grid(True, alpha=.25)
        fig.tight_layout()
        fig.savefig(figures / "quality_delay.png", dpi=180)
        fig.savefig(figures / "quality_delay.pdf")
        plt.close(fig)
    print("Saved summary.csv and figures/; intervals resample independent speakers, not Monte Carlo rows.")


if __name__ == "__main__":
    main()
