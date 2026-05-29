import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import glob, re, csv, os

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SWEEP_DIR = os.path.normpath(os.path.join(OUT_DIR, ".."))   # results/


def parse_tsv(path):
    recall = qps = None
    in_summary = False
    with open(path) as f:
        for line in f:
            if line.startswith("summary_metric"):
                in_summary = True
                continue
            if in_summary:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "recall_at_k":
                    recall = float(parts[1])
                elif parts[0] == "qps":
                    qps = float(parts[1])
    return recall, qps


def load_series(pattern):
    """Return list of (param_value, recall, qps) sorted by param."""
    rows = []
    for path in glob.glob(os.path.join(SWEEP_DIR, "sweep", pattern)):
        m = re.search(r'(?:hf|nt)([\d.]+)\.tsv$', path)
        if not m:
            continue
        param = float(m.group(1))
        recall, qps = parse_tsv(path)
        if recall is not None and qps is not None:
            rows.append((param, recall, qps))
    rows.sort(key=lambda x: x[0])
    return rows


def pareto_front(points):
    """
    Efficient frontier for recall/QPS tradeoff.
    A point is Pareto-optimal if no other point has BOTH higher recall AND higher QPS.
    Sort by QPS desc, keep points where recall strictly increases.
    """
    pts = sorted(points, key=lambda p: -p[1])  # sort by QPS descending
    front = []
    max_recall = -1
    for r, q in pts:
        if r > max_recall:
            max_recall = r
            front.append((r, q))
    front.sort(key=lambda p: p[0])             # sort by recall for plotting
    return front


SERIES = [
    # (pattern, color, marker, linestyle, label_template)
    ("seismic",   "#2563EB", "o", "-",  "SEISMIC (heapFactor)"),
    ("lsh",       "#DC2626", "s", "--", "LSH-Block-SEISMIC (numTables)"),
    ("lshbuild",  "#16A34A", "^", "-.", "LSH-Build-SEISMIC (heapFactor)"),
]


def make_pareto_plot(dataset_prefix, bf_recall, bf_qps, out_file, title):
    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    for key, color, marker, ls, label in SERIES:
        if key == "lsh":
            pattern = f"{dataset_prefix}_lsh_nt*.tsv"
        else:
            pattern = f"{dataset_prefix}_{key}_hf*.tsv"

        rows = load_series(pattern)
        if not rows:
            continue
        pts = [(r, q) for _, r, q in rows]
        front = pareto_front(pts)

        rx, ry = zip(*pts)
        ax.scatter(rx, ry, color=color, marker=marker,
                   s=40, zorder=4, alpha=0.4)
        if front:
            fx, fy = zip(*front)
            ax.plot(fx, fy, color=color, lw=2.2, zorder=3,
                    linestyle=ls, label=label, marker=marker,
                    markersize=6)

    # BruteForce
    ax.scatter([bf_recall], [bf_qps], color="#555555", s=130,
               marker="D", zorder=6, label="BruteForce (exact)")
    ax.annotate("BruteForce", xy=(bf_recall, bf_qps),
                xytext=(-8, 6), textcoords="offset points",
                fontsize=8.5, color="#555555", ha="right")

    ax.set_xlabel("Recall@10  →", fontsize=12)
    ax.set_ylabel("QPS  →", fontsize=12)
    ax.set_title(title + "\nвыше и правее = лучше",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.92)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"{int(x):,}".replace(",", " ")))

    fig.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_file}")


# ── SciFact ───────────────────────────────────────────────────────────────────
make_pareto_plot(
    dataset_prefix="scifact",
    bf_recall=1.000, bf_qps=1_075,
    out_file=os.path.join(OUT_DIR, "scifact_recall_qps.png"),
    title="SciFact TF-IDF  (5 183 docs, 300 queries, k=10)",
)

# ── MS MARCO ─────────────────────────────────────────────────────────────────
make_pareto_plot(
    dataset_prefix="msmarco",
    bf_recall=1.000, bf_qps=14.1,
    out_file=os.path.join(OUT_DIR, "msmarco_recall_qps.png"),
    title="MS MARCO SPLADE 100k  (100 000 docs, 300 queries, k=10)",
)