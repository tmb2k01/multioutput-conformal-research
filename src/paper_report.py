"""Reproducible score study and cross-study research synthesis from saved results."""

import base64
import html
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .experiment import write_csv
from .report import html_table, paragraphs_html, style, text_pages
from .study import digest, read_rows
from .study_report import MAIN_ALPHA, StudyResults

METHODS = ["standard", "classwise", "clustered"]
SCORES = ["ip", "margin", "pip"]
ACCURACIES = [70, 80, 90, 95]
METRIC_EXPLANATIONS = [
    "Correct single-label predictions (% of examples), also called correct singleton rate, "
    "counts test examples where the prediction set contains exactly one joint label tuple "
    "and that tuple is correct, divided by ALL test examples. It is not accuracy among "
    "singletons. A set {red car, blue car} is not a singleton even when it covers the truth. "
    "A set {red car} counts only when the true label is red car.",
    "Why zeros occur: attaining 95% coverage with a model below 95% accuracy requires "
    "recovering some point-prediction errors. Here low true-label probabilities on errors "
    "often force large sets. If no correct singleton is returned, this rate is zero even "
    "when coverage is 95% or higher. Wrong singletons do not count either. The set-composition "
    "figure distinguishes multiple candidates, correct singletons, wrong singletons, and "
    "empty sets. A displayed 0.00 can also be a small positive rate rounded to two decimals.",
    "Average per-class coverage shortfall (pp), also called macro class undercoverage, "
    "is mean(max(95% − class coverage, 0)) across observed joint classes. Every class gets "
    "equal weight, regardless of frequency. Class coverages 90%, 95%, and 98% give shortfalls "
    "5, 0, and 0 percentage points: their average is 1.67 pp. Above-target classes cannot "
    "cancel below-target classes. A joint class is a complete tuple such as red car.",
    "Zero class shortfall means no observed class fell below target; it does not mean "
    "the sets are small. Returning all 132 labels gives zero shortfall and 100% coverage "
    "but no correct singletons. Absent test classes are omitted; rare-class estimates are "
    "noisy. Finite-sample shortfalls are empirical diagnostics, not by themselves a "
    "failure of the distributional conformal guarantee.",
]
METRICS = [
    "mean_joint_set_size",
    "joint_coverage",
    "correct_singleton_rate",
    "joint_classwise_undercoverage_gap",
    "mean_covered_information_bits",
]
PIP_SOURCE = "https://arxiv.org/html/2406.08884v1"


def paired_interval(values):
    """Exploratory paired-seed Student interval, not an equivalence test."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    # Avoid silently using a normal approximation for very small seed counts.
    critical = {
        2: 12.706,
        3: 4.303,
        4: 3.182,
        5: 2.776,
        6: 2.571,
        7: 2.447,
        8: 2.365,
        9: 2.306,
        10: 2.262,
    }.get(n)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    half = critical * sd / np.sqrt(n) if critical else float("nan")
    return dict(mean=mean, std=sd, ci95_low=mean - half, ci95_high=mean + half)


def render(output, title, sections, plots, tables=()):
    """Save offline HTML, vector PDF, and individually reusable figure artifacts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    doc = [f"<h1>{html.escape(title)}</h1>"]
    with PdfPages(output / "report.pdf") as pdf:
        pdf.infodict()["Title"] = title
        for heading, paragraphs in sections:
            text_pages(pdf, heading, paragraphs)
            doc.append(
                f"<section><h2>{html.escape(heading)}</h2>"
                + paragraphs_html(paragraphs)
                + "</section>"
            )
        for key, caption, plotter in plots:
            fig = plotter()
            for ext in ["png", "svg", "pdf"]:
                fig.savefig(figures / f"{key}.{ext}", dpi=160, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            text_pages(pdf, key.replace("_", " ").title(), [caption])
            encoded = base64.b64encode((figures / f"{key}.png").read_bytes()).decode()
            doc.append(
                f'<figure><img alt="{html.escape(key)}" '
                f'src="data:image/png;base64,{encoded}">'
                f"<figcaption>{html.escape(caption)}</figcaption></figure>"
            )
        for heading, headers, rows in tables:
            doc.append(
                f"<section><h2>{html.escape(heading)}</h2>"
                + html_table(headers, rows)
                + "</section>"
            )
            # Keep long tables readable in the PDF, including all cases.
            for start in range(0, len(rows), 18):
                fig, ax = plt.subplots(figsize=(13, 8))
                ax.axis("off")
                table = ax.table(
                    cellText=rows[start : start + 18],
                    colLabels=headers,
                    loc="center",
                    cellLoc="center",
                )
                table.auto_set_font_size(False)
                table.set_fontsize(8)
                table.scale(1, 1.8)
                fig.suptitle(heading)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
    css = (
        "body{font:16px/1.6 system-ui;margin:0;background:#eef2f7;color:#17233b}"
        "main{max-width:1200px;margin:auto;padding:40px;background:white}"
        "img{width:100%}figure{margin:36px 0}figcaption{color:#526176}"
        "table{border-collapse:collapse;font-size:13px;width:100%}"
        "td,th{padding:9px;border-bottom:1px solid #ddd;text-align:right}"
        "td:first-child,th:first-child{text-align:left}.table-scroll{overflow:auto}"
    )
    (output / "report.html").write_text(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{css}</style></head>"
        "<body><main>" + "".join(doc) + "</main></body></html>"
    )


def quality_plot(rows):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    panels = [
        ("mean_joint_set_size", 1, "Mean joint set size"),
        ("joint_coverage", 100, "Actual joint coverage (%)"),
        ("correct_singleton_rate", 100, "Correct single-label predictions (% of examples)"),
        ("joint_classwise_undercoverage_gap", 100, "Average per-class coverage shortfall (pp)"),
    ]
    for ax, (metric, scale, label) in zip(axes.flat, panels, strict=True):
        for i, method in enumerate(METHODS):
            for j, score in enumerate(SCORES):
                means, low, high = [], [], []
                for a in ACCURACIES:
                    vals = [
                        float(r[metric]) * scale
                        for r in rows
                        if r["block"] == f"accuracy-{a}"
                        and r["case"] == f"{method}-{score}"
                        and float(r["alpha"]) == MAIN_ALPHA
                    ]
                    means.append(np.mean(vals))
                    low.append(min(vals))
                    high.append(max(vals))
                ax.plot(
                    ACCURACIES,
                    means,
                    color=f"C{i}",
                    linestyle=["-", "--", ":"][j],
                    marker=["o", "s", "^"][j],
                    label=f"{method} / {score}",
                )
                ax.fill_between(ACCURACIES, low, high, color=f"C{i}", alpha=0.05)
        ax.set(xlabel="Expected joint model accuracy (%)", ylabel=label)
        ax.set_xticks(ACCURACIES)
        ax.grid(alpha=0.3)
        if metric == "joint_coverage":
            ax.axhline(95, color="black", linewidth=1)
        elif metric == "correct_singleton_rate":
            ax.set_ylim(0, 100)
        else:
            ax.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Model quality across every method and score · 95% target")
    return fig


def set_composition_plot(rows):
    """Show why correct singleton counts can be zero despite good coverage."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.90, bottom=0.12, wspace=0.14, hspace=0.28)
    cases = [f"{m}-{s}" for m in METHODS for s in SCORES]
    for ax, accuracy in zip(axes.flat, ACCURACIES, strict=True):
        components = []
        for case in cases:
            selected = [
                r
                for r in rows
                if r["block"] == f"accuracy-{accuracy}"
                and r["case"] == case
                and float(r["alpha"]) == MAIN_ALPHA
            ]
            correct, singleton, empty = [
                np.mean([float(r[key]) for r in selected])
                for key in ["correct_singleton_rate", "singleton_rate", "empty_set_rate"]
            ]
            components.append([correct, singleton - correct, 1 - empty - singleton, empty])
        components = np.asarray(components) * 100
        left = np.zeros(len(cases))
        for j, (label, color) in enumerate(
            [
                ("One candidate, correct", "#16a34a"),
                ("One candidate, wrong", "#f59e0b"),
                ("Two or more candidates", "#3b82f6"),
                ("Empty set", "#94a3b8"),
            ]
        ):
            ax.barh(range(len(cases)), components[:, j], left=left, label=label, color=color)
            left += components[:, j]
        ax.set_yticks(range(len(cases)), [c.replace("-", " / ") for c in cases], fontsize=8)
        ax.set(
            xlim=(0, 100),
            title=f"{accuracy}% expected model accuracy",
            xlabel="Share of all test examples (%)",
        )
        ax.grid(axis="x", alpha=0.2)
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Why can correct single-label predictions be zero? · 95% coverage target")
    return fig


def score_heatmap(rows, metric, scale, title):
    blocks = list(dict.fromkeys(r["block"] for r in rows))
    cases = [f"{m}-{s}" for m in METHODS for s in SCORES]
    grid = [
        [
            np.mean(
                [
                    float(r[metric]) * scale
                    for r in rows
                    if r["block"] == b and r["case"] == c and float(r["alpha"]) == MAIN_ALPHA
                ]
            )
            for c in cases
        ]
        for b in blocks
    ]
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    image = ax.imshow(grid, aspect="auto", cmap="viridis")
    for i, line in enumerate(grid):
        for j, val in enumerate(line):
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
                bbox=dict(facecolor="black", alpha=0.3, edgecolor="none", pad=1),
            )
    ax.set_xticks(range(len(cases)), cases, rotation=35, ha="right")
    ax.set_yticks(range(len(blocks)), blocks)
    ax.set_title(title + " · 95% target")
    fig.colorbar(image, ax=ax)
    return fig


def score_contrasts(data):
    rows = []
    for block in data.spec["blocks"]:
        b = block["name"]
        for method in METHODS:
            for score in SCORES:
                for alpha in data.alphas:
                    for metric in METRICS:
                        reference = data.values(b, f"{method}-ip", metric, alpha)
                        difference = data.values(b, f"{method}-{score}", metric, alpha) - reference
                        # Practical bounds fixed before reading numerical results.
                        bound = 0.05 * reference.mean() if metric == "mean_joint_set_size" else 0.02
                        if metric == "mean_covered_information_bits":
                            bound = 0.1
                        stats = paired_interval(difference)
                        inside = stats["ci95_low"] >= -bound and stats["ci95_high"] <= bound
                        rows.append(
                            dict(
                                block=b,
                                method=method,
                                score=score,
                                reference="ip",
                                alpha=alpha,
                                metric=metric,
                                n_seeds=len(reference),
                                practical_bound=bound,
                                interval_inside_bound=inside,
                                **stats,
                            )
                        )
    write_csv(data.output / "score_contrasts.csv", rows)
    return rows


def build_score_report(spec, plans, rows, runs, output):
    style()
    data = StudyResults(spec, plans, rows, runs, output)
    data.export()
    contrasts = score_contrasts(data)
    baseline = data.mean("accuracy-70", "standard-ip", "mean_joint_set_size")
    improved = data.mean("accuracy-95", "standard-ip", "mean_joint_set_size")
    claims = [
        f"At 95% nominal coverage, standard/IP mean set size changes from {baseline:.2f} "
        f"at 70% expected accuracy to {improved:.2f} at 95%. This is a "
        f"{100 * (1 - improved / baseline):.1f}% reduction with the calibration budget fixed."
    ]
    for b in spec["blocks"]:
        name = b["name"]
        spans = []
        for method in METHODS:
            sizes = [data.mean(name, f"{method}-{s}", "mean_joint_set_size") for s in SCORES]
            spans.append(f"{method}: {min(sizes):.2f}–{max(sizes):.2f}")
        claims.append(b["title"] + "; set-size ranges across scores: " + "; ".join(spans) + ".")
    eligible = [r for r in contrasts if r["score"] != "ip" and r["alpha"] == MAIN_ALPHA]
    claims += [
        f"Of {len(eligible)} primary-target score/metric contrasts, "
        f"{sum(r['interval_inside_bound'] for r in eligible)} have their exploratory "
        "paired 95% interval wholly inside the declared practical bound. "
        "The complete table is score_contrasts.csv. Effects outside a bound and "
        "imprecise intervals both prevent a blanket claim of negligible score effects.",
        "Read singleton gains together with mean size, empty sets, and actual coverage. "
        "Classwise CP targets each joint class; clustered CP pools score-similar classes; "
        "standard CP targets the population mixture. Their guarantees and tradeoffs differ.",
    ]
    design = [
        spec["description"],
        f"{len(plans)} cases × {len(data.seeds)} seeds × {len(data.alphas)} targets = "
        f"{len(rows)} evaluations. Dimensions: 12 × 11; 30,000 observations/seed; "
        "20% clustering, 40% calibration, 40% test. Default calibration budget 12,000. "
        "Exact probability, label and argmax equality is verified on every split within "
        "each block. Across accuracy blocks labels and split streams stay fixed; "
        "correctness is intentionally changed.",
        "IP = 1 − q(y); margin = max(z≠y) q(z) − q(y); "
        "PIP = 1 − q(y) + sum(r < rank(y)) q[r]/r. "
        "Here q is the full joint product distribution. Ranks descend by probability, "
        "with flattened label index breaking ties. PIP follows Eq. 8 of Melki et al. "
        "(2024): " + PIP_SOURCE,
        "Smaller mean sets measure efficiency; singleton rate measures one operational "
        "notion of informativeness. Correct singleton rate excludes wrong singletons. "
        "Covered information log2(132/size) is zero for empty sets or missed truth. "
        "Class undercoverage averages max(target − class coverage, 0) over observed "
        "classes, so absent classes need a separate support audit.",
        "Practical bounds: ±5% of the same-method IP mean set size; ±2 percentage "
        "points for coverage, correct singleton rate, and class undercoverage; ±0.1 "
        "covered information bits. Paired seed differences and exploratory Student-t "
        "95% intervals are exported. With five seeds these are approximate and "
        "unadjusted for multiplicity, not a confirmatory equivalence analysis. "
        "Bounds are retained from the initial analysis. The primary target was revised "
        "from 90% to 95% and the accuracy sweep from 80–98% to 70–95% on request after "
        "the initial results; this is an exploratory revision.",
    ]
    limits = [
        "Synthetic probabilities are generated conditional on correctness; these are "
        "controlled interventions, not trained-model improvements or real-data evidence. "
        "Accuracy is not a complete measure of probability quality.",
        "Crossing a coverage target can cause a sharp transition from recovering "
        "errors with large sets to mostly singleton or empty predictions. "
        "Inspect every saved target; 95% is the revised primary target.",
        "The heterogeneous and sparse blocks test interactions with method and score. "
        "This is a contextual sweep, not a full factorial crossing of every original "
        "balance, loss and budget level with every score. No universal factor ranking "
        "or statistical insignificance claim follows from these experiments.",
        "Source runs and hashes: source_runs.csv. Exact controls: controls.json. "
        "Replay: python -m src study experiments/study-conformal-score.yaml "
        "--manifest docs/standard-studies/conformal-score/study.json.",
    ]
    plots = [
        (
            "model_quality",
            "Same generator except accuracy; all nine method/score pairs. "
            "Lines are seed means, shaded bands are observed seed ranges, not confidence "
            "intervals. Other panels expose the cost of smaller sets.",
            lambda: quality_plot(rows),
        )
    ]
    plots.append(
        (
            "set_composition",
            "Every bar partitions all test examples into four disjoint outcomes. Only the "
            "green segment counts toward correct singleton rate; blue sets can still cover "
            "the truth. Bars show seed means at 95% target coverage.",
            lambda: set_composition_plot(rows),
        )
    )
    for key, metric, scale, title in [
        ("set_size", "mean_joint_set_size", 1, "Mean joint set size"),
        (
            "correct_singletons",
            "correct_singleton_rate",
            100,
            "Correct single-label predictions (% of examples)",
        ),
        ("coverage", "joint_coverage", 100, "Actual joint coverage (%)"),
        (
            "class_undercoverage",
            "joint_classwise_undercoverage_gap",
            100,
            "Average per-class coverage shortfall (pp)",
        ),
    ]:
        plots.append(
            (
                key,
                "Seed means. Each row fixes predictions and calibration budget "
                "across all nine columns. Imbalanced-class metrics omit unobserved "
                "test classes; consult raw class support.",
                lambda m=metric, s=scale, t=title: score_heatmap(rows, m, s, t),
            )
        )
    tables = []
    for b in spec["blocks"]:
        values = []
        for c in b["cases"]:
            line = [c["label"]]
            for metric, scale in [
                ("mean_joint_set_size", 1),
                ("joint_coverage", 100),
                ("correct_singleton_rate", 100),
                ("joint_classwise_undercoverage_gap", 100),
            ]:
                s = data.stat(b["name"], c["name"], metric)
                line.append(f"{s['mean'] * scale:.2f} ± {s['std'] * scale:.2f}")
            values.append(line)
        tables.append(
            (
                b["title"],
                [
                    "Method / score",
                    "Set size",
                    "Coverage %",
                    "Correct single-label %",
                    "Class shortfall pp",
                ],
                values,
            )
        )
    render(
        output,
        spec["title"],
        [
            ("Findings", claims),
            ("Design and scores", design),
            ("How to read the metrics", METRIC_EXPLANATIONS),
            ("Interpretation and reproducibility", limits),
        ],
        plots,
        tables,
    )
    (output / "report_manifest.json").write_text(
        json.dumps(
            {
                "study_sha256": digest(output / "study.json"),
                "comparison_sha256": digest(output / "comparison.csv"),
                "primary_alpha": MAIN_ALPHA,
                "report_source_sha256": digest(__file__),
                "n_cases": len(plans),
                "n_rows": len(rows),
                "n_figures": len(plots),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Score study report: {output / 'report.html'}", flush=True)


def build_paper_report(root="docs/standard-studies", output=None):
    """Synthesize all original controls repeated with three scores and the fourth study."""
    style()
    root = Path(root)
    output = Path(output or root / "paper-summary")
    groups = ["label-balance", "prediction-loss", "calibration-size"]
    sources, combined, run_index = [], [], {}
    for group in groups + ["conformal-score"]:
        for score in SCORES if group != "conformal-score" else ["crossed"]:
            directory = root / (group if score in {"ip", "crossed"} else f"{group}-{score}")
            manifest = json.loads((directory / "report_manifest.json").read_text())
            if manifest.get("primary_alpha") != MAIN_ALPHA:
                raise ValueError(f"Rebuild the report at 95% primary coverage: {directory}")
            if manifest["comparison_sha256"] != digest(directory / "comparison.csv"):
                raise ValueError(f"Comparison changed after report generation: {directory}")
            study = json.loads((directory / "study.json").read_text())
            if manifest["study_sha256"] != digest(directory / "study.json"):
                raise ValueError(f"Study manifest changed: {directory}")
            source_rows = read_rows(directory / "source_runs.csv")
            for source in source_rows:
                run_index[group, score, source["block"], source["case"]] = Path(source["run"])
                path = Path(source["run"])
                for filename in ["config.yaml", "metrics.csv", "prediction_metrics.csv"]:
                    # config.yaml is exported as config_sha256 in existing reports.
                    key = {
                        "config.yaml": "config_sha256",
                        "metrics.csv": "metrics_sha256",
                        "prediction_metrics.csv": "prediction_metrics_sha256",
                    }[filename]
                    if digest(path / filename) != source[key]:
                        raise ValueError(f"Source run changed: {path / filename}")
            rows = read_rows(directory / "comparison.csv")
            for row in rows:
                row.update(study_group=group, study_score=score)
                combined.append(row)
            sources.append(
                dict(
                    study_group=group,
                    score=score,
                    report=str(directory.resolve()),
                    comparison_sha256=digest(directory / "comparison.csv"),
                    study_sha256=digest(directory / "study.json"),
                    primary_alpha=MAIN_ALPHA,
                    n_rows=len(rows),
                    created_at_utc=study["created_at_utc"],
                )
            )
    output.mkdir(parents=True, exist_ok=True)
    checked = 0
    for (group, score, block, case), path in run_index.items():
        if group == "conformal-score" or score == "ip":
            continue
        baseline_path = run_index[group, "ip", block, case]
        for seed in [42, 43, 44, 45, 46]:
            with (
                np.load(path / f"seed-{seed}/probabilities.npz", allow_pickle=False) as cache,
                np.load(
                    baseline_path / f"seed-{seed}/probabilities.npz", allow_pickle=False
                ) as reference,
            ):
                for split in ["clustering", "calibration", "test"]:
                    for suffix in ["y", "p0", "p1"]:
                        key = f"{split}_{suffix}"
                        if not np.array_equal(cache[key], reference[key]):
                            raise ValueError(f"Cross-score pairing failed: {group}/{block}/{case}")
                checked += 1
    (output / "cross_score_controls.json").write_text(
        json.dumps(
            {
                "checked_seed_pairs": checked,
                "exact_labels_and_probabilities_matched_on_all_splits": True,
                "reference_score": "ip",
            },
            indent=2,
        )
        + "\n"
    )
    # The balance audit adds columns; write_csv expects all rows to share the schema.
    fields = list(dict.fromkeys(k for row in combined for k in row))
    write_csv(output / "all_evaluations.csv", [{k: r.get(k, "") for k in fields} for r in combined])
    write_csv(output / "sources.csv", sources)
    fourth = [r for r in combined if r["study_group"] == "conformal-score"]

    def vals(group, score, block, case, metric, alpha=MAIN_ALPHA):
        rows = [
            r
            for r in combined
            if r["study_group"] == group
            and r["study_score"] == score
            and r["block"] == block
            and r["case"] == case
            and float(r["alpha"]) == alpha
        ]
        return np.array([float(r[metric]) for r in sorted(rows, key=lambda r: int(r["seed"]))])

    def mean(group, score, block, case, metric):
        return vals(group, score, block, case, metric).mean()

    # Export an explicit paired table for model, method, and nuisance interventions.
    effects = []
    for case in [f"{m}-{s}" for m in METHODS for s in SCORES]:
        for block in [
            "accuracy-80",
            "accuracy-90",
            "accuracy-95",
            "sparse",
            "heterogeneous",
            "imbalanced",
        ]:
            reference = "accuracy-70" if block.startswith("accuracy-") else "accuracy-80"
            for metric in METRICS:
                a = vals("conformal-score", "crossed", reference, case, metric)
                z = vals("conformal-score", "crossed", block, case, metric)
                effects.append(
                    dict(
                        factor=block,
                        case=case,
                        reference=reference,
                        alpha=MAIN_ALPHA,
                        metric=metric,
                        **paired_interval(z - a),
                    )
                )
    for block in dict.fromkeys(r["block"] for r in fourth):
        for score in SCORES:
            for method in ["classwise", "clustered"]:
                for metric in METRICS:
                    a = vals("conformal-score", "crossed", block, f"standard-{score}", metric)
                    z = vals("conformal-score", "crossed", block, f"{method}-{score}", metric)
                    effects.append(
                        dict(
                            factor=block,
                            case=f"{method}-{score}",
                            reference=f"standard-{score}",
                            alpha=MAIN_ALPHA,
                            metric=metric,
                            **paired_interval(z - a),
                        )
                    )
    write_csv(output / "paired_interventions.csv", effects)
    low = mean("conformal-score", "crossed", "accuracy-70", "standard-ip", "mean_joint_set_size")
    at80 = mean("conformal-score", "crossed", "accuracy-80", "standard-ip", "mean_joint_set_size")
    high = mean("conformal-score", "crossed", "accuracy-95", "standard-ip", "mean_joint_set_size")
    base_sizes = [
        mean("conformal-score", "crossed", "accuracy-70", f"standard-{s}", "mean_joint_set_size")
        for s in SCORES
    ]
    better_sizes = [
        mean("conformal-score", "crossed", "accuracy-95", f"standard-{s}", "mean_joint_set_size")
        for s in SCORES
    ]
    claims = [
        f"Improving the generator from 70% to 95% expected joint accuracy reduces "
        f"standard/IP mean set size at the 95% target from {low:.2f} to {high:.2f} "
        f"({100 * (1 - high / low):.1f}%). Across scores, standard-CP sizes range "
        f"{min(base_sizes):.2f}–{max(base_sizes):.2f} at 70% and "
        f"{min(better_sizes):.2f}–{max(better_sizes):.2f} at 95%. "
        "This supports investing in model quality in this controlled regime.",
        "It does not establish that score choice has little importance. The score study "
        "compares efficiency, correct singletons, coverage, and class undercoverage separately. "
        "A score can improve one objective while worsening another; use the complete "
        "contrasts rather than choosing a favorable metric.",
    ]
    margin_size = mean(
        "conformal-score", "crossed", "accuracy-80", "standard-margin", "mean_joint_set_size"
    )
    margin_single = mean(
        "conformal-score", "crossed", "accuracy-80", "standard-margin", "correct_singleton_rate"
    )
    empty = mean("conformal-score", "crossed", "accuracy-95", "standard-ip", "empty_set_rate")
    claims += [
        f"At 80% accuracy, standard/margin reduces mean size by "
        f"{100 * (1 - margin_size / at80):.1f}% relative to IP and returns correct singletons on "
        f"{100 * margin_single:.1f}% of examples. "
        "Compare these effects against the declared practical bounds and other metrics.",
        f"At 95% accuracy, standard/IP has {100 * empty:.1f}% empty sets. "
        "Set composition separates correct single-label outputs from multiple candidates, "
        "wrong single-label outputs and empty predictions.",
    ]
    std_gap = mean(
        "conformal-score",
        "crossed",
        "heterogeneous",
        "standard-ip",
        "joint_classwise_undercoverage_gap",
    )
    cls_gap = mean(
        "conformal-score",
        "crossed",
        "heterogeneous",
        "classwise-ip",
        "joint_classwise_undercoverage_gap",
    )
    std_size = mean(
        "conformal-score", "crossed", "heterogeneous", "standard-ip", "mean_joint_set_size"
    )
    cls_size = mean(
        "conformal-score", "crossed", "heterogeneous", "classwise-ip", "mean_joint_set_size"
    )
    claims.append(
        f"With heterogeneous classes, classwise/IP reduces macro class undercoverage "
        f"from {100 * std_gap:.2f} to {100 * cls_gap:.2f} pp relative to standard/IP, while "
        f"increasing mean size from {std_size:.2f} to {cls_size:.2f}. With only 100 "
        "calibration examples, all three classwise scores return all 132 candidates "
        "on every example. Better class protection has a calibration-support cost."
    )
    for score in SCORES:
        b = "class-differences"
        x = mean("label-balance", score, b, "power-2p0-forward", "mean_joint_set_size")
        y = mean("label-balance", score, b, "power-2p0-reverse", "mean_joint_set_size")
        claims.append(
            f"Balance interaction ({score.upper()}): reversing the severe prior "
            f"with fixed class-specific score laws changes mean set size "
            f"{x:.2f} → {y:.2f}. Label balance can therefore have a large effect "
            "when it changes the mixture of easy and hard classes."
        )
    for score in SCORES:
        a = vals("calibration-size", score, "budget", "n-100", "mean_joint_set_size")
        z = vals("calibration-size", score, "budget", "n-12000", "mean_joint_set_size")
        claims.append(
            f"Calibration size ({score.upper()}): set-size seed SD is "
            f"{a.std(ddof=1):.2f} with 100 examples and "
            f"{z.std(ddof=1):.2f} with 12,000. More calibration data changes "
            "threshold stability; it does not improve the underlying predictions."
        )
    # Effect sizes for original sweeps: all levels retained, no post-hoc pair selection.
    sweep_rows = []
    for group in groups:
        for score in SCORES:
            blocks = list(dict.fromkeys(r["block"] for r in combined if r["study_group"] == group))
            for b in blocks:
                cases = list(
                    dict.fromkeys(
                        r["case"] for r in combined if r["study_group"] == group and r["block"] == b
                    )
                )
                for metric in METRICS:
                    values = [mean(group, score, b, c, metric) for c in cases]
                    sweep_rows.append(
                        dict(
                            study_group=group,
                            score=score,
                            block=b,
                            metric=metric,
                            minimum=min(values),
                            maximum=max(values),
                            sweep_range=max(values) - min(values),
                        )
                    )
    write_csv(output / "sweep_ranges.csv", sweep_rows)
    claims += [
        "The loss study changes probabilities while holding every point prediction fixed. "
        "It shows why model quality includes the distribution of true-label probabilities "
        "and class-specific behavior, beyond top-1 accuracy or a single aggregate NLL.",
        "Method choice changes the coverage target: marginal for standard, class-conditional "
        "for classwise, cluster-conditional for clustered. Sparse calibration can make "
        "classwise thresholds infinite and prediction sets very large. Methods are not "
        "interchangeable guarantees.",
    ]
    design = [
        f"Ten linked reports contain {len(combined):,} population evaluations: the three "
        "original studies repeated with IP, margin and PIP, plus the fourth study of "
        "all nine method/score pairs in seven contexts. Five seeds [42–46], "
        "30,000 observations/seed, 132 joint labels, five nominal coverages "
        "(75, 80, 85, 90, 95%). The primary target is 95%. "
        "Additional balanced-prior audits are recorded in each balance report.",
        "The original three study families use standard CP; the fourth crosses methods "
        "and scores. It includes 70/80/90/95% accuracy, sparse calibration, heterogeneous "
        "classes and severe imbalance. It does not cross every original case with "
        "every method. Effects are paired within seed; uncertainty bands show seed ranges.",
        "Read mean size together with actual coverage, correct singletons, class "
        "undercoverage, and covered information. Under imbalance, the original balance "
        "reports include a fixed balanced test audit to keep per-class support comparable.",
        "Score definitions and tie handling follow the fourth report. PIP reference: "
        + PIP_SOURCE
        + ". All scores operate on the full joint product probabilities.",
    ]
    interpretation = [
        "Suggested paper claim: Better predictive distributions can yield much more "
        "useful conformal sets; conformal score and calibration method select different "
        "efficiency, informativeness, and class-coverage tradeoffs. Label balance and "
        "calibration support remain important when they interact with class difficulty "
        "or conditional coverage requirements.",
        "The stronger claim “significant improvement requires improving the model” is "
        "not established. Existing balance interventions can be large, and this work "
        "does not prove an impossibility result for alternative scores or methods.",
        "The 95% accuracy endpoint equals the primary coverage target. Below this boundary, "
        "calibration must recover some point-prediction mistakes to reach the target. "
        "Behavior near the boundary is sensitive to finite calibration samples. "
        "Other saved coverage targets should be shown in a paper sensitivity analysis.",
        "These are synthetic interventions with five seeds, not trained models or "
        "real-data validation. Student-t intervals across five paired seeds are "
        "exploratory, unadjusted for multiplicity, and depend on distribution assumptions. "
        "Absence of statistical significance is not evidence of equivalence. "
        "The score report evaluates declared practical bounds rather than assuming small effects.",
        "A publication needs real-model checkpoints, held-out data, more independent "
        "replications, and application-specific utility/equivalence margins. "
        "Factor sweep ranges depend on chosen intervention levels and are not universal "
        "variance contributions or a fair ranking of all possible improvements.",
    ]

    def original_controls_plot():
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
        for i, score in enumerate(SCORES):
            for block, linestyle in [("homogeneous", "--"), ("class-differences", "-")]:
                cases = [
                    "uniform",
                    "power-0p5-forward",
                    "power-0p5-reverse",
                    "power-1p0-forward",
                    "power-1p0-reverse",
                    "power-2p0-forward",
                    "power-2p0-reverse",
                ]
                x = range(len(cases))
                y = [mean("label-balance", score, block, c, "mean_joint_set_size") for c in cases]
                axes[0, 0].plot(
                    x, y, marker="o", color=f"C{i}", linestyle=linestyle, label=f"{score}: {block}"
                )
                y = [
                    100
                    * mean(
                        "label-balance", score, block, c, "audit_joint_classwise_undercoverage_gap"
                    )
                    for c in cases
                ]
                axes[0, 1].plot(x, y, marker="o", color=f"C{i}", linestyle=linestyle)
            cases = ["n-100", "n-500", "n-2000", "n-6000", "n-12000"]
            for ax, use_sd in [(axes[1, 0], False), (axes[1, 1], True)]:
                values = [
                    vals("calibration-size", score, "budget", c, "mean_joint_set_size")
                    for c in cases
                ]
                y = [v.std(ddof=1) if use_sd else v.mean() for v in values]
                ax.plot([100, 500, 2000, 6000, 12000], y, "o-", color=f"C{i}", label=score)
                ax.set_xscale("log")
                ax.set_xlabel("Calibration examples (log scale)")
        labels = ["Uniform", "Mild F", "Mild R", "Moderate F", "Moderate R", "Severe F", "Severe R"]
        for ax in axes[0]:
            ax.set_xticks(range(7), labels, rotation=35, ha="right")
        axes[0, 0].set_ylabel("Mean joint set size")
        axes[0, 0].legend(fontsize=7)
        axes[0, 1].set_ylabel("Balanced-audit macro undercoverage (pp)")
        axes[1, 0].set_ylabel("Mean joint set size")
        axes[1, 1].set_ylabel("Across-seed set-size SD")
        axes[1, 0].legend()
        for ax in axes.flat:
            ax.grid(alpha=0.3)
        fig.suptitle("Balance and calibration controls repeated with three scores · 95% target")
        return fig

    def loss_plot():
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
        for ax, block in zip(
            axes, ["confidence", "true-label-tail", "localized-loss"], strict=True
        ):
            cases = list(
                dict.fromkeys(
                    r["case"]
                    for r in combined
                    if r["study_group"] == "prediction-loss" and r["block"] == block
                )
            )
            for score in SCORES:
                x = [mean("prediction-loss", score, block, c, "joint_nll") for c in cases]
                y = [mean("prediction-loss", score, block, c, "mean_joint_set_size") for c in cases]
                ax.plot(x, y, "o-", label=score)
            ax.set(
                title=block, xlabel="Joint NLL (natural-log units)", ylabel="Mean joint set size"
            )
            ax.grid(alpha=0.3)
        axes[0].legend()
        fig.suptitle(
            "Same point predictions and accuracy; different probability quality · 95% target"
        )
        return fig

    def target_plot():
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
        for ax, method in zip(axes, METHODS, strict=True):
            for i, accuracy in enumerate(ACCURACIES):
                for j, score in enumerate(SCORES):
                    alphas = [0.25, 0.2, 0.15, 0.1, 0.05]
                    sizes = [
                        vals(
                            "conformal-score",
                            "crossed",
                            f"accuracy-{accuracy}",
                            f"{method}-{score}",
                            "mean_joint_set_size",
                            a,
                        ).mean()
                        for a in alphas
                    ]
                    ax.plot(
                        [75, 80, 85, 90, 95],
                        sizes,
                        color=f"C{i}",
                        linestyle=["-", "--", ":"][j],
                        label=f"{accuracy}% / {score}",
                    )
            ax.set(title=method, xlabel="Nominal coverage (%)", ylabel="Mean joint set size")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=6, ncol=2)
        fig.suptitle("Sensitivity to coverage target across all model qualities and scores")
        return fig

    plots = [
        (
            "model_quality",
            "All nine method/score pairs. Model accuracy is the only generator "
            "setting changed between these four contexts. Shading is the observed seed range.",
            lambda: quality_plot(fourth),
        ),
        (
            "balance_and_budget",
            "F/R reverse the same prior concentration. Solid lines fix "
            "different class-score laws; dashed lines use a homogeneous law. The balanced audit "
            "keeps test examples fixed within each block. Budget curves use identical predictions "
            "and nested calibration prefixes. SD across five seeds is descriptive.",
            original_controls_plot,
        ),
        (
            "probability_quality",
            "Each panel fixes labels and argmax predictions exactly. "
            "All three scores use the same probabilities at a given case/seed. Lower NLL alone "
            "need not identify a unique set size or class-coverage pattern.",
            loss_plot,
        ),
        (
            "coverage_targets",
            "All five configured coverage targets are shown to expose "
            "transitions near model accuracy. Lines are seed means.",
            target_plot,
        ),
        (
            "method_score_tradeoffs",
            "Correct singleton rates at the primary 95% target. "
            "Consult the score report for the matching actual coverage and class undercoverage "
            "matrices, along with complete tables.",
            lambda: score_heatmap(
                fourth,
                "correct_singleton_rate",
                100,
                "Correct single-label predictions (% of examples)",
            ),
        ),
    ]
    plots.append(
        (
            "class_undercoverage",
            "Macro undercoverage over observed classes; zero can also mean conservative "
            "full sets. Interpret with actual coverage and set size. Classwise methods "
            "protect heterogeneous classes at an efficiency cost; sparse classwise sets "
            "cover every candidate.",
            lambda: score_heatmap(
                fourth,
                "joint_classwise_undercoverage_gap",
                100,
                "Average per-class coverage shortfall (pp)",
            ),
        )
    )
    plots.append(
        (
            "set_composition",
            "The green share is the correct singleton rate. Zero green can coexist with "
            "95% coverage when most predictions contain multiple candidates. Every bar sums "
            "to 100% of examples; rates are averaged over seeds.",
            lambda: set_composition_plot(fourth),
        )
    )
    provenance = [
        "Reproduce everything: bash experiments/run-paper-studies.sh. "
        "Rebuild this synthesis only: python -m src paper-report. "
        "all_evaluations.csv retains every primary population metric at all targets; "
        "paired_interventions.csv records paired-seed model, method and context "
        "contrasts. sweep_ranges.csv retains all original factor sweep ranges. "
        "sources.csv pins report paths and input hashes. Original run configs and "
        "metrics are hash-verified before synthesis. Each report has its own study.json "
        "for exact replay without simulations."
    ]
    render(
        output,
        "What determines useful multi-output conformal predictions?",
        [
            ("Main conclusions", claims),
            ("Experimental design", design),
            ("How to read the metrics", METRIC_EXPLANATIONS),
            ("Paper framing and limits", interpretation),
            ("Reproducibility", provenance),
        ],
        plots,
    )
    # Add navigable report links to the standalone HTML without making the PDF depend on them.
    path = output / "report.html"
    links = "".join(
        f'<li><a href="../{Path(s["report"]).name}/report.html">'
        f"{s['study_group']} / {s['score']}</a></li>"
        for s in sources
    )
    path.write_text(
        path.read_text().replace(
            "</main>", "<section><h2>Experiment reports</h2><ul>" + links + "</ul></section></main>"
        )
    )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "sources": sources,
                "primary_alpha": MAIN_ALPHA,
                "report_source_sha256": digest(__file__),
                "all_evaluations_sha256": digest(output / "all_evaluations.csv"),
                "n_figures": len(plots),
                "n_evaluations": len(combined),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Paper synthesis: {output / 'report.html'}", flush=True)
    return output
