#!/usr/bin/env python3
"""
Redraw the figures in version 3 of the drug-excipient preprint.

Preprint: doi.org/10.26434/chemrxiv.15002117

    python examples/preprint/figures.py OUT_DIR

Writes fig1.png to fig6.png into OUT_DIR and prints the numbers behind Figures 3
to 6. Needs matplotlib as well as the rdkit and bench extras. Figure 5 needs the
shampoo dataset described in src/openmix/benchmarks/shampoo.py.

Figures 1 and 2 are diagrams. The only numbers in them are the counts of
patterns, excipient classes and rules, which are read from the package.

Figure 4 colours each rule by the published support read for version 3. That
reading is the author's and is written out in SUPPORT below; it is not computed.
The status belongs to the rule. It does not say that a prediction is right.

Figure 6 is the output of the discourse engine for one tablet formulation,
printed here and drawn as text.
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from openmix import Formula  # noqa: E402
from openmix.discourse import evaluate_discourse  # noqa: E402
from openmix.knowledge.loader import load_knowledge  # noqa: E402

from reproduce import (  # noqa: E402
    EXCIPIENT_CLASSES,
    PAPER_RULES,
    Z_BINS,
    charge_ratio_counts,
    detected_groups,
    predict,
)

HERE = Path(__file__).resolve().parent

TEXT, TEXT_2, GRID, EDGE = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#a6a6a6"
TINT_BLUE, TINT_GREY = "#eaf2fd", "#f4f4f4"

GROUP_LABEL = {
    "primary_amine": "Primary amine",
    "aromatic_amine": "Aromatic amine",
    "secondary_amine": "Secondary amine",
    "ester": "Ester",
    "carbamate": "Carbamate",
    "thiol": "Thiol",
    "phenol": "Phenol",
    "catechol": "Catechol",
    "carboxylic_acid": "Carboxylic acid",
    "aldehyde": "Aldehyde",
    "sulfonamide": "Sulfonamide",
    "michael_acceptor": "Michael acceptor",
    "epoxide": "Epoxide",
}

RULE_LABEL = {
    "primary_amine": "Maillard reaction, primary amine",
    "aromatic_amine": "Maillard reaction, aromatic amine",
    "secondary_amine": "Maillard reaction, secondary amine",
    "ester": "Ester hydrolysis",
    "carbamate": "Carbamate hydrolysis",
    "sulfonamide": "Sulfonamide hydrolysis",
    "thiol": "Thiol oxidation",
    "phenol": "Phenol oxidation",
    "catechol": "Metal chelation",
    "michael_acceptor": "Michael addition",
    "epoxide": "Epoxide ring opening",
}

# The published support read for each rule in version 3 of the preprint.
STATUS = [
    ("pair", "A study reports the predicted product for one predicted pair", BLUE),
    ("class", "The source covers the excipient class only", AQUA),
    ("none", "No source matched to the rule", GREY),
    ("against", "Published evidence against the rule", ORANGE),
]
SUPPORT = {
    "primary_amine": "pair",
    "aromatic_amine": "pair",
    "secondary_amine": "pair",
    "phenol": "class",
    "thiol": "class",
    "ester": "none",
    "carbamate": "none",
    "catechol": "none",
    "michael_acceptor": "none",
    "epoxide": "none",
    "sulfonamide": "against",
}

TABLET = [
    ("Amlodipine", 2.5),
    ("Lactose", 60.0),
    ("Microcrystalline Cellulose", 30.0),
    ("Povidone", 5.0),
    ("Magnesium Stearate", 1.0),
    ("Water", 1.5),
]


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.edgecolor": EDGE,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT,
    })


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"wrote {name}")


def canvas(width: float, height: float, x_max: float, y_max: float):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body="", fill="white", edge=EDGE, lw=1.0, note=""):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9",
        facecolor=fill, edgecolor=edge, linewidth=lw,
    ))
    body_lines = body.count("\n") + 1 if body else 0
    block = 2.6 + (0.9 + 2.45 * body_lines if body else 0)
    floor = y + (3.6 if note else 0)
    top = floor + (y + h - floor) / 2 + block / 2
    ax.text(x + w / 2, top - 1.3, title, ha="center", va="center", fontsize=9.5, fontweight="bold")
    if body:
        ax.text(x + w / 2, top - 3.5, body, ha="center", va="top", fontsize=8, linespacing=1.25)
    if note:
        ax.text(x + w / 2, y + 2.1, note, ha="center", va="center", fontsize=8, color=TEXT_2)


def arrow(ax, start, end) -> None:
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=9, linewidth=1.0, color=TEXT_2,
        shrinkA=0, shrinkB=0,
    ))


def figure_1(out: Path) -> None:
    """The prediction pipeline."""
    patterns = len(detected_groups_all())
    rules = sum(len(v) for v in PAPER_RULES.values())
    fig, ax = canvas(7.2, 2.7, 147, 46)
    rows = [
        (31, "Drug", "SMILES string", "SMARTS matching", f"{patterns} patterns (RDKit)",
         "Detected groups", "amine, ester, phenol, ..."),
        (16, "Excipients", "in the formulation", "Class lookup", f"{len(EXCIPIENT_CLASSES)} reactive classes",
         "Classes present", "reducing sugar, peroxide,\nalkaline, metal"),
    ]
    for y, a, a2, b, b2, c, c2 in rows:
        box(ax, 1, y, 20, 12, a, a2, fill=TINT_BLUE)
        box(ax, 26, y, 28, 12, b, b2, fill=TINT_GREY)
        box(ax, 59, y, 29, 12, c, c2)
        arrow(ax, (21, y + 6), (26, y + 6))
        arrow(ax, (54, y + 6), (59, y + 6))
    box(ax, 94, 19, 23, 23, "Rule matching", f"{rules} rules: a group\nand a class give\na mechanism", fill=TINT_GREY)
    arrow(ax, (88, 39), (94, 35))
    arrow(ax, (88, 22), (94, 26))
    box(ax, 122, 19, 24, 23, "Prediction", "the pair, a named\nmechanism and a\nconfidence value", lw=1.6, edge=TEXT)
    arrow(ax, (117, 30.5), (122, 30.5))
    ax.text(
        1, 6.5,
        "Example: memantine has a primary amine and lactose monohydrate is a reducing sugar,\n"
        "so the rule for that pair predicts a Maillard reaction (confidence value 0.90).",
        ha="left", va="center", fontsize=8.5, color=TEXT_2, style="italic", linespacing=1.3,
    )
    save(fig, out, "fig1.png")


def figure_2(out: Path) -> None:
    """The discourse engine."""
    curated = len(load_knowledge().interaction_rules)
    fig, ax = canvas(7.2, 4.1, 143, 77)
    perspectives = [
        ("Physics", "molecular properties from\nSMILES (RDKit) and\nfunctional-group risks", "computational"),
        ("Chemistry", f"{curated} curated\ninteraction rules", "rule-based"),
        ("Data", "findings from earlier\nexperiment runs", "empirical proxy"),
        ("Process", "protocol checks: thermal\nlimits, phase assignment", "rule-based"),
    ]
    for i, (name, body, level) in enumerate(perspectives):
        x = 1 + i * 35.5
        box(ax, x, 53, 33.5, 22, name, body, fill=TINT_BLUE, note=f"evidence: {level}")
        arrow(ax, (x + 16.75, 53), (x + 16.75, 47))
    box(ax, 1, 39, 140, 8, "Claims are grouped by subject; positions and evidence levels are compared", fill=TINT_GREY)
    outcomes = [
        ("Agreement", "claims point the same way,\nor only one perspective\nhas a claim"),
        ("Correction", "opposed claims, 2 or more\nlevels apart: the stronger\none overrides"),
        ("True disagreement", "opposed claims, fewer than\n2 levels apart: both are\nreported"),
        ("Knowledge gap", "no claim, or every\nclaim is unknown"),
    ]
    for i, (name, body) in enumerate(outcomes):
        x = 1 + i * 35.5
        arrow(ax, (x + 16.75, 39), (x + 16.75, 33))
        box(ax, x, 14, 33.5, 19, name, body)
    ax.text(1, 7.5, "Evidence hierarchy, strongest first", fontsize=9, fontweight="bold", ha="left", va="center")
    ax.text(
        1, 3,
        "6 empirical, direct     5 empirical, proxy     4 computational     3 rule-based     2 heuristic     1 LLM reasoning",
        fontsize=8.5, ha="left", va="center",
    )
    save(fig, out, "fig2.png")


def detected_groups_all() -> list[str]:
    """Every pattern name, in the package's order."""
    from openmix.molecular import detect_functional_groups

    return list(detect_functional_groups("C"))


def figure_3(out: Path, drugs: list[dict]) -> None:
    """Functional groups detected in the study drugs."""
    counts = Counter(g for d in drugs for g in detected_groups(d["smiles"]))
    with_group = sum(1 for d in drugs if detected_groups(d["smiles"]))
    absent = [g for g in detected_groups_all() if counts[g] == 0]
    used = {g for g in PAPER_RULES}
    order = sorted(counts, key=lambda g: (-counts[g], GROUP_LABEL[g]))
    print(f"\nFigure 3: {len(drugs)} drugs, {with_group} with a detected group")
    for g in order:
        print(f"  {GROUP_LABEL[g]}: {counts[g]}" + ("" if g in used else " (no rule uses it)"))
    print("  not detected: " + ", ".join(GROUP_LABEL[g].lower() for g in absent))

    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    fig.subplots_adjust(left=0.215, right=0.97, top=0.97, bottom=0.21)
    ys = range(len(order))[::-1]
    for y, g in zip(ys, order):
        ax.barh(y, counts[g], height=0.62, color=BLUE if g in used else GREY, zorder=2)
        label = str(counts[g]) + ("" if g in used else "   no rule uses it")
        ax.text(counts[g] + 0.2, y, label, va="center", ha="left", fontsize=9, color=TEXT if g in used else TEXT_2)
    ax.set_yticks(list(ys), [GROUP_LABEL[g] for g in order])
    ax.set_xlim(0, max(counts.values()) + 5.5)
    ax.set_xlabel(f"Drugs with the group, of the {len(drugs)} studied")
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.text(
        0.215, 0.035,
        "Not detected in any drug: " + ", ".join(GROUP_LABEL[g].lower() for g in absent) + ".",
        fontsize=8.5, color=TEXT_2, ha="left",
    )
    save(fig, out, "fig3.png")


def figure_4(out: Path, predictions: list[dict]) -> None:
    """Predictions by rule, coloured by the published support read for the rule."""
    counts = Counter(p["functional_group"] for p in predictions)
    print(f"\nFigure 4: {sum(counts.values())} predictions")
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    fig.subplots_adjust(left=0.36, right=0.97, top=0.985, bottom=0.115)
    y = 0.0
    ticks, names = [], []
    for key, text, colour in STATUS:
        rules = sorted((g for g in counts if SUPPORT[g] == key), key=lambda g: -counts[g])
        total = sum(counts[g] for g in rules)
        print(f"  {text}: {total} predictions")
        across = ax.get_yaxis_transform()
        ax.plot(-0.565, y, "s", ms=6.5, color=colour, clip_on=False, zorder=3, transform=across)
        ax.text(
            -0.54, y, f"{text} ({total} predictions)", va="center", ha="left", fontsize=9,
            fontweight="bold", clip_on=False, transform=across,
        )
        y -= 1.0
        for g in rules:
            print(f"    {RULE_LABEL[g]}: {counts[g]}")
            ax.barh(y, counts[g], height=0.62, color=colour, zorder=2)
            ax.text(counts[g] + 0.3, y, str(counts[g]), va="center", ha="left", fontsize=9)
            ticks.append(y)
            names.append(RULE_LABEL[g])
            y -= 1.0
        y -= 0.45
    ax.set_yticks(ticks, names)
    ax.set_ylim(y + 0.9, 0.7)
    ax.set_xlim(0, max(counts.values()) + 2.5)
    ax.set_xlabel(f"Predictions, of {sum(counts.values())}")
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    save(fig, out, "fig4.png")


def figure_5(out: Path) -> None:
    """Stability by charge ratio: every formulation, then one cationic polymer alone."""
    overall, by_cationics = charge_ratio_counts()
    alone = by_cationics["Polyquaternium-6"]
    panels = [
        (f"All {sum(n for _, n in overall.values())} formulations", overall),
        (f"Only cationic ingredient is polyquaternium-6 ({sum(n for _, n in alone.values())})", alone),
    ]
    short = ["No anionic\nsurfactant", "Z below 0.5", "Z from\n0.5 to 2.0", "Z above 2.0"]
    print("\nFigure 5")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.17, wspace=0.09)
    for ax, (title, bins) in zip(axes, panels):
        print(f"  {title}")
        ax.set_title(title, fontsize=9.5, loc="left", pad=8)
        for x, name in enumerate(Z_BINS):
            stable, total = bins.get(name, (0, 0))
            if not total:
                ax.text(x, 2, "none", ha="center", va="bottom", fontsize=8.5, color=TEXT_2)
                print(f"    {name}: none")
                continue
            rate = 100 * stable / total
            print(f"    {name}: {stable} of {total}, {rate:.1f}%")
            ax.bar(x, rate, width=0.6, color=BLUE, zorder=2)
            ax.text(x, rate + 5.6, f"{rate:.1f}%", ha="center", va="bottom", fontsize=9.5)
            ax.text(x, rate + 1.2, f"{stable} of {total}", ha="center", va="bottom", fontsize=8.5, color=TEXT_2)
        ax.set_xticks(range(len(Z_BINS)), short, fontsize=8.5, color=TEXT)
        ax.set_ylim(0, 58)
        ax.set_xlim(-0.55, len(Z_BINS) - 0.45)
        ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Stable formulations (%)")
    save(fig, out, "fig5.png")


def figure_6(out: Path) -> None:
    """The discourse output for an amlodipine tablet, drawn as text."""
    formula = Formula(name="Amlodipine 5 mg tablet", ingredients=TABLET, category="pharma")
    discourse = evaluate_discourse(formula)
    text = str(discourse)
    print("\nFigure 6: discourse output")
    print(text)
    lines = []
    for raw in text.splitlines():
        if set(raw.strip()) <= {"="}:
            continue
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        whole = re.sub(r"\(evidence: [^)]*\)", lambda m: m.group(0).replace(" ", "\u00a0"), raw.strip())
        wrapped = textwrap.wrap(whole, width=104 - indent, subsequent_indent="    ")
        if lines and raw.strip().endswith(("):", "gaps")):
            lines.append("")
        lines.extend(" " * indent + part.replace("\u00a0", " ") for part in wrapped)
    while lines and not lines[0].strip():
        lines.pop(0)
    size, pitch = 6.6, 0.127
    height = pitch * len(lines) + 0.3
    fig = plt.figure(figsize=(7.2, height))
    fig.patches.append(FancyBboxPatch(
        (0.004, 0.006), 0.992, 0.988, boxstyle="round,pad=0,rounding_size=0.008",
        transform=fig.transFigure, facecolor="#f7f7f7", edgecolor="#d0d0d0", linewidth=0.8,
    ))
    for i, line in enumerate(lines):
        heading = line.strip().endswith("):") or line.strip().startswith(("MULTI-PERSPECTIVE", "Summary"))
        fig.text(
            0.012, 1 - (0.15 + pitch * (i + 0.5)) / height, line,
            family=["Consolas", "DejaVu Sans Mono"], fontsize=size, va="center", ha="left",
            fontweight="bold" if heading else "normal",
        )
    save(fig, out, "fig6.png")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    style()
    drugs = json.loads((HERE / "drugs.json").read_text(encoding="utf-8"))["study_drugs"]
    figure_1(out)
    figure_2(out)
    figure_3(out, drugs)
    figure_4(out, predict(drugs))
    figure_5(out)
    figure_6(out)


if __name__ == "__main__":
    main()
