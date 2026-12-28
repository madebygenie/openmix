#!/usr/bin/env python3
"""
Draw the figures of the audit of the public DE-INTERACT data.

    python examples/preprint/figures_audit.py DE_INTERACT.txt LABELS.txt HANG.txt OUT_DIR

The three text files are the saved output of the audit scripts in this directory:

    python examples/preprint/audit_de_interact.py DEL.csv --models > DE_INTERACT.txt
    python examples/preprint/label_sources.py DEL.csv > LABELS.txt
    python examples/preprint/audit_hang_2024.py dataset.csv DEL.csv --models > HANG.txt

Every number drawn is read from those files and printed again here; none is
typed into this script. A line the script expects and does not find stops it.
Writes audit-fig1.png to audit-fig6.png into OUT_DIR. Figure 1 is a diagram of
the design and holds no data. Needs matplotlib.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

TEXT, TEXT_2, GRID, EDGE = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#a6a6a6"
TINT_BLUE, TINT_GREY = "#eaf2fd", "#f4f4f4"

HOLD_OUTS = [("rows", "Pairs held out at random"), ("drugs", "Drugs held out"), ("excipients", "Excipients held out")]
# label, colour, the hold-out under which the predictor can only answer with the base rate
PREDICTORS = [
    ("Drug's ID\n(lookup table)", BLUE, "drugs"),
    ("Excipient's ID\n(lookup table)", BLUE, "excipients"),
    ("Drug's fingerprint\n(forest)", ORANGE, None),
    ("Excipient's fingerprint\n(forest)", ORANGE, None),
    ("Both fingerprints\n(forest)", AQUA, None),
]
MEAN_SD = r"(\d\.\d{3}) \+/- (\d\.\d{3})"


def find(pattern: str, text: str) -> re.Match:
    match = re.search(pattern, text)
    if match is None:
        raise SystemExit(f"expected line not found: {pattern}")
    return match


def read_de_interact(text: str) -> dict:
    """Sections 1, 2, 3, 6 and 8 of audit_de_interact.py --models, first file."""
    block = next((b for b in text.split("=" * 20) if "DEL.csv" in b and "8. Random forest" in b), None)
    if block is None:
        raise SystemExit("no output for DEL.csv with --models in the first file")
    out: dict = {"copies": {}, "leak": {}, "auroc": {}}
    for label in ("incompatible", "compatible"):
        m = find(rf"\n  {label}\s+(\d+) pairs in \d+ rows; copies per pair -> pairs: ([^\n]+)", block)
        counts = {int(k): int(v) for k, v in re.findall(r"(\d+)x: (\d+)", m.group(2))}
        if sum(counts.values()) != int(m.group(1)):
            raise SystemExit(f"copies of {label} pairs do not add up")
        out["copies"][label] = counts
    for name in ("validation", "test"):
        m = find(rf"{name}: rows whose identical pair[^\n]+\n\s+incompatible rows (\d+)/(\d+) [^;]+; compatible rows (\d+)/(\d+)", block)
        out["leak"][name] = {"incompatible": (int(m.group(1)), int(m.group(2))), "compatible": (int(m.group(3)), int(m.group(4)))}
    m = find(r"excipient IDs: (\d+); never incompatible (\d+) [^;]+; only incompatible (\d+) [^;]+; mixed (\d+)", block)
    out["excipients"] = {"total": int(m.group(1)), "never": int(m.group(2)), "always": int(m.group(3)), "both": int(m.group(4))}
    m = find(r"every pair is incompatible: (\d+); drugs with both labels: (\d+); [^:]+: (\d+)/(\d+)", block)
    always, both, one_label, total = (int(g) for g in m.groups())
    out["drugs"] = {"total": total, "never": one_label - always, "always": always, "both": both}
    keys = {"drug ID": 0, "excipient ID": 1, "drug's only": 2, "excipient's only": 3, "both fingerprints": 4}
    for line in block.splitlines():
        m = re.match(rf"\s+distinct pairs\s+(excipient ID|drug ID)\s+(rows|drugs|excipients)\s+{MEAN_SD}\s+{MEAN_SD}", line)
        if m:
            out["auroc"][(keys[m.group(1)], m.group(2))] = (float(m.group(5)), float(m.group(6)))
        m = re.match(rf"\s+distinct pairs\s+(rows|drugs|excipients)\s+(both fingerprints|drug's only|excipient's only)\s+{MEAN_SD}\s+{MEAN_SD}", line)
        if m:
            out["auroc"][(keys[m.group(2)], m.group(1))] = (float(m.group(5)), float(m.group(6)))
    if len(out["auroc"]) != 15:
        raise SystemExit(f"expected 15 AUROC values for DEL.csv, found {len(out['auroc'])}")
    return out


def read_labels(text: str) -> dict:
    """Sections 1, 3 and 4 of label_sources.py."""
    out: dict = {"partners": {}}
    for key, name in (("never", "never incompatible"), ("always", "always incompatible"), ("both", "both labels")):
        m = find(rf"{name}\s+drugs\s+(\d+)\s+excipients per drug: median (\d+), quartiles (\d+) to (\d+)", text)
        out["partners"][key] = tuple(int(g) for g in m.groups())
    strict = text[text.index("3. STRICT"):text.index("4. LENIENT")]
    lenient = text[text.index("4. LENIENT"):]
    for tag, part in (("strict", strict), ("lenient", lenient)):
        m = find(r"PRIMARY: [^:]+: (\d+)/(\d+) \(", part)
        out[f"pass_{tag}"] = (int(m.group(1)), int(m.group(2)))
    for label in ("compatible", "incompatible"):
        m = find(rf"\n\s+{label} pairs of drugs with a label: (\d+); excipient on a label of the same drug (\d+) \(([\d.]+)%\); "
                 r"on the labels of another drug, on average ([\d.]+)%", strict)
        out[label] = {"pairs": int(m.group(1)), "own_n": int(m.group(2)), "own": float(m.group(3)), "other": float(m.group(4))}
    return out


def read_hang(text: str) -> dict:
    """Section 5 of audit_hang_2024.py --models."""
    names = ["drug's ID (lookup table)", "excipient's ID (lookup table)", "drug's fingerprint (forest)",
             "excipient's fingerprint (forest)", "both fingerprints (forest)"]
    auroc = {}
    for row, name in enumerate(names):
        m = find(rf"\n\s+{re.escape(name)}\s+{MEAN_SD}\s+{MEAN_SD}\s+{MEAN_SD}", text)
        for col, (held, _) in enumerate(HOLD_OUTS):
            auroc[(row, held)] = (float(m.group(1 + 2 * col)), float(m.group(2 + 2 * col)))
    return {"auroc": auroc, "pairs": int(find(r"AUROC on the (\d+) distinct pairs", text).group(1))}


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


def bare(ax, grid: str = "y") -> None:
    getattr(ax, f"{grid}axis").grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left" if grid == "y" else "bottom"):
        ax.spines[side].set_visible(False)


def box(ax, x, y, w, h, title, body="", fill="white", edge=EDGE, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", facecolor=fill, edgecolor=edge, linewidth=lw))
    lines = body.count("\n") + 1 if body else 0
    top = y + h / 2 + (2.6 + (0.9 + 2.45 * lines if body else 0)) / 2
    ax.text(x + w / 2, top - 1.3, title, ha="center", va="center", fontsize=9.5, fontweight="bold")
    if body:
        ax.text(x + w / 2, top - 3.5, body, ha="center", va="top", fontsize=8, linespacing=1.25)


def arrow(ax, start, end) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, linewidth=1.0, color=TEXT_2, shrinkA=0, shrinkB=0))


def figure_1(out: Path) -> None:
    """The design: one row per pair, five predictors, three ways of holding pairs out."""
    fig, ax = plt.subplots(figsize=(7.2, 3.55))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0, 147)
    ax.set_ylim(0, 61)
    ax.axis("off")
    for x, w, head in ((1, 30, "The data"), (39, 48, "Five predictors"), (96, 50, "Three ways of holding pairs out")):
        ax.text(x + w / 2, 58, head, ha="center", va="center", fontsize=9.5, color=TEXT_2)
    box(ax, 1, 11, 30, 43, "One row per pair", "the drug's ID,\nthe excipient's ID,\nthe fingerprint of each,\nand a label: compatible\nor incompatible", fill=TINT_BLUE)
    predictors = [
        ("Lookup table, one ID", "no structure: the share of that ID's\ntraining pairs labelled incompatible\n(drug's ID, or excipient's ID)"),
        ("Forest, one molecule", "the fingerprint of the drug alone,\nor of the excipient alone"),
        ("Forest, both molecules", "both fingerprints, the input\nthe published models read"),
    ]
    held = [
        ("Pairs at random", "the drug and the excipient of a test\npair both appear in the training pairs"),
        ("Drugs held out", "no pair of a test drug\nis in the training pairs"),
        ("Excipients held out", "no pair of a test excipient\nis in the training pairs"),
    ]
    for i, ((name, body), (name_2, body_2)) in enumerate(zip(predictors, held)):
        y = 41 - 15 * i
        box(ax, 39, y, 48, 13, name, body, fill=TINT_GREY if i < 2 else "white", lw=1.0 if i < 2 else 1.6, edge=EDGE if i < 2 else TEXT)
        box(ax, 96, y, 50, 13, name_2, body_2)
    arrow(ax, (31, 32.5), (39, 32.5))
    arrow(ax, (87, 32.5), (96, 32.5))
    ax.text(
        1, 4.2,
        "Reading: a model has shown that it uses the pair only where, on drugs or excipients it has not seen,\n"
        "it beats every predictor that was given one ID or one molecule.",
        ha="left", va="center", fontsize=8.5, color=TEXT_2, style="italic", linespacing=1.3,
    )
    save(fig, out, "audit-fig1.png")


def figure_2(out: Path, de: dict) -> None:
    """Copies of a pair, and held-out rows whose pair is also among the training rows."""
    print("\nFigure 2")
    colours = {"compatible": BLUE, "incompatible": ORANGE}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), sharey=True, gridspec_kw={"width_ratios": [1, 1.55]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.2, wspace=0.08)

    def bar(ax, x, part, whole, colour):
        share = 100 * part / whole
        ax.bar(x, share, width=0.62, color=colour, zorder=2)
        ax.text(x, share + 8.2, f"{share:.1f}%", ha="center", va="bottom", fontsize=9.5)
        ax.text(x, share + 1.6, f"{part:,} of {whole:,}", ha="center", va="bottom", fontsize=8.5, color=TEXT_2)
        return share

    axes[0].set_title("Pairs entered on more than one row", fontsize=9.5, loc="left", pad=8)
    for x, label in enumerate(("compatible", "incompatible")):
        counts = de["copies"][label]
        repeated = sum(n for copies, n in counts.items() if copies > 1)
        share = bar(axes[0], x, repeated, sum(counts.values()), colours[label])
        print(f"  {label} pairs on more than one row: {repeated} of {sum(counts.values())}, {share:.1f}%; copies -> pairs {counts}")
    axes[0].set_xticks([0, 1], ["Compatible\npairs", "Incompatible\npairs"], fontsize=8.5, color=TEXT)
    axes[0].set_xlim(-0.6, 1.6)
    axes[0].set_ylabel("Share (%)")

    axes[1].set_title("Held-out rows whose pair is also in the training rows", fontsize=9.5, loc="left", pad=8)
    for group, name in enumerate(("validation", "test")):
        for k, label in enumerate(("compatible", "incompatible")):
            part, whole = de["leak"][name][label]
            share = bar(axes[1], group * 2.4 + k * 0.78, part, whole, colours[label])
            print(f"  {name} set, {label} rows with their pair in training: {part} of {whole}, {share:.1f}%")
    axes[1].set_xticks([0.39, 2.79], ["Validation set", "Test set"], fontsize=8.5, color=TEXT)
    axes[1].set_xlim(-0.6, 3.8)
    for ax in axes:
        ax.set_ylim(0, 122)
        ax.set_yticks([0, 25, 50, 75, 100])
        bare(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[k]) for k in ("compatible", "incompatible")]
    fig.legend(handles, ["Compatible", "Incompatible"], loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01), handlelength=1.2)
    save(fig, out, "audit-fig2.png")


def figure_3(out: Path, de: dict, labels: dict) -> None:
    """How the labels are spread over drugs and excipients, and how many excipients a drug is paired with."""
    print("\nFigure 3")
    groups = [("never", "Never incompatible", BLUE), ("always", "Always incompatible", ORANGE), ("both", "Both labels", GREY)]
    for key, (n, *_rest) in labels["partners"].items():
        if n != de["drugs"][key]:
            raise SystemExit(f"the two outputs disagree on the number of drugs that are {key} incompatible")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.45, 1]})
    fig.subplots_adjust(left=0.125, right=0.975, top=0.87, bottom=0.3, wspace=0.62)

    ax = axes[0]
    ax.set_title("Labels carried by each drug and each excipient ID", fontsize=9.5, loc="left", pad=8)
    for y, (name, counts) in enumerate((("Excipient IDs", de["excipients"]), ("Drugs", de["drugs"]))):
        left = 0.0
        for key, label, colour in groups:
            share = 100 * counts[key] / counts["total"]
            ax.barh(y, share, left=left, height=0.5, color=colour, edgecolor="white", linewidth=1.5, zorder=2)
            ax.text(left + share / 2, y + 0.33, f"{counts[key]}", ha="center", va="bottom", fontsize=9)
            print(f"  {name}: {label.lower()} {counts[key]} of {counts['total']}, {share:.1f}%")
            left += share
    ax.set_yticks([0, 1], [f"Excipient IDs\n({de['excipients']['total']})", f"Drugs\n({de['drugs']['total']})"], fontsize=9)
    ax.set_ylim(-0.5, 1.75)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of drugs, or of excipient IDs (%)", fontsize=9)
    bare(ax, "x")

    ax = axes[1]
    ax.set_title("Excipients paired with each drug", fontsize=9.5, loc="left", pad=8)
    for y, (key, label, colour) in zip((2, 1, 0), groups):
        n, median, low, high = labels["partners"][key]
        ax.plot([low, high], [y, y], color=colour, lw=2.0, solid_capstyle="round", zorder=2)
        ax.plot(median, y, "o", ms=8, mfc=colour, mec="white", mew=1.5, zorder=3)
        ax.text(high + 0.7, y, f"median {median}", va="center", ha="left", fontsize=9)
        print(f"  {label.lower()} ({n} drugs): median {median} excipients, quartiles {low} to {high}")
    ax.set_yticks([2, 1, 0], [f"{label}\n({labels['partners'][key][0]} drugs)" for key, label, _ in groups], fontsize=8.5)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlim(0, 16)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_xlabel("Excipients per drug", fontsize=9)
    bare(ax, "x")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for _, _, colour in groups]
    fig.legend(handles, [label for _, label, _ in groups], loc="lower left", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.115, -0.01), handlelength=1.2)
    save(fig, out, "audit-fig3.png")


def auroc_figure(out: Path, name: str, auroc: dict, title: str) -> None:
    """AUROC of five predictors under three ways of holding pairs out."""
    print(f"\n{title}")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.35), sharey=True)
    fig.subplots_adjust(left=0.225, right=0.985, top=0.9, bottom=0.26, wspace=0.12)
    ys = list(range(len(PREDICTORS)))[::-1]
    for ax, (held, heading) in zip(axes, HOLD_OUTS):
        ax.set_title(heading, fontsize=10, loc="left", pad=6)
        for x in (0.6, 0.7, 0.8, 0.9, 1.0):
            ax.axvline(x, color=GRID, lw=0.8, zorder=0)
        ax.axvline(0.5, color=TEXT_2, lw=1.2, dashes=(4, 3), zorder=1)
        for row, (y, (label, colour, blind)) in enumerate(zip(ys, PREDICTORS)):
            mean, sd = auroc[(row, held)]
            flat = label.replace("\n", " ")
            if blind == held:
                ax.plot(0.5, y, "o", ms=6.5, mfc="white", mec=TEXT_2, mew=1.2, zorder=3)
                ax.text(0.53, y, "knows nothing", va="center", ha="left", color=TEXT_2, fontsize=9)
                print(f"  {heading}: {flat} {mean:.3f}, its ID is held out")
                continue
            ax.plot([mean - sd, mean + sd], [y, y], color=colour, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(mean, y, "o", ms=7.5, mfc=colour, mec="white", mew=1.4, zorder=3)
            if row == len(PREDICTORS) - 1:
                ax.text(mean, y - 0.36, f"{mean:.3f}", va="top", ha="center", fontsize=9)
            print(f"  {heading}: {flat} {mean:.3f} +/- {sd:.3f}")
        ax.set_xlim(0.36, 1.02)
        ax.set_ylim(-0.75, len(PREDICTORS) - 0.45)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
        ax.tick_params(axis="both", length=0)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("AUROC", color=TEXT_2, fontsize=9.5)
    axes[0].set_yticks(ys, [p[0] for p in PREDICTORS])
    axes[0].text(0.485, -0.62, "chance", ha="right", va="center", color=TEXT_2, fontsize=9)
    legend = [(BLUE, "Lookup table (one ID, no structure)"), (ORANGE, "Forest, one molecule"), (AQUA, "Forest, both molecules")]
    handles = [plt.Line2D([], [], marker="o", ms=7, mfc=c, mec="white", color=c, lw=1.6, label=text) for c, text in legend]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.01), handlelength=2.0, columnspacing=1.6)
    save(fig, out, name)


def figure_5(out: Path, labels: dict) -> None:
    """The match against FDA labels: pairs found on a label, and the test fixed in advance."""
    print("\nFigure 5")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.25, wspace=0.08)
    ax = axes[0]
    ax.set_title("Pairs whose excipient is found on an FDA label", fontsize=9.5, loc="left", pad=8)
    for group, label in enumerate(("compatible", "incompatible")):
        row = labels[label]
        for k, (value, colour) in enumerate(((row["own"], BLUE), (row["other"], GREY))):
            x = group * 2.4 + k * 0.78
            ax.bar(x, value, width=0.62, color=colour, zorder=2)
            ax.text(x, value + 1.2, f"{value:.1f}%", ha="center", va="bottom", fontsize=9.5)
        print(f"  {label} pairs ({row['pairs']}): on a label of the same drug {row['own']:.1f}% ({row['own_n']}), on another drug's labels {row['other']:.1f}%")
    ax.set_xticks([0.39, 2.79], [f"Compatible pairs\n({labels['compatible']['pairs']:,})", f"Incompatible pairs\n({labels['incompatible']['pairs']:,})"], fontsize=8.5, color=TEXT)
    ax.set_xlim(-0.6, 3.8)
    ax.set_ylabel("Share (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GREY)]
    ax.legend(handles, ["On a label of the same drug", "On the labels of another drug, average"], loc="upper right", frameon=False, fontsize=8.5, handlelength=1.2, borderaxespad=0.1)

    ax = axes[1]
    ax.set_title("Drugs that pass the test fixed in advance", fontsize=9.5, loc="left", pad=8)
    for x, (tag, name) in enumerate((("strict", "PubChem\nnames only"), ("lenient", "Four polymers\nalso by name"))):
        passed, tested = labels[f"pass_{tag}"]
        share = 100 * passed / tested
        ax.bar(x, share, width=0.62, color=BLUE, zorder=2)
        ax.text(x, share + 4.6, f"{share:.1f}%", ha="center", va="bottom", fontsize=9.5)
        ax.text(x, share + 0.9, f"{passed} of {tested}", ha="center", va="bottom", fontsize=8.5, color=TEXT_2)
        print(f"  drugs that pass, {name.replace(chr(10), ' ')}: {passed} of {tested}, {share:.1f}%")
    for level, text in ((50, "the rule:\nmore than half"), (5, "about 5%\nif unrelated")):
        ax.axhline(level, color=TEXT_2, lw=1.1, dashes=(4, 3), zorder=3)
        ax.text(2.62, level + 1.0, text, ha="right", va="bottom", fontsize=8.5, color=TEXT_2, linespacing=1.15)
    ax.set_xticks([0, 1], ["PubChem\nnames only", "Four polymers\nalso by name"], fontsize=8.5, color=TEXT)
    ax.set_xlim(-0.6, 2.7)
    for ax in axes:
        ax.set_ylim(0, 64)
        bare(ax)
    save(fig, out, "audit-fig5.png")


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    de, labels, hang = (Path(p).read_text(encoding="utf-8") for p in sys.argv[1:4])
    out = Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    de, labels, hang = read_de_interact(de), read_labels(labels), read_hang(hang)
    style()
    figure_1(out)
    figure_2(out, de)
    figure_3(out, de, labels)
    auroc_figure(out, "audit-fig4.png", de["auroc"], "Figure 4: AUROC on the distinct pairs of the first DE-INTERACT file")
    figure_5(out, labels)
    auroc_figure(out, "audit-fig6.png", hang["auroc"], f"Figure 6: AUROC on the {hang['pairs']} pairs of Hang et al.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
