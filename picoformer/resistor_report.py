"""Rescore paired no-tool predictions and generate a validation report."""
import argparse
import json
from statistics import mean

from picoformer.resistor_pipeline import OUT, REVISION, records, validation
from picoformer.resistors import prediction


def rescore(name):
    rows, _ = validation()
    results = []
    for case, saved in zip(rows, records(name), strict=True):
        if any(saved[key] != value for key, value in case.items()):
            raise ValueError(f"{name} problem mismatch")
        result = prediction(case, saved["answer"])
        if any(result[key] != saved[key] for key in ("exact", "valid", "optimal")):
            raise ValueError(f"{name} rescoring mismatch")
        results.append(dict(result, trace_tokens=saved["trace_tokens"], forced_close=saved["forced_close"]))
    return results


def summarize(rows):
    def metrics(subset):
        return dict(n=len(subset), optimal=sum(r["optimal"] for r in subset),
                    exact=sum(r["exact"] for r in subset), valid=sum(r["valid"] for r in subset),
                    forced_close=sum(r["forced_close"] for r in subset),
                    mean_thinking=mean(r["trace_tokens"] for r in subset))
    groups = {"All": metrics(rows)}
    for topology in ("series", "parallel", "mixed"):
        group = [r for r in rows if r["topology"] == topology]
        groups[topology] = metrics(group)
        for n in range(2, 5):
            part = [r for r in group if r["minimum"] == n]
            if part:
                groups[f"{topology}-{n}"] = metrics(part)
    for n in range(2, 5):
        groups[str(n)] = metrics([r for r in rows if r["minimum"] == n])
    return groups


def pct(m):
    return 100 * m["optimal"] / m["n"]


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    names = ["zero", args.direct, args.thinking, args.rl]
    titles = ["Zero-shot", "SFT direct", "SFT thinking", "RL thinking"]
    data = [rescore(name) for name in names]
    stats = [summarize(rows) for rows in data]
    (OUT / "comparison.json").write_text(json.dumps(dict(zip(names, stats)), indent=2))
    ink, gray, teal, pale = "#142943", "#475e72", "#006e68", "#e7f5f1"
    def page(number, heading):
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        def text(x, y, value, size=10, color=ink, bold=False, align="left"):
            ax.text(x, 1-y, value, fontsize=size, color=color, ha=align, va="center",
                    weight="bold" if bold else "regular", linespacing=1.5)
        def band(y, height, color):
            ax.add_patch(Rectangle((.07, 1-y-height), .86, height, color=color, lw=0))
        text(.07, .047, "PICOFORMER    /    RESISTOR SELECTION", 9, teal, True)
        text(.93, .047, "QWEN3.5–4B     •     NO TOOLS", 9, gray, True, "right")
        text(.07, .098, heading, 21, ink, True)
        band(.943, .001, "#bacbd3")
        text(.07, .965, "VALIDATION     /     320 HELD-OUT VALUE SETS", 8, gray)
        text(.93, .965, f"{number}   /   2", 8, gray, align="right")
        return fig, text, band

    def table(text, band, y, headers, rows, dy=.038):
        xs = [.085, .435, .588, .752, .915]
        for j, row in enumerate([headers] + rows):
            line = y + dy*j
            highlight = row[0].startswith("Mixed")
            band(line-dy*.48, dy*.96, ink if not j else pale if highlight else
                 "#f2f5f8" if j % 2 else "white")
            for i, val in enumerate(row):
                text(xs[i], line, val, 9.4, "white" if not j else teal if highlight else ink,
                     not j or highlight, "right" if i else "left")

    with PdfPages(OUT / "resistor-validation.pdf", metadata={"Title": "Resistor selection with Qwen3.5-4B"}) as pdf:
        fig, text, band = page(1, "Exact, minimum-size networks")
        mixed = stats[-1]["mixed"]
        met = all(pct(stats[-1][f"mixed-{n}"]) > 90 for n in (3, 4))
        text(.07, .155, f'RL solved {mixed["optimal"]} of 128 mixed networks ({pct(mixed):.1f}%).', 15, teal, True)
        text(.07, .19, f'The >90% goal at both sizes was {"met" if met else "missed"}. It requires at least 58 correct out of 64 at each size.', 10)
        text(.07, .245, "Accuracy by topology and minimum resistor count", 13, bold=True)
        def cell(m):
            return f'{m["optimal"]}/{m["n"]}   {pct(m):.1f}%'
        matrix = []
        for n in range(2, 5):
            for t in ("series", "parallel", "mixed"):
                key = f"{t}-{n}"
                matrix.append([f"{t.title()}   /   {n}"] + [cell(s[key]) if key in s else "N/A" for s in stats])
        table(text, band, .285, ["Network"] + titles, matrix)
        text(.07, .668, "Two resistors allow only one connection. Mixed networks require both operations.", 9.5, gray)
        text(.07, .715, "Pooled accuracy", 13, bold=True)
        table(text, band, .753, ["Cases"] + titles, [[key.title()] + [cell(s[key]) for s in stats]
                                                     for key in ("series", "parallel", "mixed", "All")], .034)
        text(.07, .918, "One greedy attempt per case. Invalid outputs and longer exact networks count as misses.", 9.5, gray)
        pdf.savefig(fig)
        plt.close(fig)

        fig, text, band = page(2, "What changed after training")
        gains = sum(b["optimal"] and not a["optimal"] for a, b in zip(data[2], data[3]) if a["topology"] == "mixed")
        losses = sum(a["optimal"] and not b["optimal"] for a, b in zip(data[2], data[3]) if a["topology"] == "mixed")
        text(.07, .155, f"On mixed cases, RL gained {gains} solutions and lost {losses} versus SFT with thinking.", 11, teal, True)
        text(.07, .208, "Accuracy by minimum size, across topologies", 13, bold=True)
        table(text, band, .25, ["Resistors"] + titles, [[n] + [cell(s[n]) for s in stats] for n in ("2", "3", "4")])
        text(.07, .418, "Output checks and reasoning budget", 13, bold=True)
        table(text, band, .46, ["All 320 cases"] + titles, [[title] + [f'{s["All"][key]:.0f}' for s in stats]
              for key, title in [("valid", "Valid expressions"), ("exact", "Exact, any size"),
                                  ("mean_thinking", "Mean thinking tokens"), ("forced_close", "Reached 512 tokens")]], .034)
        text(.07, .64, "Protocol", 13, bold=True)
        lines = [
            "Each problem gives three reusable values and a target in ohms. Fractions also have a decimal",
            "approximation. Enumeration certifies the minimum size. A case is mixed only if no pure",
            "network at that size can match the target. Rational equality accepts alternative solutions.",
            "The 96 original size 2–4 cases were extended to fixed quotas. Training excludes every",
            "validation triple. Individual values and targets can recur. These are validation scores.",
            f"Supervised training used rank-32 LoRA for {args.sft_steps:,} updates, with loss only on the solution",
            "and its end token. GRPO continued this adapter with four samples per prompt. The reward",
            "favored exact minimal solutions, then exact answers, with partial credit for near misses.",
            "Zero-shot, SFT thinking and RL use the Qwen thinking template with a 512-token cap.",
            "Direct SFT skips thinking. No stage calls tools or retries an answer during validation.",
            f"RL checkpoint   {args.checkpoint}      •      Base revision   {REVISION[:12]}      •      Seed   2026",
        ]
        for i, line in enumerate(lines):
            text(.07, .68 + i*.023, line, 9.5, gray if i < 10 else teal, i == 10)
        pdf.savefig(fig)
        plt.close(fig)
    for title, s in zip(titles, stats):
        print(title, {k: cell(s[k]) for k in ("All", "mixed", "mixed-3", "mixed-4")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", default="direct")
    parser.add_argument("--thinking", default="thinking")
    parser.add_argument("--rl", default="after")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sft-steps", type=int, default=2750)
    report(parser.parse_args())
