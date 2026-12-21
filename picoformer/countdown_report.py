"""Rescore the four Countdown runs, then build the defense figure and linked answer book."""

import csv
import json
import re
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from picoformer.countdown import evaluate_expression, prompt
from picoformer.countdown_evaluate import example_indices
from picoformer.countdown_grpo import prediction, rescore

ROOT = Path("outputs/countdown")
SIZES = ("0.8B", "2B", "4B", "9B")
COLORS = ("#00549f", "#e37800", "#008877", "#68478d")


def load(path):
    return json.loads(path.read_text())


def read_run(size, test):
    directory = ROOT / size
    report = load(directory / "report.json")
    if report["steps"] != 256 or rescore(directory)["test"] != report["test"]:
        raise ValueError(f"{size} incomplete run or inconsistent test results")
    if load(directory / "problems.json")["test"] != test:
        raise ValueError(f"{size} different test set")
    device = report["devices"][0] if "devices" in report else report
    steps = (64, 128, 192)
    files = {0: "before.jsonl", **{s: f"test-{s}.jsonl" for s in steps}, 256: "after.jsonl"}
    records = []
    for step, filename in files.items():
        rows = [json.loads(line) for line in (directory / filename).read_text().splitlines()]
        answers = []
        for problem, row in zip(test, [r for r in rows if r["split"] == "test"], strict=True):
            if any(row[key] != value for key, value in problem.items()):
                raise ValueError(f"{size} step {step} mismatched test question")
            answers.append(prediction(problem, row["answer"]))
        solved = sum(a["solved"] for a in answers)
        records.append(dict(size=size, step=step, solved=solved, total=len(test), percent=100*solved/len(test),
                            gpu=device["gpu"], peak_reserved_gib=device["peak_reserved_gib"],
                            mean_seconds_per_step=report["training_seconds"]/report["steps"]))
    return records, answers


def read_examples(size, test, answers):
    directory = ROOT / size
    examples = []
    for i, reply in zip(example_indices(test), load(directory / "thinking-sampled.json"), strict=True):
        if i != reply["index"] or any(reply[k] != v for k, v in test[i].items()):
            raise ValueError(f"{size} thinking question mismatch")
        if reply["raw"] != reply["trace"] + "</think>" + reply["answer"]:
            raise ValueError(f"{size} incomplete trace or answer")
        examples.append((answers[i], reply))
    return examples


def plot(records):
    fig = plt.figure(figsize=(12, 6.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.2, 1))
    accuracy = fig.add_subplot(grid[:, 0])
    memory = fig.add_subplot(grid[0, 1])
    speed = fig.add_subplot(grid[1, 1], sharex=memory)
    for size, data, color, marker in zip(SIZES, records, COLORS, "osD^", strict=True):
        accuracy.plot([r["step"] for r in data], [r["percent"] for r in data],
                      color=color, marker=marker, label=size, lw=2.2, ms=7, mec="white", mew=.8)
        final = data[-1]["percent"]
        accuracy.annotate(f"{final:.1f}%", (256, final), xytext=(6, 0), textcoords="offset points",
                          va="center", color=color, weight="bold")
    accuracy.set_title("Countdown test accuracy", loc="left")
    accuracy.set_ylabel("Questions answered correctly")
    accuracy.set_xlabel("Optimizer step")
    accuracy.set_xticks([0, 64, 128, 192, 256])
    accuracy.set_xlim(-10, 290)
    accuracy.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    accuracy.set_ylim(-1, max(r["percent"] for data in records for r in data)*1.24)
    accuracy.legend(frameon=False, ncol=2, loc="upper left")
    memory.set_title("Peak GPU memory reserved (GiB)", loc="left")
    speed.set_title("Mean training time per optimizer step (s)", loc="left")
    x = [float(s[:-1]) for s in SIZES]
    speed.set_xticks(x, SIZES)
    speed.set_xlabel("Number of parameters")
    for ax, key in ((memory, "peak_reserved_gib"), (speed, "mean_seconds_per_step")):
        values = [data[0][key] for data in records]
        ax.plot(x, values, color="#51606b", lw=2)
        ax.scatter(x, values, c=COLORS, s=72, edgecolors="white", zorder=3)
        for pos, value in zip(x, values):
            ax.annotate(f"{value:.2f}", (pos, value), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=11)
        ax.set_ylim(0, max(values)*1.25)
        ax.margins(x=.08)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for ax in (accuracy, memory, speed):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dce4e8", lw=.65)
        ax.set_axisbelow(True)
    fig.suptitle("Qwen3.5 Instruct  ·  GRPO through step 256", ha="left", x=.01, weight="bold")
    fig.supxlabel("512 held-out puzzles  ·  One greedy answer each, thinking off  ·  Markers show measured checkpoints\n"
                  "0.8B–4B on RTX 4070 (BF16 LoRA)  ·  9B on RTX 5060 Ti (NF4 QLoRA)  ·  32 completions per step",
                  fontsize=10, color="#51606b")
    fig.savefig(ROOT / "accuracy-and-resources.pdf")
    plt.close(fig)


def outcome(row):
    if not row.get("finished", True):
        return r"\textcolor{bad}{Truncated}"
    try:
        value = evaluate_expression(row["answer"], row["numbers"])
    except (ValueError, ZeroDivisionError):
        return r"\textcolor{bad}{Invalid expression}"
    if value == row["target"]:
        return rf"\textcolor{{good}}{{Correct ({value})}}"
    return rf"\textcolor{{bad}}{{Gives {value}}}"


PREAMBLE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=19mm,top=22mm,bottom=22mm,headheight=15pt]{geometry}
\usepackage{fontspec,xcolor,fancyhdr,fvextra,booktabs,tabularx}
\usepackage[hidelinks,bookmarksopen=false,pdftitle={Countdown | Qwen3.5 after GRPO}]{hyperref}
\setmainfont{Lato}
\setmonofont{DejaVu Sans Mono}[Scale=0.89]
\definecolor{blue}{HTML}{00549F}
\definecolor{ink}{HTML}{1E3245}
\definecolor{muted}{HTML}{51606B}
\definecolor{good}{HTML}{007264}
\definecolor{bad}{HTML}{9C4512}
\setlength{\parindent}{0pt}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\color{blue}\bfseries QWEN3.5\quad / \quad COUNTDOWN}
\fancyhead[R]{\small\color{muted}\nouppercase{\leftmark}}
\fancyfoot[L]{\small\color{blue}\hyperlink{index}{Return to results}}
\fancyfoot[R]{\small\color{muted}\thepage}
\newcommand{\heading}[1]{\par\bigskip{\large\bfseries\color{blue}#1}\par\smallskip}
\newcommand{\reply}[1]{\VerbatimInput[fontsize=\small,breaklines=true,breakanywhere=true,breaksymbolleft={},breaksymbolright={},formatcom=\color{ink}]{#1}}
\begin{document}\color{ink}
\pdfbookmark[0]{Test results}{results}
\hypertarget{index}{}\markboth{GRPO / STEP 256}{}
{\fontsize{26}{32}\selectfont\bfseries Countdown after reinforcement learning}\par
\medskip
Four Qwen3.5 instruct models trained with GRPO on the same 2,048 puzzles. Each update
used four attempts on each of eight puzzles. Only the LoRA adapters were trained.
The 9B model used 4-bit NF4 weights and the others used BF16.\par
\heading{How many test puzzles did each model solve?}
Each model had one greedy attempt per puzzle with thinking off and a 48-token limit.
A correct expression uses each number exactly once and reaches the target exactly.
The 512 test puzzles include 256 of each size. Five-number puzzles are excluded.\par
\medskip
\renewcommand{\arraystretch}{1.2}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule Model & Before GRPO & Step 256 & Correct at step 256 & Change \\
\midrule
"""


def comparison_pages(test, indices, examples):
    """Keep short expressions side by side, linking long replies to verbatim text."""
    for start, label in ((0, "Three"), (5, "Four")):
        yield rf"""
\clearpage\pdfbookmark[0]{{{label} numbers}}{{compare{start}}}
\markboth{{ANSWER COMPARISON}}{{}}
{{\LARGE\bfseries {label} numbers}}\par\smallskip
Select a model to read its full response. Only the direct answer counts toward test accuracy.
\renewcommand{{\arraystretch}}{{1.07}}
"""
        for j in range(start, start + 5):
            problem = test[indices[j]]
            numbers = ", ".join(map(str, problem["numbers"]))
            yield rf"""
\heading{{{j+1:02}\quad Make {problem['target']} using {numbers}}}
{{\small\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}p{{12mm}}p{{43mm}}p{{26mm}}p{{43mm}}p{{26mm}}@{{}}}}
Model & Direct answer & Result & With thinking & Result \\
\midrule"""
            for m, (size, replies) in enumerate(zip(SIZES, examples)):
                tag = f"q{j+1}m{m}"
                cells = [rf"\hyperlink{{{tag}}}{{\textcolor{{blue}}{{\bfseries {size}}}}}"]
                for row in replies[j]:
                    answer = row["answer"].strip()
                    if re.fullmatch(r"[0-9 +*/()-]{1,20}", answer):
                        cells.append(rf"\texttt{{{answer}}}")
                    else:
                        cells.append(rf"\hyperlink{{{tag}}}{{\textcolor{{blue}}{{See full reply}}}}")
                    result = outcome(row).replace("Invalid expression", "Invalid")
                    if row.get("forced_close"):
                        result += r"\newline{\scriptsize\color{bad}Thinking limit}"
                    cells.append(result)
                yield " & ".join(cells) + r" \\"
            yield r"\end{tabular*}}"


def write_book(folder, test, records, examples):
    parts = [PREAMBLE]
    for size, data in zip(SIZES, records):
        first, last = data[0]["percent"], data[-1]["percent"]
        parts.append(rf"{size} & {first:.1f}\% & {last:.1f}\% & {data[-1]['solved']} / 512 & {last-first:+.1f} pp \\")
    parts.append(r"""
\bottomrule\end{tabular*}
\heading{Ten questions from the test set}
Select a result to open the two answers and the thinking trace for that model.
The cells show the scored test answers. The same five puzzles per size were drawn
for every model using seed 2026.\par\medskip
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rlrrrrr@{}}
\toprule No. & Numbers & Target & 0.8B & 2B & 4B & 9B \\
\midrule""")
    indices = example_indices(test)
    for q, i in enumerate(indices, 1):
        p = test[i]
        cells = [f"{q:02}", ", ".join(map(str, p["numbers"])), str(p["target"])]
        for m, replies in enumerate(examples):
            direct = replies[q-1][0]
            status = "Correct" if direct["solved"] else "Wrong" if direct["valid"] else "Invalid"
            color = "good" if direct["solved"] else "bad"
            cells.append(rf"\hyperlink{{q{q}m{m}}}{{\textcolor{{{color}}}{{{status}}}}}")
        parts.append(" & ".join(cells) + r" \\")
    parts.append(r"""
\bottomrule\end{tabular*}
\heading{Reading the traces}
Each entry pairs the original test answer with a separate response to the same
prompt with thinking enabled (seed 2026, temperature 0.6, top-p 0.95, top-k 20).
The trace is the text Qwen emitted inside its thinking block. This second answer
does not affect the score. Thinking limit means the decoder closed the block at
4,096 thinking tokens and let the model continue generating an answer. Truncated
means the reply hit the overall generation limit before emitting an end token.
Mistakes and repetitions are retained.\par
\medskip
{\small\color{muted}pp = percentage points. Wrong means the expression has a different value.
Invalid means it violates the expression or number rules.}\par\medskip
\textcolor{blue}{\hyperlink{compare0.0}{Compare three-number answers}\quad
\hyperlink{compare5.0}{Compare four-number answers}}
""")
    parts.extend(comparison_pages(test, indices, examples))
    for q, i in enumerate(indices, 1):
        problem = test[i]
        for m, (size, replies) in enumerate(zip(SIZES, examples)):
            direct, thinking = replies[q-1]
            tag = f"q{q}m{m}"
            for field, value in (("direct", direct["answer"]), ("final", thinking["answer"]),
                                 ("trace", thinking["trace"])):
                (folder / f"{tag}-{field}.txt").write_text(value.strip() or "[No text generated]")
            parts.append(r"\clearpage")
            if m == 0:
                parts.append(rf"\pdfbookmark[0]{{Question {q} / Target {problem['target']}}}{{q{q}}}")
            parts.append(rf"""
\hypertarget{{{tag}}}{{}}\pdfbookmark[1]{{Qwen3.5-{size}}}{{b{tag}}}
\markboth{{Question {q:02} / Qwen3.5-{size} / Target {problem['target']}}}{{}}
\definecolor{{model}}{{HTML}}{{{COLORS[m][1:]}}}
{{\LARGE\bfseries Question {q:02}\hfill\color{{model}}Qwen3.5-{size}}}\par\medskip
{prompt(problem)}\par
\heading{{Scored test answer\hfill {outcome(direct)}}}
\reply{{{tag}-direct.txt}}
\heading{{Answer with thinking enabled\hfill {outcome(thinking)}}}
""")
            if thinking["forced_close"]:
                parts.append(r"{\small\color{bad}Thinking limit reached. The decoder closed the thinking block and let the model continue.}\par")
            if not thinking["finished"]:
                parts.append(r"{\small\color{bad}The reply reached the generation limit.}\par")
            parts.append(rf"""
\reply{{{tag}-final.txt}}
\heading{{Thinking trace\hfill {thinking['trace_tokens']:,} tokens}}
\reply{{{tag}-trace.txt}}
""")
    parts.append(r"\end{document}")
    (folder / "answers.tex").write_text("\n".join(parts))
    for _ in range(2):
        result = subprocess.run(["xelatex", "-no-shell-escape", "-interaction=nonstopmode",
                                 "-halt-on-error", "answers.tex"], cwd=folder, stdout=subprocess.PIPE)
        if result.returncode:
            raise RuntimeError(result.stdout.decode(errors="replace")[-2000:])
    for line in (folder / "answers.log").read_text().splitlines():
        if "Overfull" in line or "Missing character" in line:
            print(line)
    (ROOT / "countdown-answers.pdf").write_bytes((folder / "answers.pdf").read_bytes())


def main():
    test = load(ROOT / "0.8B/problems.json")["test"]
    records, answers = zip(*(read_run(size, test) for size in SIZES))
    with (ROOT / "accuracy.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0][0].keys())
        writer.writeheader()
        for data in records:
            writer.writerows(data)
    plot(records)
    examples = [read_examples(size, test, rows) for size, rows in zip(SIZES, answers)]
    with tempfile.TemporaryDirectory() as work:
        write_book(Path(work), test, records, examples)


if __name__ == "__main__":
    main()
