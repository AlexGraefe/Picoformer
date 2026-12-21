"""Refresh a PDF atomically while the resistor adapters train and evaluate."""
import argparse
import time
from datetime import datetime
from statistics import mean
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from picoformer.resistor_student import BASE, REFERENCE, EPOCHS, RUN, collect, read

PDF = RUN / "resistor-sft.pdf"
INK, MUTED, LINE, PAPER = "#122e42", "#4e6679", "#dce6eb", "#f0f5f8"
TEAL, BLUE, ORANGE = "#00796C", "#285BA0", "#b64c25"
plt.rcParams.update({"font.family": "Lato", "text.color": INK, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": LINE, "xtick.color": MUTED, "ytick.color": MUTED})


def page(title, subtitle, number):
    fig = plt.figure(figsize=(8.5, 11))
    label(fig, .07, .947, "PICOFORMER     /     RESISTOR SYNTHESIS                                     4,096 THINKING TOKENS    •    NO TOOLS", 9, TEAL, True)
    label(fig, .07, .9, title, 23, INK, True)
    label(fig, .07, .863, subtitle, 11, MUTED)
    now = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%d %b %Y   %H:%M:%S %Z")
    label(fig, .07, .04, "Qwen3.5-4B     /     Qwen3.6-27B                           Updated " + now, 9, MUTED)
    label(fig, .93, .04, f"{number}   /   4", 9, MUTED, True, "right")
    return fig


def label(fig, x, y, text, size=10, color=INK, bold=False, align="left"):
    fig.text(x, y, text, fontsize=size, color=color, weight="bold" if bold else "normal",
             ha=align, va="center", linespacing=1.5)


def table(fig, y, headers, rows, dy=.031, first=.22, size=10):
    xs = [.08] + [.07 + first + (.86-first)*(j+.5)/(len(headers)-1) for j in range(len(headers)-1)]
    for i, row in enumerate([headers, *rows]):
        height = y - dy*i
        if i % 2 == 0:
            fig.add_artist(Rectangle((.07, height-dy*.48), .86, dy*.96, transform=fig.transFigure,
                                     color=INK if not i else PAPER, ec="none"))
        for j, value in enumerate(row):
            label(fig, xs[j], height, str(value), size, "white" if not i else INK,
                  not i or not j, "center" if j else "left")


def axes(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.tick_params(length=0, labelsize=9, pad=5)
    ax.grid(axis="y", color=LINE, linewidth=.7)
    ax.set_axisbelow(True)
    return ax


def accuracy(rows, field="optimal"):
    return mean(r[field] for r in rows)


def count(rows, field="optimal"):
    return sum(r[field] for r in rows)


def weighted(rows, key):
    return sum(r["n"]*r[key] for r in rows)/sum(r["n"] for r in rows)


def curves(pdf, hist, n, scores, pending):
    x = []
    total = 0
    for row in hist:
        total += row["n"]
        x.append(total / n)
    fig = page("Resistor distillation with SFT",
               f"{n} verified teacher responses   /   {total:,} of {n*EPOCHS:,} examples processed   /   {len(hist)} optimizer steps", 1)
    label(fig, .07, .812, "Training loss by epoch", 15, INK, True)
    label(fig, .93, .812, "Negative log likelihood in nats per token", 10, MUTED, False, "right")
    for pos, k, title, c in [(.615,"trace","Thinking",BLUE),(.389,"answer","Final answer",TEAL)]:
        ax = axes(fig, [.13, pos, .78, .151])
        vals = [r[k] for r in hist]
        rolling = [weighted(hist[max(i-4,0):i+1], k) for i in range(len(hist))]
        ax.plot(x, vals, color=c, alpha=.25, lw=1.2, marker=".", ms=3)
        ax.plot(x, rolling, color=c, lw=2.1, marker="." if len(hist)<5 else None)
        ax.set_xlim(0, EPOCHS)
        ax.set_xticks(range(EPOCHS+1))
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left", fontsize=11, color=c, weight="bold")
        if vals:
            ax.set_title(f"Latest moving mean    {rolling[-1]:.4f}", loc="right", fontsize=10, color=c)
    label(fig,.07,.337,"Faint lines show optimizer steps. Bold lines average the last five steps, weighted by batch size.",10,MUTED)
    rows = []
    for epoch in range(1, EPOCHS+1):
        block = [r for r in hist if r["epoch"] == epoch]
        values = [f"{weighted(block,k):.4f}" if block else "—" for k in ("loss","trace","answer")]
        result = f"{count(scores[epoch])} / 128" if epoch in scores else pending.get(epoch, "—")
        rows.append([epoch, f"{sum(r['n'] for r in block)} / {n}", *values, result])
    table(fig,.296, ["Epoch","Examples","Objective","Thinking","Answer","Optimal"],rows,first=.115)
    label(fig,.07,.089,"The objective weights thinking loss at 90% and final-answer loss at 10%. Prompts and forced closing\ntags are masked. Only completed evaluations contribute to the accuracy curves on page 2.",10,MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def performance(pdf, scores, teacher):
    base = scores[0]
    last = max(scores)
    current = scores[last]
    change = count(current)-count(base)
    title = f"Epoch {last} solved {count(current)} of 128" if last else "Held-out performance"
    subtitle = (f"{100*change/128:+.1f} percentage points vs. 4B zero-shot    /    {100*(accuracy(current)-accuracy(teacher)):+.1f} points vs. 27B"
                if last else "The first checkpoint evaluation is pending. Dashed lines show the two reference models.")
    fig = page(title, subtitle, 2)
    label(fig,.07,.81,"Exact and minimal solutions",15,INK,True)
    ax = axes(fig,[.135,.529,.77,.24])
    ax.set_xlim(-.12,EPOCHS+.12)
    ax.set_ylim(0,1.04)
    ax.set_xticks(range(EPOCHS+1), ["Zero-shot"]+[f"Epoch {i}" for i in range(1,EPOCHS+1)])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    for group, c in [(teacher,ORANGE),(base,MUTED)]:
        ax.axhline(accuracy(group), ls="--", color=c, lw=1.4)
    for kind, c in [("all",TEAL),("mixed",BLUE)]:
        ax.plot(list(scores),[accuracy([r for r in rows if kind=="all" or r["topology"]==kind])
                             for rows in scores.values()],marker="o",ms=6,lw=2.3,color=c)
    for x, name, c in [(.09,"●   Overall",TEAL),(.27,"●   Mixed only",BLUE),(.48,"– –   4B overall",MUTED),(.70,"– –   27B overall",ORANGE)]:
        label(fig,x,.47,name,10,c,True)
    rows=[]
    for name, group in [("4B zero-shot",base), *[(f"SFT epoch {k}",v) for k,v in scores.items() if k],("27B teacher",teacher)]:
        rows.append([name,count(group,"valid"),count(group,"exact"),count(group),f"{accuracy(group):.1%}",
                     count(group,"forced_close")])
    table(fig,.425,["Model","Valid","Exact","Optimal","Rate","At cap"],rows,first=.20)
    if last:
        gains = sum(b["optimal"] and not a["optimal"] for a,b in zip(base,current,strict=True))
        label(fig,.07,.162,f"Epoch {last} gained {gains} solutions and lost {gains-change} compared with the same 128 zero-shot prompts.",11,TEAL,True)
    label(fig,.07,.105,"Valid expressions use available values and at most 16 parts. Exact solutions match the target as a\nrational number. Optimal solutions also use the fewest resistors. At cap counts forced thinking stops.",10,MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def breakdown(pdf, scores, teacher, candidates, train):
    fig = page("Which circuits improved?", "Optimal solutions by the minimum number of resistors and by connection type.", 3)
    groups = [*scores.values(),teacher]
    headers = ["Test group","N","4B"] + [f"Ep {x}" for x in scores if x] + ["27B"]
    def row(name, size=None, kind=None, percent=False):
        subsets = [[r for r in group if (not size or r["minimum"]==size) and (not kind or r["topology"]==kind)]
                   for group in groups]
        return [name,len(subsets[0]),*[f"{accuracy(s):.1%}" if percent else count(s) for s in subsets]]
    kinds = [("Pure series","series"), ("Pure parallel","parallel"), ("Mixed","mixed")]
    rates = [row("All problems",percent=True)] + [row(name,kind=kind,percent=True) for name,kind in kinds]
    rates += [row(f"{n} resistors",n,percent=True) for n in range(2,6)]
    table(fig,.812,headers,rates,.027,first=.19,size=9.4)
    label(fig,.07,.551,"Optimal solutions out of N",13,INK,True)
    cells = [row(f"{n}   /   {name.lower()}",n,kind) for n in range(2,6) for name, kind in kinds
             if n>2 or kind!="mixed"]
    table(fig,.514,headers,cells,.024,first=.19,size=9.4)
    moved = sum(r["moved"] for r in candidates)
    label(fig,.07,.183,"How to read the results",12,INK,True)
    label(fig,.07,.119,
          f"Of {len(candidates)-moved:,} new replies and {moved} moved from the expanded evaluation, {len(train)} were optimal and used for SFT.\n"
          "The original 128 value sets remain disjoint. Mixed means every optimal network needs both operations.\n"
          "Two resistors cannot be mixed. Small cells are noisy. Each model gets one greedy, tool-free attempt.\n"
          "The 4B uses NF4 and rank-16 LoRA for SFT. The 27B uses UD-Q4_K_XL. Both reserve 192 answer tokens.",9.6,MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def method(pdf, scores, candidates, train):
    fig = page("From teacher replies to training data",
               "The student learned from verified 27B responses, including the thinking text and final expression.", 4)
    label(fig,.07,.81,"Teacher responses retained for SFT",14,INK,True)
    def tally(name, subset):
        counts = [sum(r["teacher"]["optimal"] and r["topology"] == kind for r in subset)
                  for kind in ("series","parallel","mixed")]
        return [name,len(subset),*counts,sum(counts),f"{sum(counts)/len(subset):.1%}"]
    rows = [tally("All candidates",candidates),
            tally("Generated",[r for r in candidates if not r["moved"]]),
            tally("Transferred",[r for r in candidates if r["moved"]])]
    rows += [tally(f"{n} resistors",[r for r in candidates if r["minimum"]==n]) for n in range(2,6)]
    table(fig,.765,["Source or size","Offered","Series","Parallel","Mixed","Kept","Yield"],rows,first=.20)
    label(fig,.07,.496,
          f"Each prompt offers three reusable values. Exact arithmetic checks the target. Enumerating all smaller\n"
          f"networks certifies the minimum. The filter excluded {len(candidates)-len(train)} responses. No test value set entered SFT.",
          10,MUTED)
    label(fig,.07,.426,"Training and evaluation",14,INK,True)
    label(fig,.07,.356,
          "Training started from the original Qwen3.5-4B checkpoint. Rank-16 adapters with scale α = 32\n"
          "updated attention projections on a frozen NF4 model. AdamW used batches of up to eight, five\n"
          "warmup steps and cosine decay from a peak learning rate of 0.00005. Each epoch reshuffled the\n"
          "same data. Qwen3.6-27B used llama.cpp and the 4B models used Transformers.",10,MUTED)
    label(fig,.07,.261,"Paired comparison with zero-shot",14,INK,True)
    if len(scores) > 1:
        epoch = max(scores)
        delta = np.array([int(b["optimal"]) - int(a["optimal"])
                          for a,b in zip(scores[0],scores[epoch],strict=True)])
        rng = np.random.default_rng(2026)
        boot = np.zeros(10000)
        for n in range(2,6):
            part = delta[[r["minimum"] == n for r in scores[0]]]
            boot += rng.choice(part, (len(boot), len(part))).sum(axis=1)
        lo, hi = np.percentile(100*boot/len(delta),[2.5,97.5])
        label(fig,.07,.217,f"Epoch {epoch} vs. 4B zero-shot     {100*delta.mean():+.1f} points     /     95% interval     {lo:+.1f} to {hi:+.1f} points",11,TEAL,True)
    else:
        label(fig,.07,.217,"The paired comparison will appear after the first complete evaluation.",10,TEAL,True)
    label(fig,.07,.133,
          "The interval uses 10,000 paired bootstrap samples within resistor count. It measures variation across\n"
          "problems for this training run. The same 128 problems appear throughout. Treat differences between\n"
          "epochs as exploratory. The primary comparison uses the fifth epoch, regardless of earlier scores.",10,MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def refresh():
    hist = list(read(RUN / "history.jsonl"))
    train = list(read(RUN / "train.jsonl"))
    candidates = list(read(RUN / "candidates.jsonl"))
    test = list(read(RUN / "test.jsonl"))
    scores = {0:collect(test,[BASE / "before.jsonl"])}
    teacher = collect(test,[REFERENCE / "before.jsonl"])
    pending = {}
    for epoch in range(1,EPOCHS+1):
        path = RUN / f"eval-{epoch}.jsonl"
        length = sum(1 for _ in read(path))
        if length == len(test):
            scores[epoch] = collect(test,[path])
        elif length:
            pending[epoch] = f"{length} tested"
    tmp = PDF.with_suffix(".tmp")
    with PdfPages(tmp,metadata={"Title":"Resistor synthesis • Qwen SFT learning curves"}) as pdf:
        curves(pdf,hist,len(train),scores,pending)
        performance(pdf,scores,teacher)
        breakdown(pdf,scores,teacher,candidates,train)
        method(pdf,scores,candidates,train)
    tmp.replace(PDF)
    print(PDF,len(hist),"steps",len(scores)-1,"evaluations",flush=True)
    return len(scores)-1 == EPOCHS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch",action="store_true")
    args = parser.parse_args()
    previous = None
    while True:
        signature = {p.name:p.stat().st_mtime_ns for p in RUN.glob("*.jsonl")}
        if signature != previous:
            if refresh() or not args.watch:
                break
            previous = signature
        time.sleep(20)


if __name__ == "__main__":
    main()
