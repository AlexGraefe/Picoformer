"""Publish QLoRA validation curves, then the locked test comparison."""
import argparse
import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from picoformer.resistor_curves import (
    BLUE, INK, MUTED, ORANGE, TEAL, PdfPages, PercentFormatter, axes, label, plt, table,
)
from picoformer.resistor_direct import PER_EPOCH, RUN, SELECTED, audit
from picoformer.resistor_distill import key, read
from picoformer.resistor_student import BASE, REFERENCE, RUN as DISTILLED, collect

PDF = RUN / "direct-sft.pdf"


def metrics(rows, size=None, kind=None):
    sub = [r for r in rows if (not size or r["minimum"] == size)
           and (not kind or r["topology"] == kind)]
    return dict(n=len(sub), **{k:sum(r[k] for r in sub) for k in ("valid","exact","optimal")})


def rate(m):
    return m["optimal"] / m["n"]


def fmt(m):
    return f"{m['optimal']}/{m['n']}   {rate(m):.1%}"


def page(title, subtitle, num, total):
    fig = plt.figure(figsize=(8.5,11))
    label(fig,.07,.948,"PICOFORMER     /     DIRECT SFT",9,TEAL,True)
    label(fig,.93,.948,"QWEN3.5–4B     /     NF4 QLoRA     /     NO TOOLS",9,TEAL,True,"right")
    label(fig,.07,.9,title,22,INK,True)
    label(fig,.07,.861,subtitle,11,MUTED)
    when = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%d %b %Y   %H:%M:%S %Z")
    label(fig,.07,.04,"Direct resistor synthesis    /    Two to five components                         Updated " + when,9,MUTED)
    label(fig,.93,.04,f"{num}   /   {total}",9,MUTED,True,"right")
    return fig


def curves(pdf, data, losses, selection, total, test=None):
    last = max(data)
    best = max(data,key=lambda step: data[step][0]["optimal"])
    if selection:
        title = f"Validation selected step {best:,}"
    else:
        title = f"Direct QLoRA   /   step {losses[-1]['step']:,}"
    sub = f"Validation through step {last:,}    •    {losses[-1]['epoch']:.2f} passes over 128,000 exact circuits"
    if test:
        title = f"Direct SFT solved {test['all']['optimal']} of 448 test cases"
        sub = (f"Step {selection['step']:,}    •    {rate(test['all']):.1%} overall    •    "
               f"{fmt(test['five'])} with five resistors    •    Test breakdown on page 2")
    fig = page(title,sub,1,total)
    label(fig,.07,.805,"Validation accuracy   /   exact and minimal",14,INK,True)
    ax = axes(fig,[.129,.56,.78,.208])
    xmax = max(1000,losses[-1]["step"],last)
    for i,(name,color) in enumerate([("All sizes",BLUE),("Five resistors",TEAL),("Five, mixed only",ORANGE)]):
        ax.plot(list(data),[rate(stats[i]) for stats in data.values()],
                marker="o",ms=3.5,lw=1.8,color=color,label=name)
    ax.set_ylim(0,1.03)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(-.015*xmax,1.015*xmax)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.11),ncol=3,frameon=False,fontsize=10)
    label(fig,.07,.456,"Training loss on answer tokens",14,INK,True)
    label(fig,.93,.456,"Cross-entropy in nats   /   log scale",10,MUTED,False,"right")
    ax = axes(fig,[.129,.264,.78,.156])
    xs = [r["step"] for r in losses]
    ys = [r["loss"] for r in losses]
    ax.semilogy(xs,ys,lw=.7,color=BLUE,alpha=.27)
    ax.semilogy(xs,[sum(ys[max(0,i-9):i+1])/min(10,i+1) for i in range(len(xs))],lw=1.6,color=BLUE)
    for step in range(PER_EPOCH,xmax+1,PER_EPOCH):
        ax.axvline(step,ls="--",color=MUTED,lw=.8)
    ax.set_xlim(-.015*xmax,1.015*xmax)
    ax.set_xlabel("Optimizer step",color=MUTED,fontsize=10)
    label(fig,.07,.192,"Dashed lines mark completed passes. The dark line averages 10 logged losses. Step 0 is zero-shot.",9.5,MUTED)
    rows = []
    for i in dict.fromkeys([0,best,last]):
        rows.append(["Zero-shot" if i==0 else f"Step {i:,}",*[fmt(m) for m in data[i]]])
    table(fig,.156,["Validation","All sizes","Five resistors","Five, mixed"],rows,.027,first=.19)
    pdf.savefig(fig)
    plt.close(fig)


def detail(pdf, base, current, step, final, total):
    five = metrics(current,5)
    title = f"Five resistors   /   {five['optimal']} of {five['n']} solved"
    sub = ("Test set" if final else "Validation only") + f"    •    Step {step:,}    •    Exact, shortest circuits out of all attempts"
    fig = page(title,sub,2,total)
    def row(title,n=None,t=None):
        a,b = [metrics(group,n,t) for group in (base,current)]
        return [title,fmt(a),fmt(b),f"{100*(rate(b)-rate(a)):+.1f} pp"]
    kinds = [("Pure series","series"), ("Pure parallel","parallel"), ("Mixed","mixed")]
    headings = ["Minimum size or type","Zero-shot",f"Step {step:,}","Change"]
    overall = [row("All sizes")]+[row(f"{n} resistors",n) for n in range(2,6)]
    overall += [row(name,None,t) for name,t in kinds]
    table(fig,.814,headings,overall,.029,first=.25)
    label(fig,.07,.536,"By size and connection type",14,INK,True)
    cells = [row(f"{n}    /    {name.lower()}",n,t) for n in range(2,6) for name,t in kinds if n>2 or t!="mixed"]
    table(fig,.494,["Resistors and type",*headings[1:]],cells,.028,first=.25)
    a = metrics(current)
    label(fig,.07,.131,f"{a['valid']} valid expressions     •     {a['exact']} exact     •     {a['optimal']} exact and minimal",11,TEAL,True)
    label(fig,.07,.087,"Mixed means both operations are necessary at the minimum size. Two resistors cannot form a mixed\nnetwork. Invalid answers count as failures. Changes are in percentage points.",9.8,MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def method(pdf, splits, selection, total):
    fig = page("How the test set was protected",
               "Training, validation and testing use disjoint sets of three available resistor values.",3,total)
    headers = ["Split","Value sets","Problems","Series","Parallel","Mixed"]
    rows = []
    for name,group in splits.items():
        rows.append([name,len({tuple(r["available"]) for r in group}),f"{len(group):,}",
                     *[f"{sum(r['topology']==k for r in group):,}" for k in ("series","parallel","mixed")]])
    table(fig,.802,headers,rows,.035,first=.17)
    label(fig,.07,.64,"Separation and selection",14,INK,True)
    label(fig,.07,.564,
          "The split check sorts the three values before comparing them. No triple occurs in two splits, even\n"
          "with a different target. Individual resistor values can recur. The 448 test problems include the original\n"
          "128 benchmark cases. They were used in earlier experiments and excluded from checkpoint selection\n"
          "for this run. The adapter starts from the original 4B model.",10,MUTED)
    stopping = ("After the early probes, validation runs every 2,000 steps. A gain of at least six additional solves out of\n"
                "1,024 resets patience. Training ends after at least one full pass and six checks without such a gain.\n"
                "The highest validation score wins, with ties going to the earlier checkpoint.")
    if selection and selection.get("reason") == "user_confirmed_plateau":
        stopping = ("Validation scores at steps 52,000 through 60,000 were 806, 800, 807, 803 and 804 out of 1,024.\n"
                    "Training stopped after four checks without a six-solve gain, two checks before automatic stopping.\n"
                    "The checkpoint with the highest overall validation score was fixed before test scoring began.")
    label(fig,.07,.447,stopping,10,MUTED)
    status = ("Test results stay hidden until validation selects a checkpoint." if not selection else
              f"Last validation at {selection['stopped_at']:,}    /    Selected step {selection['step']:,}    /    {selection['solved']} validation solves")
    label(fig,.07,.368,status,10.5,TEAL,True)
    label(fig,.07,.311,"What the student learned",14,INK,True)
    label(fig,.07,.186,
          "A solver builds exact networks with rational arithmetic and checks all smaller sizes. Half the training\n"
          "targets require five components, including 48,000 mixed examples. The loss covers only the circuit\n"
          "expression and end token. No teacher replies, tools or reasoning traces enter direct SFT.\n\n"
          "The frozen Qwen3.5-4B model uses NF4 with BF16 compute. Rank-16 adapters use α = 32, batch size 8,\n"
          "and AdamW with a peak rate of 0.00005. Five warmup steps precede a five-pass cosine schedule.\n"
          "Each direct attempt is greedy with up to 192 answer tokens. Thinking is disabled throughout.",10,MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def references(pdf, base, selected):
    original = list(read(DISTILLED/"test.jsonl"))
    def align(rows):
        by_prompt = {key(r):r for r in rows}
        return [by_prompt[key(r)] for r in original]
    groups = [align(base),align(selected),collect(original,[BASE/"before.jsonl"]),
              collect(original,[DISTILLED/"eval-1.jsonl"]),collect(original,[REFERENCE/"before.jsonl"])]
    fig = page("The original 128 benchmark problems",
               "The two direct columns use no thinking. The last three columns are archived 4,096-token runs.",4,4)
    def row(name,n=None,t=None):
        return [name,*[str(metrics(group,n,t)["optimal"]) for group in groups],metrics(groups[0],n,t)["n"]]
    headers = ["Optimal solves","Base","Direct SFT","Base + T","Distill + T","27B + T","N"]
    rows = [row("Overall"),*[row(f"{n} resistors",n) for n in range(2,6)],
            row("Pure series",None,"series"),row("Pure parallel",None,"parallel"),row("Mixed",None,"mixed")]
    table(fig,.81,headers,rows,.028,first=.21,size=9.4)
    label(fig,.07,.54,"Number solved in each group",13,INK,True)
    rows = [row(f"{n}    /    {t}",n,t) for n in range(2,6) for t in ("series","parallel","mixed") if n>2 or t!="mixed"]
    table(fig,.505,headers,rows,.024,first=.21,size=9.4)
    label(fig,.07,.141,
          "T indicates a thinking budget of 4,096 tokens. All models use the same task prompt. Distill + T is the\n"
          "first complete epoch on 888 verified Qwen3.6-27B replies. The 27B reference uses UD-Q4_K_XL.\n"
          "Training data and inference budgets differ, so the scores do not isolate the effect of distillation.\n"
          "The 4B baseline and direct SFT comparison on page 2 uses identical decoding settings.",9.6,MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def refresh(splits,cache):
    losses = list(read(RUN/"history.jsonl"))
    if not losses or not (RUN/"dev-0.done").exists():
        return False
    dev = splits["Validation"]
    for marker in RUN.glob("dev-*.done"):
        step = int(marker.stem.split("-")[1])
        if step not in cache:
            rows = collect(dev,[RUN/f"dev-{step}.jsonl"])
            cache[step] = [metrics(rows),metrics(rows,5),metrics(rows,5,"mixed")]
    data = dict(sorted(cache.items()))
    selection = json.loads(SELECTED.read_text()) if SELECTED.exists() else None
    final = (RUN/"complete").exists()
    summary = None
    if final:
        step = selection["step"]
        base,current = [collect(splits["Test"],[RUN/f"test-{name}.jsonl"]) for name in ("zero","selected")]
        summary = {"selection":selection, "validation":data}
        for name,group in [("zero",base),("selected",current)]:
            summary[name] = dict(all=metrics(group), five=metrics(group,5),
                by_size={n:metrics(group,n) for n in range(2,6)},
                by_type={t:metrics(group,None,t) for t in ("series","parallel","mixed")},
                by_size_and_type={f"{n}-{t}":metrics(group,n,t) for n in range(2,6)
                                  for t in ("series","parallel","mixed")})
        (RUN/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    else:
        step = max(data)
        base,current = [collect(dev,[RUN/f"dev-{i}.jsonl"]) for i in (0,step)]
    total = 4 if final else 3
    tmp = PDF.with_suffix(".tmp")
    with PdfPages(tmp,metadata={"Title":"Direct QLoRA for resistor networks up to five components"}) as pdf:
        curves(pdf,data,losses,selection,total,summary and summary["selected"])
        detail(pdf,base,current,step,final,total)
        method(pdf,splits,selection,total)
        if final:
            references(pdf,base,current)
    tmp.replace(PDF)
    print("PDF training",losses[-1]["step"],"evaluated",step,"final",final,flush=True)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch",action="store_true")
    args = parser.parse_args()
    splits = {name:list(read(RUN/f"{file}.jsonl")) for name,file in
              [("Training","train"),("Validation","validation"),("Test","test")]}
    audit(*splits.values())
    cache = {}
    while True:
        if refresh(splits,cache) or not args.watch:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
