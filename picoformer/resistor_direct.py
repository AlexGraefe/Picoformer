"""Direct NF4 QLoRA on exact networks of two to five resistors."""
import argparse
import json
import multiprocessing
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from picoformer.resistor_distill import ANSWER, SEED, read, write
from picoformer.resistor_pipeline import networks, validation
from picoformer.resistor_student import (
    BATCH_SIZE, EPOCHS, collect, encode_direct, learning_rate, load, new_adapter,
)
from picoformer.resistors import evaluation_rows, prediction, prompt

RUN = Path("/data/picoformer/resistors/direct-5-qlora")
TRAIN_SIZE = 128000
PER_EPOCH = TRAIN_SIZE // BATCH_SIZE
INTERVAL = 2000
PATIENCE = 6
GAIN = 6  # Six additional solves on 1,024 validation cases.
SELECTED = RUN / "selection.json"


def audit(train, dev, test):
    """Check all prompts, including permutations of the available resistor values."""
    splits = (train, dev, test)
    triples = [{tuple(sorted(row["available"])) for row in rows} for rows in splits]
    if any(triples[i] & triples[j] for i,j in [(0,1),(0,2),(1,2)]):
        raise ValueError("Shared value sets between training, validation or test")
    original = {tuple(r["available"]) for r in evaluation_rows(SEED, 32)}
    if not original.issubset(triples[2]):
        raise ValueError("Missing original test triples")
    for rows in splits:
        if len({(tuple(sorted(r["available"])), r["target"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate problem")
    if [len(rows) for rows in splits] != [TRAIN_SIZE,1024,448]:
        raise ValueError("Incomplete split")
    return dict(zip(["train","validation","test"],map(len,triples),strict=True))


def prepare():
    test, pool = validation(5)
    rng = random.Random(SEED)
    rng.shuffle(pool)
    dev = []
    for values in pool[:64]:
        buckets = defaultdict(list)
        for row in networks(values, 5):
            buckets[row["minimum"],row["topology"]].append(row)
        for n in range(2,6):
            for t, k in zip(("series","parallel","mixed"), (2,2,0) if n==2 else (1,1,2), strict=True):
                dev.extend(rng.sample(buckets[n,t],k))
    rng.shuffle(dev)
    groups = defaultdict(list)
    for values in pool[64:]:
        for row in networks(values,5):
            groups[row["minimum"],row["topology"]].append(row)
    train = [r for (n,_),g in groups.items() if n <= 3 for r in g]
    for n, count in [(4,TRAIN_SIZE//2-len(train)),(5,TRAIN_SIZE//2)]:
        pure = min(count//6,8000)
        for t,quota in [("series",pure),("parallel",pure),("mixed",count-2*pure)]:
            train.extend(rng.sample(groups[n,t],quota))
    del groups
    rng.shuffle(train)
    print("Distinct triples",audit(train,dev,test))
    for group in (train,dev):
        for r in group:
            if not prediction(r,r["solution"])["optimal"]:
                raise ValueError(f"Network check failed on {r}")
    for r in dev:
        del r["solution"]
    for name,rows in [("train",train),("validation",dev),("test",test)]:
        write(RUN/f"{name}.jsonl",rows)
        print(name,len(rows),Counter((r["minimum"],r["topology"]) for r in rows))


def require_volume():
    if not Path("/data").is_mount() or not RUN.resolve().is_relative_to("/data"):
        raise RuntimeError("The /data drive must be mounted")
    RUN.mkdir(exist_ok=True,parents=True)


def direct_loss(model, tok, examples):
    """Right pad inputs and average the per-example answer losses, including EOS."""
    import torch

    width = max(len(x) for x,_,_,_ in examples)
    inputs = torch.full((len(examples),width),tok.pad_token_id)
    labels = torch.full_like(inputs,-100)
    lengths = []
    for j,(x,start,y,n) in enumerate(examples):
        inputs[j,:len(x)] = torch.tensor(x)
        labels[j,start:start+n] = torch.tensor(y)
        lengths.append(n)
    labels = labels.to(model.device)
    hidden = model.get_base_model().model(input_ids=inputs.to(model.device), use_cache=False).last_hidden_state
    mask = labels != -100
    logits = model.get_output_embeddings()(hidden[mask])
    losses = torch.nn.functional.cross_entropy(logits.float(),labels[mask],reduction="none")
    return torch.stack([x.mean() for x in losses.split(lengths)]).mean()


def train():
    import torch

    logs = RUN / "history.jsonl"
    if logs.exists() and logs.stat().st_size:
        raise FileExistsError("Use a fresh output directory for a new run")
    rows = list(read(RUN / "train.jsonl"))
    print("Triples",audit(rows,list(read(RUN/"validation.jsonl")),list(read(RUN/"test.jsonl"))))
    model,tok,params,optimizer = new_adapter()
    if not model.is_loaded_in_4bit or sum(p.numel() for p in params) != 8519680:
        raise ValueError("Unexpected QLoRA configuration")
    print("Training NF4 with BF16 compute, rank 16, batch", BATCH_SIZE, flush=True)
    rng = random.Random(SEED)
    step = 0
    start = time.monotonic()
    totals = []
    with logs.open("w") as stream:
        while not SELECTED.exists():
            rng.shuffle(rows)
            for i in range(0,len(rows),BATCH_SIZE):
                if SELECTED.exists():
                    return
                step += 1
                lr = learning_rate(min(step,EPOCHS*PER_EPOCH),EPOCHS*PER_EPOCH)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                examples = [encode_direct(tok,dict(r,prompt=prompt(r))) for r in rows[i:i+BATCH_SIZE]]
                with torch.autocast("cuda",torch.bfloat16):
                    loss = direct_loss(model,tok,examples)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                optimizer.step()
                totals.append(loss.detach())
                if step <= 3 or step % 20 == 0:
                    item = dict(step=step,epoch=step/PER_EPOCH,lr=lr,loss=torch.stack(totals).mean().item(),
                                norm=norm.item(),seconds=round(time.monotonic()-start,1),
                                peak_mb=torch.cuda.max_memory_allocated()//2**20)
                    print(json.dumps(item),file=stream,flush=True)
                    print(item,flush=True)
                    totals.clear()
                if step in (100,500,1000) or step % INTERVAL == 0:
                    target = RUN / f"step-{step}"
                    model.save_pretrained(target,save_embedding_layers=False)
                    (target/"ready").touch()
                    # Limit speculative work while an evaluator is behind.
                    while step >= 2*INTERVAL and not (RUN/f"dev-{step-INTERVAL}.done").exists():
                        if SELECTED.exists():
                            return
                        time.sleep(5)


def decide(history):
    """Stop when six scheduled checks fail to improve by six solves since the last gain."""
    best = max(history,key=history.get)
    anchor = None
    for step in sorted(history):
        if step and step % INTERVAL == 0 and (anchor is None or history[step] >= history[anchor]+GAIN):
            anchor = step
    current = max(history)
    if anchor and current >= PER_EPOCH and current-anchor >= PATIENCE*INTERVAL:
        return dict(step=best,solved=history[best],anchor=anchor,stopped_at=current)
    return None


def predict(rows,step,batch,dest):
    """Release every reference to the model and CUDA context between checkpoints."""
    worker = multiprocessing.get_context("spawn").Process(
        target=_predict, args=(rows, step, batch, dest)
    )
    worker.start()
    worker.join()
    if worker.exitcode:
        raise RuntimeError(f"Evaluation failed at step {step}, exit {worker.exitcode}")


def _predict(rows,step,batch,dest):
    import torch
    from peft import PeftModel
    from picoformer.countdown_grpo import render
    model,tok = load()
    if step:
        model = PeftModel.from_pretrained(model,RUN/f"step-{step}")
    model.eval()
    answers = []
    with torch.inference_mode():
        for i in range(0,len(rows),batch):
            group = rows[i:i+batch]
            inputs = tok([render(tok,r,enable_thinking=False,prompt_fn=prompt) for r in group],
                         padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
            out = model.generate(**inputs,do_sample=False,max_new_tokens=ANSWER,use_cache=True,
                                 disable_compile=True)
            replies = tok.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
            answers.extend(dict(prediction(r,a),trace_tokens=0,forced_close=False)
                           for r,a in zip(group,replies,strict=True))
    write(dest,answers)


def evaluate(batch):
    dev = list(read(RUN/"validation.jsonl"))
    history = {}
    step = 0
    while not SELECTED.exists():
        if step and not (RUN/f"step-{step}/ready").exists():
            time.sleep(5)
            continue
        path = RUN/f"dev-{step}.jsonl"
        if not path.exists():
            predict(dev,step,batch,path)
        history[step] = sum(r["optimal"] for r in collect(dev,[path]))
        print("Validation",step,history[step],"/",len(dev),flush=True)
        selection = decide(history)
        if selection:
            write(SELECTED,[selection])
        (RUN/f"dev-{step}.done").touch()
        step = {0:100,100:500,500:1000,1000:INTERVAL}.get(step,step+INTERVAL)
    selected = json.loads(SELECTED.read_text())["step"]
    test = list(read(RUN/"test.jsonl"))
    for name,step in [("zero",0),("selected",selected)]:
        path = RUN/f"test-{name}.jsonl"
        if not path.exists():
            predict(test,step,batch,path)
        print("Test",name,sum(r["optimal"] for r in collect(test,[path])),flush=True)
    (RUN/"complete").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","train","eval"])
    parser.add_argument("--batch",type=int,default=32)
    args = parser.parse_args()
    require_volume()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "train":
        train()
    else:
        evaluate(args.batch)


if __name__ == "__main__":
    main()
