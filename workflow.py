"""Throwaway test (video 3, brand mention monitor): a zero-shot tagger on a gp-2 machine, plan B.
The Dagflows builder installs `uv export` requirements from PyPI, so the CPU-only torch index is lost (build 8083dbc
failed: no torch==2.16.0+cpu on PyPI). This version runs the model's ONNX export with ONNX Runtime: no torch at all.
Logs whether the model was already cached, download and load time, each text's time and the peak memory."""
import os
import resource
import time
from dataclasses import dataclass

from dagflows.authoring import Execution, Retry, Workflow
from dagflows.runtime import Ctx

wf = Workflow("mention-tag-test")
REPO = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
LABELS = ["a complaint or a problem", "praise",
          "looking to buy or choosing a tool",
          "other: news or announcement"]
TEXTS = [
    "n8n keeps crashing on large workflows, so frustrating",
    "Zapier's new agents saved me hours this week, love it",
    "Which is better for a 5 person agency, Make or n8n?",
    "Airtable raises prices for its Team plan next month",
    "many details of n8n confuse me, I'm using dify now",
]


@dataclass
class Start:
    note: str = ""


start = wf.trigger("start", event=Start)


def peak_mb() -> int:
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb // 1024 if os.uname().sysname == "Linux" else kb // 2**20


def disk_report(log):
    import shutil
    for d in ("/tmp", os.getcwd(), os.path.expanduser("~"), "/dev/shm", "/srv"):
        try:
            u = shutil.disk_usage(d)
            log(f"disk {d}: free {u.free // 2**20} MB of {u.total // 2**20} MB")
        except OSError as e:
            log(f"disk {d}: {e}")
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            log(" | ".join(l.strip() for l in f.readlines()[:3]))


def tagger(log):
    # revision: the runner's /tmp has about 537 MB free and the fp32 model is 739 MB, so the model is read
    # straight into memory (no file) and ONNX Runtime loads it from bytes
    import httpx
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    # runs 2-3: gp-4 has 1 GB in /tmp, so the 739 MB model fits on disk; is /tmp kept between runs?
    path = "/tmp/model/model.onnx"
    cached = os.path.exists(path)
    log(f"model file there before the run: {cached}")
    t = time.time()
    base = f"https://huggingface.co/{REPO}/resolve/main/onnx/"
    if not cached:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with httpx.stream("GET", base + "model.onnx", follow_redirects=True,
                          timeout=120) as r, open(path, "wb") as f:
            r.raise_for_status()
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    tj = httpx.get(base + "tokenizer.json", follow_redirects=True, timeout=60).text
    tok = Tokenizer.from_str(tj)
    tok.enable_truncation(512)
    log(f"download {os.path.getsize(path) // 2**20} MB in {time.time() - t:.1f} s, peak {peak_mb()} MB")
    t = time.time()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = os.cpu_count() or 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC  # quicker load on 1 CPU
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    log(f"model load {time.time() - t:.1f} s, inputs {names}, peak {peak_mb()} MB")

    def tag(text):
        # premise = the text, hypothesis = each label; softmax over the
        # labels' entailment scores (index 0 is "entailment")
        enc = tok.encode_batch([(text, f"This text is {lab}.") for lab in LABELS])
        n = max(len(e.ids) for e in enc)
        pad = lambda rows: np.array([r + [0] * (n - len(r)) for r in rows], dtype=np.int64)
        feed = {"input_ids": pad([e.ids for e in enc]),
                "attention_mask": pad([e.attention_mask for e in enc])}
        if "token_type_ids" in names:
            feed["token_type_ids"] = pad([e.type_ids for e in enc])
        logits = sess.run(None, feed)[0]
        ent = logits[:, 0]
        p = np.exp(ent - ent.max())
        p /= p.sum()
        k = int(p.argmax())
        return LABELS[k], float(p[k])
    return tag


@wf.node(depends=[start],
         execution=Execution(machine="gp-2", timeout_secs=120),
         retry=Retry(max_attempts=1))
def disk(start: Start, ctx: Ctx) -> dict:
    ctx.log.info(f"gp-2: cpus {os.cpu_count()}")
    disk_report(ctx.log.info)
    return {"ok": True}


@wf.node(depends=[start],
         execution=Execution(machine="gp-4", timeout_secs=900),
         retry=Retry(max_attempts=1))
def tag(start: Start, ctx: Ctx) -> dict:
    disk_report(ctx.log.info)
    ctx.log.info(f"gp-4: cpus {os.cpu_count()}")
    t0 = time.time()
    run = tagger(ctx.log.info)
    out = []
    for text in TEXTS:
        t = time.time()
        label, score = run(text)
        out.append({"text": text, "label": label, "score": round(score, 3)})
        ctx.log.info(f"{time.time() - t:.2f} s  {label} {score:.2f}  {text[:40]}")
    ctx.log.info(f"done: peak {peak_mb()} MB, total {time.time() - t0:.1f} s")
    return {"tags": out, "peak_mb": peak_mb()}
