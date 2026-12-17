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


def tagger(log):
    import numpy as np
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    t = time.time()
    path = hf_hub_download(REPO, "onnx/model.onnx")
    tok = Tokenizer.from_file(hf_hub_download(REPO, "onnx/tokenizer.json"))
    log(f"download/check {time.time() - t:.1f} s")
    t = time.time()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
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
         execution=Execution(machine="gp-2", timeout_secs=900),
         retry=Retry(max_attempts=1))
def tag(start: Start, ctx: Ctx) -> dict:
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    hub = os.path.join(os.environ["HF_HOME"], "hub")
    cached = os.path.isdir(hub) and any("deberta" in d for d in os.listdir(hub))
    ctx.log.info(f"model cached before the run: {cached}, cpus {os.cpu_count()}")
    t0 = time.time()
    run = tagger(ctx.log.info)
    out = []
    for text in TEXTS:
        t = time.time()
        label, score = run(text)
        out.append({"text": text, "label": label, "score": round(score, 3)})
        ctx.log.info(f"{time.time() - t:.2f} s  {label} {score:.2f}  {text[:40]}")
    size = sum(os.path.getsize(os.path.join(d, f))
               for d, _, fs in os.walk(os.environ["HF_HOME"]) for f in fs)
    ctx.log.info(f"done: peak {peak_mb()} MB, model files {size // 2**20} MB, "
                 f"total {time.time() - t0:.1f} s")
    return {"tags": out, "peak_mb": peak_mb()}
