"""Throwaway test (video 3, brand mention monitor): load a zero-shot model on a gp-2 machine and tag 5 texts.
Logs whether the model was already cached, the load time, each text's time and the peak memory."""
import os
import resource
import time
from dataclasses import dataclass

from dagflows.authoring import Execution, Retry, Workflow
from dagflows.runtime import Ctx

wf = Workflow("mention-tag-test")
MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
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
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


@wf.node(depends=[start],
         execution=Execution(machine="gp-2", timeout_secs=900),
         retry=Retry(max_attempts=1))
def tag(start: Start, ctx: Ctx) -> dict:
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    hub = os.path.join(os.environ["HF_HOME"], "hub")
    cached = os.path.isdir(hub) and any("deberta" in d for d in os.listdir(hub))
    ctx.log.info(f"model cached before the run: {cached}, HF_HOME {os.environ['HF_HOME']}")
    t0 = time.time()
    import torch
    from transformers import pipeline
    torch.set_num_threads(2)
    ctx.log.info(f"import {time.time() - t0:.1f} s, torch {torch.__version__}, "
                 f"cuda {torch.cuda.is_available()}, cpus {os.cpu_count()}, peak {peak_mb()} MB")
    t1 = time.time()
    clf = pipeline("zero-shot-classification", model=MODEL, device=-1)
    ctx.log.info(f"model load {time.time() - t1:.1f} s, peak {peak_mb()} MB")
    out = []
    for text in TEXTS:
        t2 = time.time()
        r = clf(text, candidate_labels=LABELS,
                hypothesis_template="This text is {}.")
        out.append({"text": text, "label": r["labels"][0],
                    "score": round(r["scores"][0], 3)})
        ctx.log.info(f"{time.time() - t2:.2f} s  {r['labels'][0]} "
                     f"{r['scores'][0]:.2f}  {text[:40]}")
    size = sum(os.path.getsize(os.path.join(d, f))
               for d, _, fs in os.walk(os.environ["HF_HOME"]) for f in fs)
    ctx.log.info(f"done: peak {peak_mb()} MB, model files {size // 2**20} MB, "
                 f"total {time.time() - t0:.1f} s")
    return {"tags": out, "peak_mb": peak_mb()}
