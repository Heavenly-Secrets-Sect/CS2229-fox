#!/usr/bin/env python3
"""Pick the demo samples from the archived CHAIR runs and fetch their COCO images.

Each sample is an image where, in our own LLaVA-1.5 runs (Kaggle T4, nucleus sampling, same seed), plain sampling's
description mentioned an object that is not in the image and Fox's description did not. "Not in the image" is the
CHAIR verdict: the object is in neither the COCO instance annotations nor the five reference captions. The ground-truth
object list goes into samples.json so the web page can mark hallucinated objects in live outputs the same way.

    PYTHONPATH=src python3 modal_demo/build_samples.py
"""
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import paper_tables as P  # noqa: E402

OUT = REPO / "modal_demo" / "samples"
SEED = 42
N = 8
PROMPT = "Please describe this image in detail."


def run(method: str):
    for r in P.results():
        p = r.prov
        if (r.method == method and r.benchmark == "chair" and r.arm == method and r.decoding == "sampling"
                and r.seed == SEED and p["prompt_template_id"] == "chair_v1" and p.get("wrapper_id", "released") == "released"
                and p["system_prompt_id"] == "llava_v1" and "llava" in p["model_id"].lower()):
            texts = {}
            for line in open(REPO / "results" / "runs" / Path(p["run_file"]).name, encoding="utf-8"):
                d = json.loads(line)
                texts[d["sample_id"]] = d["output"]
            return {o["sample_id"]: o for o in r.outcomes}, texts
    raise SystemExit(f"no archived CHAIR run for {method}")


def as_list(v):
    return json.loads(v.replace("'", '"')) if isinstance(v, str) else list(v)


def main() -> int:
    (so, st), (fo, ft) = run("sampling"), run("fox")
    cand = []
    for sid, s in so.items():
        f = fo.get(sid)
        if not f or sid not in st or sid not in ft:
            continue
        sh, fh = set(as_list(s["hallucinated"])), set(as_list(f["hallucinated"]))
        if sh and not fh and len(st[sid]) < 900:
            cand.append((len(sh), -len(st[sid]), sid, sorted(sh)))
    cand.sort(reverse=True)
    chosen, seen = [], set()
    for _, _, sid, sh in cand:
        if sh[0] in seen:          # vary the hallucinated object across samples
            continue
        seen.add(sh[0])
        chosen.append(sid)
        if len(chosen) == N:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.jpg"):
        old.unlink()
    items = []
    for sid in chosen:
        iid = int(so[sid]["image_id"])
        img = "COCO_val2014_%012d.jpg" % iid
        urllib.request.urlretrieve("http://images.cocodataset.org/val2014/" + img, OUT / img)
        items.append({"id": sid, "image": img, "question": PROMPT, "gt_objects": as_list(so[sid]["gt_objects"]),
                      "recorded": {"sampling": st[sid], "fox": ft[sid],
                                   "sampling_hallucinated": as_list(so[sid]["hallucinated"]),
                                   "fox_hallucinated": as_list(fo[sid]["hallucinated"])}})
    (OUT / "samples.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    for it in items:
        print(it["image"], "| GT:", ",".join(it["gt_objects"]), "| sampling bịa:", ",".join(it["recorded"]["sampling_hallucinated"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
