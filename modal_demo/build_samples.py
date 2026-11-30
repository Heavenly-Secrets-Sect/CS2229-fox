#!/usr/bin/env python3
"""Pick the demo samples from the archived POPE-adversarial runs and fetch their COCO images.

Writes modal_demo/samples/samples.json and the .jpg files. Each entry records what OUR earlier run did on that
exact question (LLaVA-1.5, seed 42, Kaggle T4, one-token POPE protocol): the Sampling answer, the Fox answer and the
label, so the web demo can show the recorded result beside the live one.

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
#: How many of each kind to show: Sampling wrong and Fox right (the point of the paper), both right, Fox wrong.
N_FIXED, N_BOTH, N_BROKEN = 6, 1, 1


def pick(method: str, arm: str):
    for r in P.results():
        p = r.prov
        if (r.method == method and r.benchmark == "pope" and r.split == "adversarial" and r.decoding == "sampling"
                and r.arm == arm and r.seed == SEED and p["prompt_template_id"] == "pope_v0_raw"
                and p.get("wrapper_id", "released") == "released" and p["system_prompt_id"] == "llava_v1"
                and "llava" in p["model_id"].lower() and r.met.get("complete") is not False and p["max_new_tokens"] == 1):
            return r
    raise SystemExit(f"no archived run for {method}/{arm}")


def main() -> int:
    S, F = pick("sampling", "sampling"), pick("fox", "fox")
    so = {o["sample_id"]: o for o in S.outcomes}
    fo = {o["sample_id"]: o for o in F.outcomes}
    qs = {}
    for line in open(REPO / "src/foxrepro/assets/pope/coco_pope_adversarial.json"):
        d = json.loads(line)
        qs["pope/adversarial/q%07d" % d["question_id"]] = d
    groups = {"fixed": [], "both": [], "broken": []}
    for k, q in qs.items():
        if k not in so or k not in fo or q["label"] != "no":
            continue
        a, b = so[k]["correct"], fo[k]["correct"]
        key = "fixed" if (a, b) == (0, 1) else "broken" if (a, b) == (1, 0) else "both" if (a, b) == (1, 1) else None
        if key:
            groups[key].append(k)
    chosen, seen = [], set()
    for key, n in (("fixed", N_FIXED), ("both", N_BOTH), ("broken", N_BROKEN)):
        for k in groups[key]:
            if len([c for c in chosen if c[0] == key]) >= n:
                break
            if qs[k]["image"] in seen:
                continue
            seen.add(qs[k]["image"])
            chosen.append((key, k))
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    for key, k in chosen:
        q = qs[k]
        img = q["image"]
        dst = OUT / img
        if not dst.exists():
            urllib.request.urlretrieve("http://images.cocodataset.org/val2014/" + img, dst)
        items.append({"id": k, "image": img, "question": q["text"], "label": q["label"],
                      "recorded": {"sampling": so[k]["pred"], "fox": fo[k]["pred"], "case": key}})
    (OUT / "samples.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    print(len(items), "samples", [i["recorded"]["case"] for i in items])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
