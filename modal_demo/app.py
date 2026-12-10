"""Fox vs plain sampling on LLaVA-1.5-7B, as a Modal web demo.

    pip install modal && modal setup
    modal run modal_demo/app.py::download      # once: weights into the volume (~14 GB)
    modal serve modal_demo/app.py              # dev URL, hot reload
    modal deploy modal_demo/app.py             # permanent URL

The page offers the pre-picked POPE-adversarial questions in modal_demo/samples (built by build_samples.py from our
archived Kaggle runs) and an upload box. Both arms run in the same container with the same seed, using the repo's own
``fox_generate`` (Track B), so what you see is the code that produced the tables. Live results come from an L4 and can
differ from the recorded T4 results on a few tokens; the page shows the recorded answer beside the live one.
"""
import base64
import io
import json
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
MODEL_ID = "llava-hf/llava-1.5-7b-hf"
GPU = "L4"

app = modal.App("fox-llava-demo")
weights = modal.Volume.from_name("fox-hf-cache", create_if_missing=True)
CACHE = "/cache"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.6", "transformers>=4.57.6,<6", "accelerate>=1.10", "sentencepiece", "numpy",
                 "Pillow", "huggingface_hub", "fastapi[standard]")
    .env({"HF_HOME": CACHE, "PYTHONPATH": "/root/src"})
    .add_local_dir(str(REPO / "src"), "/root/src", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(str(REPO / "modal_demo" / "samples"), "/root/samples")
)

POPE_PROMPT_SUFFIX = ""  # the POPE question is sent verbatim, exactly as in the benchmark runs
WINDOW = "2-15"


@app.function(image=image, volumes={CACHE: weights}, timeout=3600)
def download():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID)
    weights.commit()
    print("weights cached")


@app.cls(image=image, gpu=GPU, volumes={CACHE: weights}, timeout=900, scaledown_window=300)
class Demo:
    @modal.enter()
    def load(self):
        from foxrepro.bench.methods import parse_layer_window
        from foxrepro.fox import attention as A
        self.A = A
        self.layers = parse_layer_window(WINDOW)
        self.model, self.processor = A.load_llava(MODEL_ID, eager_layers=self.layers)

    def _run(self, img, question, fox, max_new_tokens, seed):
        from foxrepro.bench.methods import FOX_DEFAULTS, render_full_prompt
        inputs = dict(self.processor(images=img, text=render_full_prompt(question), return_tensors="pt"))
        kw = dict(single_branch=True, mode="off")
        if fox:
            kw = dict(single_branch=False, mode="as_implemented", gamma=FOX_DEFAULTS["gamma"],
                      ratio=FOX_DEFAULTS["ratio"], tau_js=FOX_DEFAULTS["tau_js"], alpha=FOX_DEFAULTS["alpha"],
                      beta=FOX_DEFAULTS["beta"], fuse_strategy="hybrid", anchor="y_prev")
        r = self.A.fox_generate(self.model, inputs, max_new_tokens=max_new_tokens, greedy=False, top_p=0.9,
                                temperature=1.0, logit_dtype="native", softmax_dtype="fp32",
                                eager_layers=self.layers, seed=seed, collect_trace=fox, **kw)
        text = self.processor.tokenizer.decode(r["token_ids"], skip_special_tokens=True).strip()
        return {"text": text, "n_tokens": r["n_gen_tokens"], "trace": r.get("trace", [])[:64]}

    @modal.method()
    def compare(self, image_bytes: bytes, question: str, max_new_tokens: int = 1, seed: int = 42):
        from PIL import Image
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return {"sampling": self._run(img, question, False, max_new_tokens, seed),
                "fox": self._run(img, question, True, max_new_tokens, seed)}


PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fox · LLaVA-1.5 demo</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Crimson+Pro:wght@500;600;700&display=swap" rel="stylesheet">
<style>
:root{--bg:#F8FAFC;--card:#FFFFFF;--ink:#0F172A;--mut:#475569;--line:#E2E8F0;--pri:#4F46E5;--pri-soft:#EEF2FF;--ok:#15803D;--ok-soft:#DCFCE7;--bad:#B91C1C;--bad-soft:#FEE2E2;--ring:#A5B4FC}
@media (prefers-color-scheme:dark){:root{--bg:#0B1120;--card:#111827;--ink:#F1F5F9;--mut:#CBD5E1;--line:#1F2937;--pri:#818CF8;--pri-soft:#1E1B4B;--ok:#4ADE80;--ok-soft:#052E16;--bad:#F87171;--bad-soft:#450A0A;--ring:#6366F1}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 'Atkinson Hyperlegible',system-ui,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:20px 24px}
header{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;margin-bottom:16px}
h1{font:700 30px/1.15 'Crimson Pro',Georgia,serif;margin:0}
.sub{color:var(--mut);font-size:14px;margin-top:4px}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:13px;padding:4px 10px;border:1px solid var(--line);border-radius:999px;background:var(--card);color:var(--mut)}
.grid{display:grid;grid-template-columns:5fr 7fr;gap:20px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
h2{font:600 18px/1.3 'Crimson Pro',Georgia,serif;margin:0 0 10px}
.gal{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.th{all:unset;cursor:pointer;display:block;border:2px solid var(--line);border-radius:10px;overflow:hidden;background:var(--card);transition:border-color .2s,box-shadow .2s;position:relative}
.th:hover{border-color:var(--ring)}
.th:focus-visible{outline:3px solid var(--ring);outline-offset:2px}
.th[aria-pressed=true]{border-color:var(--pri);box-shadow:0 0 0 3px var(--pri-soft)}
.th img{display:block;width:100%;height:78px;object-fit:cover}
.th span{display:block;font-size:13px;padding:4px 6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-align:center}
.up{margin-top:12px;display:flex;align-items:center;gap:10px;font-size:14px;color:var(--mut)}
.up label{cursor:pointer;display:inline-flex;align-items:center;gap:6px;border:1px dashed var(--line);border-radius:8px;padding:8px 12px;color:var(--ink)}
.up label:hover{border-color:var(--ring)}
.up input{position:absolute;width:1px;height:1px;opacity:0}
.stage{display:grid;grid-template-columns:200px 1fr;gap:16px;align-items:start}
.pv{width:200px;height:200px;border-radius:10px;border:1px solid var(--line);background:var(--pri-soft);object-fit:cover;display:block}
.field{display:flex;flex-direction:column;gap:4px;margin-bottom:10px}
.field label{font-size:13px;color:var(--mut)}
input[type=text],input[type=number]{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:9px 10px;transition:border-color .2s}
input:focus-visible{outline:none;border-color:var(--pri);box-shadow:0 0 0 3px var(--pri-soft)}
.row{display:flex;gap:10px;align-items:flex-end}
.row .field{flex:0 0 120px}
.go{cursor:pointer;font:700 16px/1 inherit;font-family:inherit;color:#fff;background:var(--pri);border:0;border-radius:10px;padding:12px 18px;display:inline-flex;align-items:center;gap:8px;min-height:44px;transition:opacity .2s}
.go:hover{opacity:.92}.go:focus-visible{outline:3px solid var(--ring);outline-offset:2px}.go:disabled{opacity:.55;cursor:progress}
.truth{font-size:14px;color:var(--mut);margin-top:10px;min-height:22px}
.truth b{color:var(--ink)}
.res{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:16px}
.card{border:1px solid var(--line);border-radius:12px;padding:14px;background:var(--card);min-height:150px}
.card.fox{border-color:var(--pri);background:linear-gradient(0deg,var(--card),var(--card)) padding-box}
.card h3{margin:0;font:600 18px/1.2 'Crimson Pro',Georgia,serif;display:flex;justify-content:space-between;align-items:center}
.tag{font:700 12px/1 'Atkinson Hyperlegible',sans-serif;padding:5px 8px;border-radius:999px;display:inline-flex;gap:4px;align-items:center}
.tag.ok{background:var(--ok-soft);color:var(--ok)}.tag.bad{background:var(--bad-soft);color:var(--bad)}
.ans{font-size:26px;font-weight:700;margin:10px 0 6px;min-height:34px;word-break:break-word}
.ans.long{font-size:17px;font-weight:400}
.meta{font-size:13px;color:var(--mut)}
.spin{width:18px;height:18px;border:3px solid var(--pri-soft);border-top-color:var(--pri);border-radius:50%;animation:sp 0.8s linear infinite;display:inline-block;vertical-align:-3px}
@keyframes sp{to{transform:rotate(360deg)}}
@media (prefers-reduced-motion:reduce){.spin{animation:none}*{transition:none!important}}
footer{margin-top:14px;font-size:13px;color:var(--mut)}
@media (max-width:900px){.grid{grid-template-columns:1fr}.gal{grid-template-columns:repeat(4,1fr)}.stage{grid-template-columns:1fr}.pv{width:100%;height:220px}}
</style></head><body><div class="wrap">
<header><div><h1>Fox trên LLaVA-1.5</h1>
<div class="sub">Dismantling Pathological Shortcuts: A Causal Framework for Faithful LVLM Decoding (ICML 2026)</div></div>
<div class="chips"><span class="chip">LLaVA-1.5-7B</span><span class="chip">GPU L4</span><span class="chip">Fox: tầng 2–15</span></div></header>
<div class="grid">
<section class="panel" aria-labelledby="h-s"><h2 id="h-s">Mẫu POPE-Adversarial có sẵn</h2>
<div class="gal" id="g"></div>
<div class="up"><label for="f"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>Tải ảnh khác</label><input type="file" id="f" accept="image/*"><span id="fn">hoặc chọn một mẫu</span></div>
</section>
<section class="panel" aria-labelledby="h-c"><h2 id="h-c">So sánh cùng ảnh, cùng câu hỏi, cùng seed</h2>
<div class="stage"><img id="pv" class="pv" alt="Ảnh đang chọn">
<div><div class="field"><label for="q">Câu hỏi</label><input type="text" id="q" placeholder="Is there a book in the image?"></div>
<div class="row"><div class="field"><label for="n">Token tối đa</label><input type="number" id="n" value="1" min="1" max="128"></div>
<div class="field"><label for="seed">Seed</label><input type="number" id="seed" value="42"></div>
<button class="go" id="go"><svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg><span id="gol">So sánh</span></button></div>
<div class="truth" id="rec" aria-live="polite"></div></div></div>
<div class="res">
<article class="card" aria-live="polite"><h3>Sampling <span id="v1"></span></h3><div class="ans" id="a1">–</div><div class="meta" id="m1">Nucleus sampling, p = 0,9</div></article>
<article class="card fox" aria-live="polite"><h3>Fox <span id="v2"></span></h3><div class="ans" id="a2">–</div><div class="meta" id="m2">Chẩn đoán head, bão hoà logit, cổng JSD</div></article>
</div></section></div>
<footer>Lần đầu sau khi máy nghỉ cần khoảng 1–2 phút để nạp mô hình. Kết quả trực tiếp trên L4 có thể khác vài token so với kết quả đã ghi trên Kaggle T4.</footer>
</div>
<script>
let S=[],cur=null,blob=null,timer=null;const $=i=>document.getElementById(i);
const OK='<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>';
const BAD='<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>';
const obj=q=>q.replace(/^Is there an? /i,'').replace(/ in the image[?]?$/i,'');
fetch('samples').then(r=>r.json()).then(s=>{S=s;$('g').innerHTML=s.map((x,i)=>`<button class="th" id="t${i}" aria-pressed="false" onclick="pick(${i})"><img src="sample_img/${x.image}" alt="${x.question}"><span>${obj(x.question)}</span></button>`).join('');pick(0)});
async function pick(i){const x=S[i];cur=x;document.querySelectorAll('.th').forEach(e=>e.setAttribute('aria-pressed','false'));$('t'+i).setAttribute('aria-pressed','true');
 blob=await (await fetch('sample_img/'+x.image)).blob();$('pv').src=URL.createObjectURL(blob);$('q').value=x.question;$('n').value=1;$('fn').textContent='hoặc chọn một mẫu';
 $('rec').innerHTML=`Đáp án đúng: <b>${x.label}</b> · Đã ghi trên Kaggle (seed 42): Sampling <b>${x.recorded.sampling}</b>, Fox <b>${x.recorded.fox}</b>`;reset();}
function reset(){['a1','a2'].forEach(k=>{$(k).textContent='–';$(k).classList.remove('long')});['v1','v2'].forEach(k=>$(k).innerHTML='');$('m1').textContent='Nucleus sampling, p = 0,9';$('m2').textContent='Chẩn đoán head, bão hoà logit, cổng JSD';}
$('f').onchange=e=>{blob=e.target.files[0];if(!blob)return;cur=null;$('pv').src=URL.createObjectURL(blob);$('fn').textContent=blob.name;$('rec').textContent='';document.querySelectorAll('.th').forEach(el=>el.setAttribute('aria-pressed','false'));reset();};
function verdict(ans){if(!cur||+$('n').value>3)return '';const a=ans.trim().toLowerCase().replace(/[^a-z]/g,'');if(!a)return '';const ok=a.startsWith(cur.label);return `<span class="tag ${ok?'ok':'bad'}">${ok?OK+'Đúng':BAD+'Sai'}</span>`;}
$('go').onclick=async()=>{if(!blob||!$('q').value){$('rec').textContent='Chọn ảnh và nhập câu hỏi trước.';return}
 $('go').disabled=true;reset();const t0=Date.now();const sp='<span class="spin" aria-hidden="true"></span>';
 $('a1').innerHTML=sp;$('a2').innerHTML=sp;timer=setInterval(()=>{$('gol').textContent='Đang chạy… '+Math.round((Date.now()-t0)/1000)+' s'},250);
 const fd=new FormData();fd.append('image',blob);fd.append('question',$('q').value);fd.append('max_new_tokens',$('n').value);fd.append('seed',$('seed').value);
 try{const r=await (await fetch('compare',{method:'POST',body:fd})).json();
  for(const [k,v,t,m] of [['a1',r.sampling,'v1','m1'],['a2',r.fox,'v2','m2']]){$(k).textContent=v.text||'(rỗng)';$(k).classList.toggle('long',v.text.length>20);$(t).innerHTML=verdict(v.text);}
  $('m1').textContent=`${r.sampling.n_tokens} token · nucleus sampling, p = 0,9`;
  const tr=r.fox.trace||[];$('m2').textContent=`${r.fox.n_tokens} token`+(tr.length?` · bước đầu: d_t = ${tr[0].d_t.toFixed(3)}, λ_t = ${tr[0].lambda_t.toFixed(2)}`:'');
 }catch(e){$('a1').textContent='lỗi';$('a2').textContent='lỗi';$('rec').textContent='Không gọi được máy chủ: '+e}
 clearInterval(timer);$('gol').textContent='So sánh';$('go').disabled=false;};
</script></body></html>"""


@app.function(image=image, max_containers=1)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

    api = FastAPI()
    samples = Path("/root/samples")
    demo = Demo()

    @api.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @api.get("/samples")
    def list_samples():
        return json.loads((samples / "samples.json").read_text())

    @api.get("/sample_img/{name}")
    def sample_img(name: str):
        p = samples / Path(name).name
        return FileResponse(p) if p.exists() else JSONResponse({"error": "not found"}, status_code=404)

    @api.post("/compare")
    async def compare(image: UploadFile = File(...), question: str = Form(...),
                      max_new_tokens: int = Form(1), seed: int = Form(42)):
        data = await image.read()
        return await demo.compare.remote.aio(data, question[:300], max(1, min(int(max_new_tokens), 128)), int(seed))

    return api


@app.local_entrypoint()
def smoke():
    """One recorded sample through the GPU path; prints both answers."""
    s = json.loads((REPO / "modal_demo/samples/samples.json").read_text())[0]
    out = Demo().compare.remote((REPO / "modal_demo/samples" / s["image"]).read_bytes(), s["question"], 1, 42)
    print(s["question"], "| label", s["label"], "| recorded", s["recorded"])
    print("live sampling:", out["sampling"]["text"], "| live fox:", out["fox"]["text"])
