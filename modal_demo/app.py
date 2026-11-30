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


PAGE = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fox demo</title><style>
:root{--bg:#fafaf7;--fg:#1b1b1b;--mut:#666;--card:#fff;--bd:#d9d9d2;--acc:#1f4e79;--ok:#1f4e79;--no:#8a2b2b}
@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--mut:#9a9a9a;--card:#1f1f1f;--bd:#383838;--acc:#8ab4e8;--ok:#8ab4e8;--no:#e59a9a}}
body{font-family:'Times New Roman',serif;background:var(--bg);color:var(--fg);margin:0;padding:16px;max-width:1000px;margin:auto}
h1{font-size:1.6rem;margin:.2em 0}p.s{color:var(--mut);margin:.2em 0 1em}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:10px}
.th{border:2px solid var(--bd);border-radius:6px;background:var(--card);cursor:pointer;padding:4px;text-align:center;font-size:.8rem}
.th img{width:100%;height:90px;object-fit:cover;border-radius:3px}.th.on{border-color:var(--acc)}
.row{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0;align-items:center}
input[type=text]{flex:1;min-width:220px;padding:8px;font:inherit;border:1px solid var(--bd);border-radius:5px;background:var(--card);color:var(--fg)}
button{padding:8px 16px;font:inherit;border:0;border-radius:5px;background:var(--acc);color:var(--bg);cursor:pointer}button:disabled{opacity:.5}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:640px){.cols{grid-template-columns:1fr}}
.card{border:1px solid var(--bd);background:var(--card);border-radius:8px;padding:12px}.card h3{margin:0 0 6px;font-size:1.05rem}
.ans{font-size:1.4rem;min-height:1.6em}.mut{color:var(--mut);font-size:.9rem}
#pv{max-width:100%;max-height:280px;border-radius:6px;display:block;margin:8px 0}
</style>
<h1>Fox trên LLaVA-1.5-7B</h1>
<p class="s">Cùng ảnh, cùng câu hỏi, cùng seed; chỉ khác bộ giải mã: nucleus sampling thường và Fox (lớp 2–15).</p>
<div class="grid" id="g"></div>
<div class="row"><input type="file" id="f" accept="image/*"><span class="mut">hoặc chọn ảnh có sẵn ở trên</span></div>
<img id="pv" alt="">
<div class="row"><input type="text" id="q" placeholder="Câu hỏi (tiếng Anh), ví dụ: Is there a book in the image?">
<label>token tối đa <input type="number" id="n" value="1" min="1" max="128" style="width:70px"></label>
<label>seed <input type="number" id="seed" value="42" style="width:70px"></label>
<button id="go">So sánh</button></div>
<div id="rec" class="mut"></div>
<div class="cols"><div class="card"><h3>Sampling</h3><div class="ans" id="a1">–</div><div class="mut" id="m1"></div></div>
<div class="card"><h3>Fox</h3><div class="ans" id="a2">–</div><div class="mut" id="m2"></div></div></div>
<p class="mut">Lần đầu sau khi để nguội, máy cần khoảng 1–2 phút để nạp mô hình.</p>
<script>
let S=[],cur=null,blob=null;const $=i=>document.getElementById(i);
fetch('samples').then(r=>r.json()).then(s=>{S=s;$('g').innerHTML=s.map((x,i)=>`<div class="th" id="t${i}" onclick="pick(${i})"><img src="sample_img/${x.image}"><div>${x.question.replace('Is there ','').replace(' in the image?','')}</div></div>`).join('')});
async function pick(i){const x=S[i];cur=x;document.querySelectorAll('.th').forEach(e=>e.classList.remove('on'));$('t'+i).classList.add('on');
 blob=await (await fetch('sample_img/'+x.image)).blob();$('pv').src=URL.createObjectURL(blob);$('q').value=x.question;$('n').value=1;
 $('rec').textContent='Đáp án đúng: '+x.label+'. Kết quả đã ghi (Kaggle T4, seed 42): Sampling = '+x.recorded.sampling+', Fox = '+x.recorded.fox+'.';}
$('f').onchange=e=>{blob=e.target.files[0];cur=null;$('pv').src=URL.createObjectURL(blob);$('rec').textContent='';};
$('go').onclick=async()=>{if(!blob||!$('q').value){alert('Chọn ảnh và nhập câu hỏi');return}
 $('go').disabled=true;['a1','a2'].forEach(k=>$(k).textContent='…');['m1','m2'].forEach(k=>$(k).textContent='');
 const fd=new FormData();fd.append('image',blob);fd.append('question',$('q').value);fd.append('max_new_tokens',$('n').value);fd.append('seed',$('seed').value);
 try{const r=await (await fetch('compare',{method:'POST',body:fd})).json();
  $('a1').textContent=r.sampling.text;$('a2').textContent=r.fox.text;
  $('m1').textContent=r.sampling.n_tokens+' token';
  const t=r.fox.trace||[];$('m2').textContent=r.fox.n_tokens+' token'+(t.length?' · d_t='+t[0].d_t.toFixed(3)+', λ='+t[0].lambda_t.toFixed(2)+' ở bước đầu':'');
 }catch(e){$('a1').textContent=$('a2').textContent='lỗi: '+e}
 $('go').disabled=false;};
</script></html>"""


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
