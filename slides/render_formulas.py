#!/usr/bin/env python3
"""Typeset the formulas of the presentation with LaTeX and export each as a transparent PNG.

Each formula is a standalone LaTeX document (navy text, to match the template), compiled with tectonic in a temp
directory and rasterised with `pdftocairo -png -transp`. Output: papers/formulas/<id>.png (git-ignored,
because most are the paper's own equations). Equation numbers are the paper's (ICML 2026, PMLR v306).

    python3 slides/render_formulas.py            # all
    python3 slides/render_formulas.py f_dt       # one
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "papers" / "formulas"
DPI = 400

PREAMBLE = r"""\documentclass[border=4pt,varwidth=true]{standalone}
\usepackage{amsmath}
\usepackage{newtxtext,newtxmath}   % Times, as in the ICML paper
\usepackage{bm}
\usepackage{xcolor}
\definecolor{navy}{HTML}{14224A}
\definecolor{accent}{HTML}{2552B0}
\definecolor{alert}{HTML}{B3261E}
\newcommand{\X}{\mathbf{X}}
\newcommand{\Lg}{\mathbf{L}}
\newcommand{\Ag}{\mathbf{A}}
\newcommand{\vis}{\mathrm{vis}}
\newcommand{\sys}{\mathrm{sys}}
\newcommand{\txt}{\mathrm{txt}}
\newcommand{\obs}{\mathrm{obs}}
\newcommand{\dop}{\mathrm{do}}
\begin{document}
\color{navy}
"""

#: id -> LaTeX body. `\[ ... \]` display math inside a standalone box; \Large keeps it legible on a slide.
FORMULAS: Dict[str, str] = {
    # --- problem formulation (paper section 3): input and output of the decoding task -------------------------
    "f_input": r"\Large $\X=\big(\X_{\vis},\ \X_{\sys},\ \X_{\txt}\big)$",
    "f_output": r"\Large $Y=\{y_1,\dots,y_L\}$",
    "f_decode": r"\Large $P(y_t\mid \X,\,y_{<t})=\mathrm{Softmax}\big(\mathcal{F}_\theta(\X,\,y_{<t})\big)$",
    "f_attention": r"\Large $\Lg^{(l,h)}=\dfrac{\mathbf{Q}^{(l,h)}\big(\mathbf{K}^{(l,h)}\big)^{\!\top}}{\sqrt{d_k}},\qquad "
                   r"\Ag^{(l,h)}=\mathrm{Softmax}\big(\Lg^{(l,h)}\big)$",
    "f_shortcut": r"\Large $\underbrace{\X_{\sys}\to H_R\to Y_t}_{\text{pathological shortcut}}\qquad\qquad "
                  r"\underbrace{\X_{\vis}\to H\to Y_t}_{\text{faithful path}}$",
    "f_hallu": r"\Large $\text{hallucination:}\quad \exists\, o\in \mathrm{Obj}(Y)\ \text{ such that }\ o\notin \mathrm{Obj}(\X_{\vis})$",
    # --- POPE and CHAIR as input -> output ---------------------------------------------------------------------
    "f_pope_io": r"\Large $(I,\ q_o)\ \longmapsto\ \hat y\in\{\text{Yes},\ \text{No}\}$",
    "f_pope_q": r"\Large $q_o=\text{``Is there a }o\text{ in the image?''}$",
    "f_pope_acc": r"\Large $\mathrm{Acc}=\dfrac1N\sum_{i=1}^{N}\mathbf{1}\big[\hat y_i=y_i\big],\qquad F_1=\dfrac{2PR}{P+R}$",
    "f_chair_s": r"\Large $\mathrm{CHAIR}_S=\dfrac{\big|\{\text{captions with a hallucinated object}\}\big|}{\big|\{\text{all captions}\}\big|}$",
    "f_chair_i": r"\Large $\mathrm{CHAIR}_I=\dfrac{\big|\{\text{hallucinated objects}\}\big|}{\big|\{\text{all mentioned objects}\}\big|}$",
    # --- Fox, section 4 ----------------------------------------------------------------------------------------
    "f_msys": r"\Large $m_{\sys}^{(l,h)}=\dfrac{1}{|\mathcal{Q}|}\sum_{q\in\mathcal{Q}}\ \sum_{k\in\mathcal{I}_{\sys}}\Ag^{(l,h)}_{q,k}\qquad\text{(Eq. 2)}$",
    "f_ahat": r"\Large $\hat{\Ag}^{(l,h)}_{q,j}=\dfrac{\Ag^{(l,h)}_{q,j}}{\sum_{k\in\mathcal{I}_{\vis}}\Ag^{(l,h)}_{q,k}},\qquad j\in\mathcal{I}_{\vis}$",
    "f_hvis": r"\Large $H_{\vis}^{(l,h)}=\dfrac{1}{|\mathcal{Q}|}\sum_{q\in\mathcal{Q}}\mathrm{Entropy}\big(\hat{\Ag}^{(l,h)}_{q}\big)\qquad\text{(Eq. 3)}$",
    "f_S": r"\Large $S^{(l,h)}=m_{\sys}^{(l,h)}\cdot H_{\vis}^{(l,h)}\qquad\text{(Eq. 4)}$",
    "f_inter": r"\Large $\tilde{\Lg}^{(l,h)}=\begin{cases}\Pi_{\mathrm{dtype}}\big(\Lg^{(l,h)}-\gamma\big), & (l,h)\in H_R\\[2pt] \Lg^{(l,h)}, & \text{otherwise}\end{cases}\qquad\text{(Eq. 5)}$",
    "f_Atilde": r"\Large $\tilde{\Ag}^{(l,h)}=\mathrm{Softmax}\big(\tilde{\Lg}^{(l,h)}\big)$",
    "f_Vt": r"\Large $\mathcal{V}_t=\big\{\,y\in\mathcal{V}\ \big|\ P_{\obs}(y)>\beta\cdot\max_{w}P_{\obs}(w)\,\big\}$",
    "f_dt": r"\Large $d_t=\mathrm{JSD}\Big(P_{\obs}(\cdot\mid\mathcal{V}_t)\ \Big\|\ P_{\dop}(\cdot\mid\mathcal{V}_t)\Big)\qquad\text{(Eq. 6)}$",
    "f_lambda": r"\Large $\lambda_t=\begin{cases}\alpha, & d_t<\tau_{\mathrm{JS}}\\[2pt] d_t, & d_t\ge\tau_{\mathrm{JS}}\end{cases}\qquad\text{(Eq. 7)}$",
    "f_zfinal": r"\Large $\mathbf{z}_{final}=\mathbf{z}_{\obs}+\lambda_t\cdot\mathbf{z}_{\dop},\qquad y_t\sim\mathrm{Softmax}\big(\mathbf{z}_{final}\big)$",
    "f_gate": r"\Large $Y_{\mathrm{final}}\sim\mathrm{Softmax}\big(f_{\mathrm{gate}}(\mathbf{z}_{\obs},\mathbf{z}_{\dop})\big)\qquad\text{(Eq. 1)}$",
    # --- background concepts (theory section of the talk) ----------------------------------------------------
    "f_softmax": r"\Large $\mathrm{Softmax}(\mathbf{z})_i=\dfrac{e^{z_i}}{\sum_j e^{z_j}}$",
    "f_entropy": r"\Large $\mathrm{Entropy}(p)=-\sum_{j} p_j\,\ln p_j,\qquad 0\le \mathrm{Entropy}(p)\le \ln N$",
    "f_jsd": r"\Large $\mathrm{JSD}(P\,\|\,Q)=\tfrac12\mathrm{KL}(P\,\|\,M)+\tfrac12\mathrm{KL}(Q\,\|\,M)$",
    "f_pobs": r"\Large $P_{\obs}(y_t)=P\big(y_t\mid \X,\,y_{<t}\big)$",
    "f_pdo": r"\Large $P_{\dop}(y_t)=P\big(y_t\mid \X,\,y_{<t},\,\mathrm{do}(H_R:=\text{noise})\big)$",
    "f_see": r"\Large $P\big(Y\mid X=x\big)$",
    "f_do": r"\Large $P\big(Y\mid \mathrm{do}(X=x)\big)$",
    # --- what the audit found (ours) -----------------------------------------------------------------------------
    "f_shift": r"\Large $\mathrm{Softmax}\big(\Lg-\gamma\mathbf{1}\big)=\mathrm{Softmax}\big(\Lg\big)\quad\text{khi tính chính xác}$",
    "f_cast": r"\Large $\text{khi tính bằng fp16:}\quad \mathrm{fl}_{16}\big(\Lg-\gamma\big),\qquad \mathrm{ulp}_{16}\big(10^{4}\big)=8$",
    "f_decomp": r"\Large $\underbrace{+5.03}_{\text{Fox}}\ \approx\ \underbrace{2.2}_{\text{two-branch fusion}}\ +\ \underbrace{2.8}_{\text{fp16 rounding}}$",
}


def render(name: str, body: str, out_dir: Path) -> Path:
    with tempfile.TemporaryDirectory() as td:
        tex = Path(td) / f"{name}.tex"
        tex.write_text(PREAMBLE + body + "\n\\end{document}\n", encoding="utf-8")
        # tectonic, not pdflatex: the local TeX Live lacks standalone.cls; tectonic fetches what it needs.
        r = subprocess.run(["tectonic", tex.name], cwd=td, capture_output=True, text=True)
        if r.returncode != 0:
            tail = "\n".join((r.stdout + r.stderr).splitlines()[-25:])
            raise SystemExit(f"{name}: tectonic failed\n{tail}")
        base = Path(td) / name
        subprocess.run(["pdftocairo", "-png", "-r", str(DPI), "-transp", "-singlefile",
                        str(base.with_suffix(".pdf")), str(base)], check=True)
        out = out_dir / f"{name}.png"
        out.write_bytes(base.with_suffix(".png").read_bytes())
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(FORMULAS)
    for n in names:
        p = render(n, FORMULAS[n], OUT)
        print("wrote", p.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
