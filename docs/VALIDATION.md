# Validating the compared methods

Status: **pre-registered**. Written 2026-10-27, before any of these arms has
been run on the real model. The predictions and their readings are fixed
here so that the interpretation cannot be chosen after the numbers arrive.

## Why this document exists

Five of the six compared methods — VCD, ICD, SID, CausalMM, OPERA — were
implemented in this project from each method's own released source. Every
number-bearing line is transcribed verbatim into `fox/reference.py` and the
clean port is asserted bit-identical to it.

That proves **our code == their code**. It does not prove:

* **their code == their paper.** SID's released harness cannot run VCD at
  all; CausalMM's two-counterfactual sampler is dead code; OPERA's
  retrospection half cannot fire on POPE. A faithful port of a file inherits
  whatever the file does, including the parts that do not match the prose.
* **the mechanism is active on the real model.** A contrastive method whose
  negative branch is not actually worse still produces an accuracy number.
  So does one whose rule never changes a decision. Neither is visible in a
  table.

So each method gets arms that would **fail** if it were not doing what it
claims. They are cheap (6.8 h total, one session), they run **before** the
40 h of table rows, and they are in the plan under `target="validation"`.

The vocabulary: a `control` is a validation arm, not a tuning knob and not
an ablation of Fox. `storage.CONTROL_ARMS` lists them; `--control` selects
one; a control aimed at a method that does not understand it raises rather
than being ignored, because a run file named for a control that never
happened is the worst outcome available here.

---

## V1 — Is the negative branch actually worse?

`--control negative_only`, on `vcd`, `icd`, `sid`, `causalmm`.
POPE-adversarial, 3000 questions, seed 42. **1.8 h.**

All four methods rest on one sentence: *build a branch that reads the image
badly, then subtract it.* The arm runs that branch **alone**, with no
contrast — VCD's noised image, ICD's disturbed instruction, SID's CT2S,
CausalMM's counterfactual features — and scores it.

**Prediction: every one scores below the `sampling` baseline (76.72).**

| outcome | reading |
|---|---|
| clearly below baseline | the premise holds; subtracting it is at least coherent |
| at or above baseline | the method is subtracting a branch that is **not** worse. Whatever its gain is, it is not the mechanism the paper describes |
| far below (near chance) | the branch is uninformative rather than wrong, so the contrast is subtracting noise — a different failure, and visible in `diverged_frac` |

None of the four papers reports this number.

---

## V2 — Is the formula right?

`--alpha 0 --decoding greedy`, on `vcd`, `icd`, `sid`, `causalmm`.
POPE-adversarial, `--limit 500`, seed 42. **0.6 h.**

> **Corrected after the first run.** This arm was first specified under
> *sampling*, where identity is not achievable however correct the code is:
> the contrastive path decides on the **beta-masked** logits, which the
> baseline never applies, and the draw is stochastic. Under greedy with
> `mask_greedy` False the decision is `fused`, which at `alpha = 0` is
> `z_obs` exactly, and nothing is random.
>
> The sampling version was not wasted. It scored 76.40 / 77.00 / 77.20 /
> 78.20 against the baseline's 77.00 — the same distribution — while 14–19 %
> of individual answers differed. Same distribution, different draws, which
> is what exposed the defect below.

> **Defect found by this arm.** The per-sample seed was
> `cfg.seed * K + hash(sample_id) % K`, and `hash()` on a `str` is salted
> per interpreter unless `PYTHONHASHSEED` is set. So the same sample got a
> different seed in every process: an identical command did not reproduce
> its own tokens, a job resumed after the session wall continued on a
> different stream, and two arms at "the same seed" never saw the same draw.
> Now `methods.sample_seed`, on `zlib.crc32`. It changes the randomness of
> every FUTURE run; records already written are what they are, and the
> seed-level analysis never required the arms to share a draw, so nothing
> already concluded depends on it. The greedy determinism probe could not
> have caught this — greedy has no draw to vary.

At `cd_alpha = 0` the shared rule

```
diffs = (1 + a) * z_obs - a * z_cd
```

collapses to `z_obs` exactly, so the arm must reproduce the baseline.

**Prediction: token-identical to the archived `sampling` run at seed 42, for
all 500 samples. Not close — identical.**

Exactness is the point. A sign error, a mis-scoped branch, a perturbation
that leaks into the observational row, or a generator consumed in the wrong
order all break identity while leaving the accuracy entirely plausible. 500
samples suffice because one differing token fails it.

| outcome | reading |
|---|---|
| identical | the rule is wired correctly, including which side the coefficient is on |
| differs at all | under greedy there is no randomness left to blame: the coefficient is on the wrong term, the perturbation is reaching row 0, or the decision is not taking `fused` |

---

## V3 — Does SID's selection do any work, and is it pointing the right way?

`--control sid_keep_most` and `--control sid_random`, on `sid`.
POPE-adversarial, 3000, seed 42. **1.8 h.**

CT2S keeps the 100 vision tokens the model attends to **least**. One line
above that call in the released source, `topk(ATTENTION_RANK)` sits
commented out — that is FastV, which keeps the **most**-attended tokens to
save compute. SID inverts it deliberately: the negative branch is meant to
read the image badly on purpose.

**Prediction A (direction): as a negative branch, `keep_most` is a *better*
reader than `keep_least`, so SID-with-`keep_most` should gain less than SID
does.** If `keep_most` matches or beats plain SID, the direction in the code
is not what makes the method work.

**Prediction B (selection): keeping 100 *random* vision tokens is a worse
negative branch than `keep_most` but comparable to `keep_least`.** If
`sid_random` matches plain SID, then attention-based selection does nothing
and CT2S is simply "drop 476 of 576 vision tokens" — the same conclusion
Figure 8's random-head control would force on Fox.

These two together are the only way to tell *the ranking matters* from *the
masking matters*, and SID's paper reports neither.

---

## V4 — Is CausalMM's shuffle load-bearing?

`--control cf_constant` and `--control cf_blind`, on `causalmm`.
POPE-adversarial, `--limit 500`, seed 42. **0.3 h.**

Already established analytically and measured on a real (tiny-width,
correct-geometry) LLaVA: each CLIP attention row is a softmax over 577 keys,
so the matrix sums to 577 and its mean entry is `1/577`. A permutation
cannot change a mean, and neither bilinear resizing nor averaging over heads
does. Measured gain: mean `0.00172`, std `0.00015` — an almost uniform
downscale by ~580x. After the projector's GELU, an input scaled down 580-fold
is near-constant.

* `cf_constant` replaces the shuffled attention with exactly `1/n_keys`.
* `cf_blind` zeroes the negative branch's visual features outright.

**Prediction: all three — `shuffle`, `constant`, `blind` — give the same
answers.** On the tiny model, `negative_only` under `shuffle` and under
`blind` were already token-identical.

| outcome | reading |
|---|---|
| all three agree | the vision counterfactual is a description of something the code does not do. CausalMM is a **language-prior contrast**: arguably faithful to the paper's stated intent (modality-prior-induced hallucination) but not to the mechanism its figures show |
| `shuffle` differs from `constant` | the spread around `1/577` carries signal after all, and the claim above is wrong |
| `blind` differs from the other two | the residual 0.17 % of the image is doing real work |

---

## V5 — Which third of OPERA is working?

`--control opera_unrestricted` and `--control opera_no_penalty`, on `opera`.
POPE-adversarial, greedy, 3000. **2.2 h.**

OPERA is three mechanisms stacked, and the paper names only one:

1. a **beam search** (5 beams), where every other arm here samples;
2. a **hard five-candidate restriction** — each beam can only emit a token in
   its own top 5 by raw logit, where stock beam search takes the best
   `2 * num_beams` over `num_beams * vocab_size`;
3. the **over-trust penalty** — a bonus for attending to the image.

`opera_no_penalty` keeps 1+2, `opera_unrestricted` keeps 1+3. With plain
OPERA that is a full decomposition.

**Prediction: `opera_no_penalty` lands on top of plain OPERA.** The bonus is
added in **logit** space, and on a correct-geometry stand-in its spread
across the five candidates was `3e-4` against a logit spread of `0.1` — 300x
smaller, and it never moved the top candidate. The structural reason is that
the attention row is normalised over all keys and 576 of 586 are image
tokens, so the image share is ≈1 for every candidate and they differ only in
how much the next token attends to the handful of text keys.

| outcome | reading |
|---|---|
| `no_penalty` ≈ `opera` | the over-trust penalty is **inert on POPE**, and OPERA's published POPE number is beam search with a truncated candidate set |
| `no_penalty` < `opera` | the penalty works, and the stand-in's near-uniform attention was the reason it looked inert |
| `unrestricted` ≈ `opera` | the restriction is not what helps |
| both controls below `opera` | all three components contribute, which is the paper's implicit claim |

Every OPERA run records `penalty_spread_mean`, `logit_spread_mean` and
`n_steps_penalty_changed_top`, so the first row of this table can be read
from a single plain run before the controls are even compared.

---

## Results, round 6 session 1 (2026-10-28)

The first pass. 14 arms planned, 12 produced records: both OPERA controls
OOM'd on a T4 (a five-row prefill does not fit beside the weights; fixed by
prefilling one row and fanning the cache).

**V1 holds for all four, and the magnitudes are themselves a finding.**
Baseline 77.17.

| arm | accuracy | vs baseline |
|---|---|---|
| `vcd` negative branch | 76.10 | −1.07 |
| `icd` negative branch | 73.70 | −3.47 |
| `sid` negative branch | 56.43 | **−20.73** |
| `causalmm` negative branch | 51.97 | **−25.20** |

Every negative branch is worse, so the premise all four share survives. But
they are not worse by remotely comparable amounts: VCD's noised image barely
degrades the model, while SID's CT2S and CausalMM's counterfactual put it
near chance for a yes/no task (50 %). Those two are not "a worse reader" so
much as "almost no reader", which is consistent with the 1/577 gain measured
for CausalMM and worth carrying into how their gains are read.

**V2 ran under the wrong protocol** and is re-specified above.

**V4 is not yet interpretable.** `cf_constant` agrees with `shuffle` on
96.6 % of samples and `cf_blind` on 95.2 %. Those look high, but the arms
they must be compared against — two runs of *plain* `causalmm` differing only
in the draw — were not run, and under the old per-process seed the
same-method ceiling was around 81–86 %. The arm needs that ceiling before it
says anything; with `sample_seed` fixed, two plain runs at different seeds
now give it.

**V6 holds.** `diverged_frac` 0.038 (ICD), 0.046 (SID), 0.039 (CausalMM) on
POPE: strictly between 0 and 1, so none of the three is inert, and each
changes about one decision in 25. POPE emits one token, so this is the
floor; CHAIR should be far higher.

## Results, round 7 (2026-11-08) — the gate passes

**16 predictions held, 0 failed.** V5 is still outstanding: OPERA has not
produced a record yet.

**V2 under greedy is exact, as re-specified.** VCD, ICD and SID reproduce
the greedy baseline on all 500 samples, token for token. So the shared rule
is wired correctly in all three, including which side the coefficient sits
on — the thing the sampling version could never have shown.

CausalMM differs on **1 of 500**, and that is the eager-CLIP deviation
rather than the rule. `output_attentions=True` forces the vision tower onto
its eager path, so CausalMM's *clean* branch is not the baseline's clean
branch whatever `alpha` is (§3.13). One flipped decision in 500 puts a
number on a deviation that was previously only a bound: **0.2 % of POPE
decisions**. `check_validation.py` now reads it that way, with a 1 % ceiling
above which it would still be a fault.

**V6 across both benchmarks**, and the prediction that CHAIR would be far
higher than POPE holds:

| arm | POPE | CHAIR |
|---|---|---|
| `vcd` | 0.067 | 0.068 |
| `icd` | 0.038 | 0.027 |
| `sid` | 0.046 | 0.074 |
| `causalmm` | 0.039 | **0.306** |

CausalMM changes almost a third of its CHAIR tokens. That is consistent with
the two things already measured about it — a negative branch that is close
to image-blind, and `epsilon = 0.6`, a far tighter plausibility cutoff than
the 0.1 the others use — and it is the arm to read most carefully when the
CHAIR table arrives.

## Results, round 8/9 (2026-11-09) — V5 settles, V4 is re-specified

**17 predictions held, 0 failed.** Every arm has now run except V4's greedy
repeat, added below.

**V5: the over-trust penalty is inert on POPE, as predicted.** All three
arms land on the same number.

| arm | accuracy | vs plain OPERA |
|---|---|---|
| `opera` | 79.10 | — |
| `opera_no_penalty` | 79.03 | −0.07 |
| `opera_unrestricted` | 79.13 | +0.03 |

A 0.10-point total spread over 3000 questions. Neither of OPERA's two
unnamed components does measurable work **at this length**.

> **Corrected 2026-11-10, and the correction matters.** These three arms ran
> at `max_new_tokens=1`, this project's POPE default. At that length plain
> OPERA scores 79.10 against a greedy baseline of 79.03 — **+0.07**. The
> whole method is inert there, so a decomposition finding all three arms
> equal is a decomposition of nothing, and the sentence that stood here
> ("OPERA's POPE number is beam search") was not supported by it.
>
> At OPERA's own 10-token protocol the same implementation scores **81.13,
> +2.10** over the same baseline. For a beam search the length is not
> cosmetic — it scores whole sequences, so the first token depends on how
> many follow it (`DEVIATIONS.md` §3.13 predicted this; it is now measured).
> That +2.10 is the gain worth attributing, and the two controls are
> re-planned at 10 tokens on 1500 questions (`opera_protocol`, 5.2 h).
>
> What V5 *does* establish stands: at 1 token the penalty is numerically
> incapable of acting, by its own telemetry, and that is the row Fox's
> Table 1 quotes, because Fox re-ran its compared methods in its own
> 1-token harness. So **the OPERA number in Fox's Table 1 is beam search** —
> a claim about one table's cell, not about OPERA.

The telemetry recorded on the plain run says why, and said it before the
controls were compared: the penalty's spread across the five candidates
averages **0.067** against a logit spread of **9.099** — 136x smaller — and
over 3000 questions it moved the top candidate at **one single step**
(`n_steps_penalty_changed_top` mean 0.00033). The prediction was made from a
correct-geometry stand-in that put the ratio at 300x; the real model gives
136x, the same conclusion with a weaker margin.

The structural reason stands: the attention row is a softmax over all keys
and 576 of ~586 are image tokens, so every candidate's image share is ≈1 and
they differ only in how much the next token attends to the handful of text
keys. On POPE that next token is `Yes` or `No` after a one-token budget,
which is the least room any benchmark could give the mechanism.

**V4 was asked under the wrong protocol, the same way V2 was.** Read under
sampling, `cf_constant` agreed with `shuffle` on 96.6 % of 500 answers and
`cf_blind` on 95.2 %, which reads as "the shuffle carries signal after all".
It is not evidence of that. A multinomial draw flips whenever the logits
move at all, however little, so two arms whose distributions coincide still
disagree token by token; the accuracies were 78.40 / 77.80 / 78.00, a
0.6-point spread on n=500 against a ±3.7-point interval — indistinguishable.

So the arm is **re-specified to greedy**, where there is no draw and
"do these three produce the same text" is answerable. Three jobs, 500
samples, 0.42 h: `shuffle`, `cf_constant`, `cf_blind`, all greedy. The plain
arm is re-run because the only greedy `causalmm` on disk is V2's `alpha = 0`
row, which is the *baseline*, not CausalMM.

**Prediction, unchanged: token-identical under greedy.** `check_validation.py`
reads the sampling arms as INFO and decides only on the greedy ones.

## Results, round 10 (2026-11-10) — the plan closes, and V4 fails

**18 predictions held, 1 failed.** Every job in the plan has run.

**V4 under greedy: `cf_constant` holds, `cf_blind` does not.**

| arm | agrees with `shuffle` | accuracy |
|---|---|---|
| `shuffle` | — | 77.80 |
| `cf_constant` | 498/500 (99.6 %) | 77.80 |
| `cf_blind` | 495/500 (99.0 %) | **78.80** |

The first row is the predicted result and it is a clean one: replacing the
shuffled CLIP attention with *exactly* `1/n_keys` changes 2 answers in 500
and moves the score by nothing. A permutation cannot change a mean, the mean
is what survives the 580x downscale, and the measurement now says so on the
real model. CausalMM's vision counterfactual is a **language-prior
contrast**.

The second row is the pre-registered FAIL condition — *"`blind` differs from
the other two → the residual 0.17 % of the image is doing real work"* — and
the 7 disagreements across all three arms say which way it works:

| sample | label | `shuffle` | `cf_constant` | `cf_blind` |
|---|---|---|---|---|
| q0000035 | yes | No | **Yes** | No |
| q0000066 | no | Yes | Yes | **No** |
| q0000070 | no | Yes | Yes | **No** |
| q0000076 | no | Yes | Yes | **No** |
| q0000246 | no | Yes | Yes | **No** |
| q0000366 | no | **No** | Yes | **No** |
| q0000442 | no | Yes | Yes | **No** |

`cf_blind` is correct on 6 of the 7, and on **5 of 5** where it differs from
`shuffle` — every one of them a `no` label where the other two hallucinate a
`Yes`. That is the signature of a *stronger* contrast, not a different one: a
fully image-blind negative branch is the purest possible language prior, so
subtracting it removes more of the prior-driven `Yes` than subtracting a
branch that still carries 0.17 % of the image.

So the reading is not that the 1/n_keys argument is wrong. It is that the
argument is **99 % right and the missing 1 % runs against CausalMM**: the
shuffle leaves just enough image in the negative branch to make the contrast
weaker than the mechanism it is accidentally implementing. The method would
score higher if it did less.

**This is not yet significant and it is not being claimed as such.** Exact
McNemar on the discordant pairs:

| pair | discordant | split | p |
|---|---|---|---|
| `shuffle` vs `cf_blind` | 5 | 5–0 | 0.0625 |
| `cf_constant` vs `cf_blind` | 7 | 6–1 | 0.125 |
| `shuffle` vs `cf_constant` | 2 | 1–1 | 1.0 |

A consistent direction on 5 pairs is what it is. At the same flip rate 3000
samples would give p < 1e-4, so **the three greedy arms are re-planned on the
full split** (2.3 h, resuming from the 500 already written — `limit` is not
part of the run key, so the existing records extend rather than duplicate).
Until that lands, the honest statement is: `cf_constant` confirms the
permutation argument, and `cf_blind` suggests the residual hurts CausalMM.

**OPERA's own protocol ran.** `opera_protocol` — 10 tokens, OPERA's
`pope_eval.py` length rather than this project's 1-token POPE default — had
OOM'd on its first sample. The cause was that `opera_generate` was never
decorated `@torch.inference_mode()`, so each of the six forwards per step
retained an autograd graph pinning the KV buffers it had read; at 1 token
that is one step and it fitted, at 10 it did not (`DEVIATIONS.md` §3.13).
With the guard it ran 3000/3000 in 5.2 h at 6.2 s/sample. Grad mode changes
what is retained, not what is computed, so the 1-token records behind V5 are
unaffected.

## Results, round 11/12 (2026-11-10) — both open arms close

**18 predictions held, 1 failed.** The gate now decides V4 and V5 by **exact
McNemar on the discordant pairs** rather than by an agreement threshold. The
threshold was picked by eye at n=500 and had no sampling distribution behind
it; at n=3000 it would have called a 12-pair 9–3 split and a 46-pair 36–10
split by the same rule. Every arm here answers the same questions, so the
pairing removes question difficulty — which is most of the variance — and
settles a 0.87-point difference that an unpaired ±1.5-point interval on 3000
samples would have called noise.

### V4 at full scale: `constant` holds, `blind` fails, and the direction held

Greedy, 3000 questions, paired on identical samples:

| pair | agree | informative pairs | split | p |
|---|---|---|---|---|
| `shuffle` vs `cf_constant` | 2988/3000 (99.6 %) | 12 | 9–3 | **0.146** |
| `shuffle` vs `cf_blind` | 2954/3000 (98.5 %) | 46 | 10–36 | **1.6e-4** |
| `cf_constant` vs `cf_blind` | 2942/3000 (98.1 %) | 58 | 13–45 | **3.0e-5** |

Accuracy: `shuffle` 76.67, `cf_constant` 76.47, `cf_blind` **77.53**.

`cf_constant` is the predicted result and now has the sample size to say so:
replacing the shuffled CLIP attention with *exactly* `1/n_keys` is
indistinguishable from shuffling it. A permutation cannot change a mean, the
mean is what survives the ~580x downscale, and CausalMM's vision
counterfactual is a **language-prior contrast**.

`cf_blind` is the one failed prediction in the suite, and the 500-sample
signal that flagged it (5–0, p=0.0625) held exactly: 36–10 at p=1.6e-4. A
fully image-blind negative branch is the purest language prior, so
subtracting it removes more of the prior-driven `Yes` than subtracting a
branch that still carries 0.17 % of the image. **CausalMM would score higher
if it did less.** The 1/n_keys argument is 99 % right and the missing 1 %
runs against the method.

One number worth carrying into Table 1: greedy `causalmm` scores 76.67
against a greedy baseline of **79.03**. Under sampling it gains (+1.13); under
greedy it *loses* 2.36. The gain depends on the plausibility mask and the
stochastic draw, not on the contrast.

### V5 at the length where OPERA works: beam search, confirmed

The 1-token block is kept because it is the length Fox re-ran its compared
methods at, so it is what Fox's Table 1 cell contains. The verdict comes from
the 10-token block, 1500 questions, paired:

| | accuracy | vs baseline | agrees with `opera` | informative pairs | p |
|---|---|---|---|---|---|
| `opera` | 81.47 | +2.33 | — | — | — |
| `opera_no_penalty` | **81.47** | +2.33 | 1496/1500 | 2 (1–1) | 1.0 |
| `opera_unrestricted` | **81.47** | +2.33 | 1474/1500 | 24 (12–12) | 1.0 |

Three arms, one number. **OPERA's POPE gain is beam search.** Neither the
over-trust penalty nor the five-candidate restriction contributes anything
measurable, at the length where the method actually gains +2.33.

This is the conclusion the 1-token decomposition reached without being
entitled to it, and the correction was worth making: the evidence for it did
not exist until this arm ran. At 1 token OPERA gains +0.07 over the baseline,
so all three arms agreeing was a fact about a regime where nothing happens.

The telemetry also sharpens the mechanism, and the sharpened version is not
"inert":

| | 1 token | 10 tokens |
|---|---|---|
| penalty spread across the 5 candidates | 0.067 | 0.082 |
| raw logit spread | 9.099 | 7.889 |
| ratio | 136x | **96x** |
| steps where the penalty moved the top candidate | 0.00033/sample | **0.0913/sample** |

At 10 tokens the penalty *does* act — it changes the top candidate in about
0.9 % of steps, roughly 274 times over 3000 questions. It is not numerically
incapable of acting, as the 1-token run suggested. It is **behaviourally**
inert: of those 274 interventions, 4 reach the final answer and they split
1–1. The penalty reorders candidates the beam would have recovered from
anyway.

`opera_unrestricted` is the same story more visibly: 26 of 1500 answers
differ, 12–12. The restriction changes *which* tokens come out without
changing whether they are right.

## Results, round 13 (2026-11-12) — the diagnosis, measured directly

**These were not pre-registered.** V1–V6 ask whether *our* implementations are
the methods their papers describe. This round asks a different question — do
the paper's own published diagnostic numbers reproduce — so there is no arm to
predict and nothing to score against the gate. The gate stood at **18 held, 1
failed** when this round ran; r14 below moves it to **19 held, 2 failed**. Read what follows as measurement, not as confirmation: the analysis
was written before the run (`scripts/analyse_diagnostics.py`, committed in
`a48c207`), but the quantities below were not bet on in advance.

One forward pass per sample, no generation, 3000 POPE-adversarial questions,
greedy, 32 layers × 32 heads, 459 hallucinated (15.3 %). Labels join from the
archived greedy baseline on `sample_id`; a hallucination is a false **yes**
only (§`load_labels`). Reproduce the whole section with:

```bash
python scripts/analyse_diagnostics.py
```

### Eq. 13 publishes a real signal through a denominator whose sign is free

| | tail = 1 | tail = 32 |
|---|---|---|
| **Eq. 13 exactly as written** | **0.1310** | **0.6568** |
| paper | 0.8226 | 0.7626 |
| its denominator, Σ ΔAUC | **−2.8821** | +0.7769 |
| the magnitude it aggregates, Σ\|ΔAUC\| | 74.5528 | 24.6462 |
| so the denominator is a residual of | **3.9 %** | 3.2 % |
| heads with ΔAUC > 0 | 504/1024 | 550/1024 |
| dividing by Σ\|ΔAUC\| instead | **0.8690** | 0.6568 |
| held out (weights fitted on the other half) | **0.8735** | 0.6645 |

Eq. 13 is `s_n = Σ m_sys(n)·ΔAUC / Σ ΔAUC`. The denominator is one global
scalar, so a negative one does not distort the ranking — it **reverses** it,
and the AUC comes out at exactly `1 − AUC`. That is the whole of the
0.1310: 1 − 0.1310 = 0.8690, which is what the sign-safe denominator gives.

The sign is not a property of the mechanism. It is the residual of 1024
near-cancelling terms — 504 up, 520 down, mean ΔAUC = −0.0028 — and it comes
to under 4 % of the magnitude being summed, in both windows. Nothing in the
construction holds it positive. The paper reports 0.8226 and 0.7626, both
above 0.5, which means its residual landed positive twice; ours landed
negative at tail = 1 and positive at tail = 32, from the same 1024 heads.

**The signal itself is real, and stronger than the paper claims.** Fix the
denominator and tail = 1 gives 0.8690 in sample and **0.8735 held out** — the
weights generalise, so this is not the 1024 free parameters fitting 459
positives. Both windows also keep the paper's ordering (tail = 1 above
tail = 32) and its reading that instantaneous decision steps separate better.

So this is not a failure to reproduce. It is a reproduction of the effect
plus a defect in the scalar that reports it, and the defect is invisible as
long as the residual happens to come out positive.

### What the probe reads is *which* heads, not *how much* — and the direction is backwards

Two controls settle what is doing the work.

| | tail = 1 | tail = 32 |
|---|---|---|
| unweighted mean `m_sys`, no Eq. 12 weights at all | **0.4626** | 0.4924 |
| best single head | 0.1964 (L27H16) | 0.6241 (L27H27) |

Averaging `m_sys` over all 1024 heads predicts hallucination **at chance**.
Every bit of the 0.87 comes from the per-head ΔAUC weights. The paper's
Figure 13 caption is explicit about the direction — *"a higher score indicates
stronger reliance on system/prefix tokens"*, hallucination positive — so the
claim is that hallucinating samples put **more** mass on the system prompt.
Per layer, heads averaged within the layer:

| | |
|---|---|
| layers where hallucination **raises** `m_sys` | **11 of 32** (L0, 3, 5, 6, 9, 14, 16, 17, 29, 30, 31) |
| the five strongest layer signals | L23 **0.237** · L22 **0.299** · L26 **0.341** · L21 **0.343** · L13 **0.370** |

All five run the other way: where the signal is strongest, hallucination comes
with **less** system attention, not more. The one strong same-direction layer
is L30 (0.727). This is also why Σ ΔAUC came out negative at tail = 1 — the
negative sign is not bad luck, it is the dominant direction showing up in the
sum.

What survives is weaker and differently shaped than the paper's claim: the
*pattern* of which heads attend to the system prompt is a strong hallucination
probe (held out 0.87), while the *magnitude* of system attention is
uninformative, and in the mid-to-late layers it moves opposite to the
"pathological shortcut" story. A probe that reads a 1024-dimensional
fingerprint is not evidence of a causal shortcut; it is evidence that
hallucinating and faithful forwards are differently shaped.

`H_vis` is the half of the premise that does hold: hallucination **raises**
visual-attention entropy in **24 of 32** layers, peaking at L23 (+0.1077).
Diffuse visual attention does go with hallucination. It is just weak — the
largest per-layer effect is 0.11 of AUC.

### Figure 7's rule does not select the window the code ships

Mean |AUC − 0.5| over a window is what the rule maximises. At the released
window's own width of 14 layers:

| window | `H_vis` | `m_sys` |
|---|---|---|
| released code, L2–15 | 0.0305 | 0.0458 |
| appendix manual, L2–13 | 0.0283 | 0.0402 |
| **best 14-layer window** | **0.0571** (L11–24) | **0.1075** (L13–26) |
| every layer, L0–31 | 0.0373 | 0.0762 |

The shipped window scores **below the all-layer average on both statistics**,
and 1.9×/2.3× below the best window of equal width. The rule is stated as
keeping *"the contiguous early-to-mid window above the selection threshold"*,
and no threshold is given; at half of the peak the contiguous runs are
{12, 13}, {15, 16}, {21–24}, {26}, {30}. There is no early-to-mid run to
keep — the signal is **mid-to-late**, and the earliest qualifying run starts
at L12.

This closes a loop. Fox intervenes on `S = m_sys · H_vis` over L2–15, and
all three of those choices now have a measurement against them: `m_sys`
points the wrong way where it is strongest, `H_vis` points the right way but
weakly, and L2–15 is a below-average window by the paper's own criterion.
Three independent reasons the intervention should not work as described — and
V2 already showed it works by something else entirely, the fp16 logit cast.

### Table 13 reports an undefined quantity, and its one reproducible number is the uninformative one

| | measured | paper |
|---|---|---|
| `m_vis` | 0.1057 | ≈ 0.57 |
| `m_txt` | 0.1602 | ≈ 0.62 |
| `m_sys` | **0.7341** | ≈ 0.82 |
| sum | **1.0000** | **2.01** |

Eq. 11 defines `m_sys,tail` as attention mass on `I_sys = [0, s_img)`, bounded
in [0, 1]. The three spans partition the keys, so the three masses sum to one —
asserted in `tests/test_diagnose.py`, and measured at 1.0000 here. The
paper's three sum to 2.01, so **they are not the masses Eq. 11 defines**, and
the paper gives no other definition. Earlier drafts of ours called Table 13
arithmetically impossible; that was too strong. The right statement is that
the table reports a quantity it never defines under symbols defined elsewhere
to mean something else.

The caption offers a hint: *"the tail ROC-AUC treats system-token responses as
the positive class"*. That AUC separates **token groups**, not hallucinated
from faithful samples — can `m` tell a system token from a visual or text one.
We reproduce it exactly:

| | |
|---|---|
| sample level, heads averaged — paper's 1.00 | **1.0000** (min `m_sys` 0.7113 vs max of the other two 0.1731) |
| per (sample, layer, head) | 0.9381 |

So Table 13's one number we reproduce to the digit is the one that says
**nothing about hallucination**. It is near-tautological once `m_sys` is the
largest of three means, and the surrounding text — *"has the largest mean
score and is perfectly separated in the reported tail diagnostic, supporting
its role as the dominant prior source"* — invites it to be read as diagnostic
power. The qualitative claim it is offered for does hold, and strongly: 73 %
of attention mass sits on the system prefix.

### Figure 8, scored from the archive: the diagnosis is worth 0.49 of 5.03 points

Also not pre-registered, and worse than that — **this one was sitting in the
archive unscored.** `fox random_heads` ran ten POPE seeds and three CHAIR seeds
back in r6; `plan list` counted them under `controls`, every zip carried them,
and no document in this repo mentioned them until now. `select_heads(select=
"random")` and `mode="random_heads"` have been implemented the whole time, and
a stale comment in `plan.py` still said Figure 8 "needs a random-head
selection mode".

Figure 8 is the paper's own validation that the diagnosis does something:
*"the performance gains of Fox over a random-intervention baseline across
different intervention ratios K … consistently validate that targeting
specific risky mediators is superior to stochastic head suppression."*

At the released K (ratio 0.35 → 11 of 32 heads), POPE-adversarial, sampling,
ten seeds, paired:

| arm | accuracy | vs baseline | vs `fox` (90% CI) | TOST p (±0.5) |
|---|---|---|---|---|
| `fox` | 81.75 | **+5.03** | — | — |
| `fox random_heads` | 81.27 | **+4.54** | **−0.490** [−0.816, −0.164] | 0.478 |
| `fox off` (no intervention) | 78.92 | +2.21 | −2.827 [−3.044, −2.610] | 1.000 |
| `sampling` baseline | 76.72 | — | −5.033 | — |

**The paper's direction holds and its magnitude does not matter.** Replacing
the entire causal diagnosis with `torch.randperm` costs **0.49 of 5.03
points** — the selection is worth 10 % of the arm's gain, and 90 % survives
choosing the heads at random. The gap is distinguishable from zero (the
interval excludes it), so Figure 8 is not *wrong*; it is a true statement
about a 0.49-point effect, plotted as a validation of the causal story that
the other 4.54 points are attributed to.

That 4.54 is accounted for elsewhere in this document: `fox off` gives +2.21
from fusion alone, and `fox ulp_control` — rounding and nothing else — is
**equivalent to `fox`** at ±0.38. So the intervention's ~2.8 points are the
fp16 requantisation, and requantisation does not care which heads it is
applied to.

**On CHAIR, random heads are better, and closer to the paper.** Three matched
seeds:

| | `fox` | `fox random_heads` | paper |
|---|---|---|---|
| CHAIR_S | 48.47 | **42.27** | 46.40 |
| CHAIR_I | 13.89 | **12.11** | 12.90 |
| recall | 75.79 | **76.11** | — |
| correct objects | 1182 | 1187 | — |
| mentions | 3820 | 3790 | — |
| mean words | 96.3 | 94.6 | — |

Paired difference −6.20 CHAIR_S [−11.47, −0.93] in random's favour. This
project's own pitfall applies here and clears it: CHAIR_S falls while
**recall does not** (76.11 vs 75.79), correct objects are flat (1187 vs 1182),
and captions are the same length (94.6 vs 96.3 words). That is the opposite of
`vcd_fox_fusion`, which the report flags for buying CHAIR_S with recall
(66.35 against 76.09). Random head selection hallucinates less while naming
just as much.

So on the benchmark the paper leads with, stochastic head suppression is not
merely as good as the diagnosis — it **reproduces the paper's own reported
CHAIR numbers more closely than the diagnosis does** (42.27/12.11 against the
paper's 46.40/12.90, where our diagnosed run gives 48.47/13.89).

Two caveats, both real. The CHAIR arm has three seeds, so its interval is
wide. And the CHAIR image set is the unrecoverable part of this reproduction
(§3.8, 5.20 points of draw-to-draw drift), so the comparison **to the paper**
is weak — but the comparison between our two arms is on identical images and
identical seeds, and that is the one carrying the claim.

What is not yet answered is the axis Figure 8 actually sweeps. The paper plots
Δ against K, and this is one K. V7 below runs the sweep.

### Cost

Measured 2119.1 s for 3000 samples = **0.71 s/sample**, against the 1.2 s
estimate in `COST_S`. The estimate reasoned that eager attention's
`[1, 32, Q, Q]` fp32 materialisation would roughly double the 0.55 s SDPA
prefill; it adds 28 %, because at Q ≈ 620 the quadratic term is still small
next to the projections and the MLP. 1.7× high, in the safe direction — but
this is the second hand-reasoned multiplier in that table to be wrong by more
than half, after `BEAM_COST_S` at 2.2×. `COST_S` now carries the measurement.

## Results, round 13 addendum — Figures 12 and 14 re-measured, Figure 15 not measurable yet

No new run. The same 3000 per-head records behind Figures 3, 13 and 7, read
two more ways with `scripts/analyse_figures_12_14.py` (numbers and plots in
`results/reports/figures_12_14_r13.{json,md}`, `figure12_r13.png`,
`figure14_r13.png`; the raw 234 MB stays in the r13 zip). **Not
pre-registered**, like the rest of r13: measurement, not a bet.

### How the samples were chosen (the paper does not say)

The paper compares "1,000 Faithful and 1,000 Hallucinated" samples and never
says how they were drawn. POPE-adversarial has 3000 questions and the greedy
baseline answers **459** of them *yes* about an absent object, so 1000
hallucinated samples do not exist here (DEVIATIONS 3.24). Used instead:
hallucinated = all 459 false positives (the labelling of Results r13);
faithful = pools reported side by side: `all_rest` (2541, what Fig. 3 used),
`correct` (2372, TP + TN) and two matched controls, `tn` (1041, right "no":
same ground truth as every hallucination, different *answer*) and `tp` (1331,
right "yes": same *answer*, different truth). AUC is invariant to class
balance; balanced 459 vs 459 draws (200) are reported and agree to the third
decimal. Labels come from the same greedy file `analyse_diagnostics.py` uses;
the 529-FP variant (`...greedy-657138b5`) was run as a sensitivity check and
moves no verdict (AUCs change by at most 0.018).

The matched controls matter because every hallucination is "said yes", and the
statistics are read at the very query that produces the answer. Anything that
predicts "about to say yes" will look like a hallucination detector against
`tn`. Against `tp` it cannot.

One more difference to say plainly: here `tail = 32` is the last 32 *prompt*
tokens of one prefill (the question and `ASSISTANT:`), `tail = 1` is the
answer-deciding query. The paper's tail-32 is over "recent post-image text
queries" of its Text-Tail query set, which this project cannot reconstruct.

### Figure 12 - m_V, mean over all layers and heads

| tail | faithful pool | mean F | mean H | H - F | sd F / sd H | Cohen d | AUC, H positive [95 % CI] | KS D (p) | overlap |
|---|---|---|---|---|---|---|---|---|---|
| 32 | all_rest | 0.2264 | 0.2268 | +0.0005 | 0.0099 / 0.0097 | +0.05 | 0.503 [0.477, 0.531] | 0.047 (0.34) | 0.91 |
| 32 | tn | 0.2246 | 0.2268 | +0.0023 | 0.0099 / 0.0097 | +0.23 | 0.555 | 0.093 (0.008) | 0.87 |
| 32 | tp | 0.2278 | 0.2268 | -0.0010 | 0.0097 / 0.0097 | -0.10 | 0.463 | 0.075 (0.04) | 0.89 |
| 1 | all_rest | 0.1053 | 0.1076 | +0.0022 | 0.0069 / 0.0066 | +0.32 | 0.592 [0.562, 0.617] | 0.139 (5e-7) | 0.84 |
| 1 | tn | 0.1032 | 0.1076 | +0.0043 | 0.0066 / 0.0066 | +0.65 | 0.679 | 0.260 (2e-19) | 0.74 |
| 1 | tp | 0.1070 | 0.1076 | +0.0006 | 0.0067 / 0.0066 | +0.09 | 0.526 [0.498, 0.555] | 0.055 (0.25) | 0.90 |

(Paper, tail 32: 0.1653 +- 0.0086 vs 0.1666 +- 0.0072, +0.0013; tail 1: 0.1049
+- 0.0071 vs 0.1067 +- 0.0063, +0.0018.)

- **The tail-1 numbers land on the paper's**: mean 0.1053 against 0.1049, sd
  0.0069 against 0.0071, difference +0.0022 against +0.0018. That agreement
  at three digits is the strongest cross-check in this section that the
  statistic is the same one.
- **Tail 32 does not**: 0.226 against 0.165. Cannot tell why (see the window
  note above); the *relationship* between the two groups is what the figure
  is about, and that is the same.
- **The two groups overlap; hallucinated samples do not have less visual
  mass.** Overlap 0.84-0.91 and AUC 0.50 (tail 32), 0.59 (tail 1). If anything
  hallucinated samples have slightly *more*, as in the paper's own printed
  differences.
- **"Not statistically significant" does not reproduce at tail 1**: KS
  p = 5e-7 at n = 459 vs 2541. But the effect is d = 0.32, and the paper's own
  +0.0018 on sd 0.0066 is d of about 0.27, which is also significant at
  n = 1000; the claim is about size, not significance, and the size is small.
  **And it is the answer, not the hallucination:** against right-"yes" answers
  (`tp`) the AUC is 0.526 (CI includes 0.5) and KS p = 0.25; against right-"no"
  answers it is 0.68. The small tail-1 shift is "model is about to say yes".

### Figure 14 - S = m_sys * H_vis at tail 1, Top-K projection (Eq. 18, 19)

Per-head z-score from dataset statistics, dAUC with hallucination positive,
Top-K by |dAUC|, `s_n = sum z * dAUC / sum |dAUC|`. The denominator is an
absolute sum, so Eq. 19 does not have the sign problem Eq. 13 had (Results
r13 above).

| K | in-sample AUC | held-out AUC (10 random half-splits) |
|---|---|---|
| 1 | 0.7836 | 0.7815 +- 0.008 |
| 4 | 0.8452 | 0.8417 +- 0.008 |
| 8 | 0.8474 | 0.8461 +- 0.006 |
| 16 | 0.8590 | 0.8549 +- 0.005 |
| **32** | **0.8681** | **0.8657 +- 0.006** |
| 64 | 0.8728 | 0.8660 +- 0.008 |
| 128 | 0.8654 | 0.8612 +- 0.010 |
| 256 | 0.8438 | 0.8360 +- 0.019 |
| 512 | 0.8213 | 0.8083 +- 0.030 |
| 1024 (all) | 0.8034 | 0.7918 +- 0.040 |

- Top-32 **AP 0.477** in-sample, **0.471** held out, against a chance level
  (= prevalence) of 0.153: 3.1x chance. The PR curve starts near precision
  0.6 and falls steadily. The paper prints no AP, so there is nothing numeric
  to compare with.
- Selection is in-sample (1024 candidates, 459 positives): shuffling the
  labels and re-picking the Top-32 gives AUC **0.578 on average, 0.598 at
  most**, so about 0.08 of a naive in-sample AUC is selection. The held-out
  figure removes that and stays at 0.866, so the signal is real.
- The Top-32 heads carry 13.6 % of sum|dAUC| over 1024 heads (3.1 % if
  uniform). They sit in layers 11-31; only 5 of the 32 are inside the released
  window L2-15, none in L2-10. **18 of 32 have dAUC < 0**: in those heads
  hallucination *lowers* S. This extends r13's finding for `m_sys` to the
  joint score.
- Matched controls (held-out Top-32 AUC): vs right-"yes" `tp` **0.878** (AP
  0.660, prevalence 0.256); vs right-"no" `tn` **0.987** (AP 0.971). The second
  is mostly the probe reading the answer; the first is not, and is as high as
  the all-sample figure.

### Figure 15 - cannot be measured from this data

`fox_diagnose` runs **one un-intervened pass** (`enabled=False`) and stores
four scalars per head per layer (`m_sys, m_vis, m_txt, H_vis`, tails 1 and 32)
- **not the visual map** (the 576 attention weights over the image tokens).
What Figure 15 needs and r13 lacks:

1. the same prompt run **with** the intervention, capturing statistics of the
   probabilities that were actually used (post-edit, rounding included);
2. the **visual map** per head, before and after, not just its entropy;
3. which heads the edit picked (the intervention's `head_mask`).

Implemented, **not run**: `fox_diagnose_paired` in `src/foxrepro/fox/attention.py`
(plus a read-only capture hook gated by `FOX.capture_layers`, empty by default,
checked bit-identical on the intervened forward) does both passes and returns
head mask, score, `m_sys/m_vis/m_txt/H_vis` and the map per head, before and
after, at the last prefill query. For POPE the answer is one token, so that
query *is* the decision-critical step. Tests (tiny model only, in
`tests/test_diagnose.py`) pin the mechanics. **No bench method or job
registers it**, because registering one edits `plan.py` and the Kaggle
manifest, which this change does not touch. The GPU run it would need: a
`diagnose_paired` method wrapping it, about 20-50 POPE samples (hallucinated
and faithful, chosen by high-S heads), 2 prefills each, a few minutes on one
T4, roughly 0.4 MB of JSON per sample at 5 decimals for the 14 released layers
(an estimate, not measured).

Two things follow from the code with no run at all (tested on the tiny model):
under `as_implemented` the edit subtracts `gamma` from **every** key, which the
softmax cancels exactly; only fp16 rounding of logits near 1e4 survives (the
project's earlier finding). Under `as_described` it subtracts from the image
keys only, which lowers visual mass but leaves the distribution renormalised
over the span, hence **`H_vis` unchanged**. So Figure 15's "lower visual
entropy and a more concentrated set of visual peaks" cannot come from the
described edit, and from the released one only through rounding. This is a
prediction to check with the paired run, not a result.

### Verdicts

| paper claim | verdict |
|---|---|
| Fig. 12: m_V of faithful and hallucinated samples largely overlap (tail 32 and tail 1) | **reproduces** (overlap 0.84-0.91, AUC 0.50 / 0.59) |
| Fig. 12: hallucination is not a global *reduction* of visual attention | **reproduces**: H has slightly more mass, +0.0022 (paper +0.0018) |
| Fig. 12: the difference is not statistically significant | **contradicts** at tail 1 (KS p = 5e-7), though it is small (d = 0.32) and vanishes at matched answer (AUC 0.526 vs `tp`) |
| Fig. 12 absolute values | tail 1 **reproduces** (0.1053 vs 0.1049); tail 32 **does not** (0.226 vs 0.165), cause not determinable |
| Fig. 14: Top-32 projection of S gives a strong sample-level probe (0.8180) | **reproduces**, higher: 0.868 in-sample, 0.866 held out |
| Fig. 14: the signal is sparse and saturates quickly in K | **reproduces**: K = 4 already 0.845 (97 % of the 0.873 peak at K = 64), K = 1 alone 0.78 |
| Fig. 14: using all heads (0.7852) is worse than Top-32 | **reproduces** with dAUC weights (0.803 < 0.868) and goes further: it falls monotonically past K = 64; the unweighted mean of all heads is at chance (0.522) |
| Fig. 14: high joint risk marks the heads where the shortcut acts | **contradicts for most of the top heads**: 18 of 32 have hallucination *lower* S |
| Fig. 14(a) precision-recall curve | **cannot tell** (no number in the paper); ours: AP 0.477 vs 0.153 chance |
| Fig. 15: after the edit, system lock-on drops, `H_vis` drops, visual peaks sharpen | **cannot tell**: needs the paired run; the analysis above predicts no `H_vis` drop from the described edit |

**What this does not show.** Nothing here concerns whether the *intervention*
helps; Figure 12 is an observational comparison and the paper's "formal
refutation" of the intensity account is an inference from it. The 459/1000
shortfall and the single-prefill `tail = 32` mean these are the paper's
analyses on a different sample, not on its sample.

## V6 — Does each rule change any decision? (no extra run)

Recorded on **every** paired run: `n_diverged` and `diverged_frac`, the
fraction of generated tokens where the contrastive rule's argmax differs
from the observational branch's.

**Prediction: strictly between 0 and 1, and higher on CHAIR than on POPE**
(one token versus ~120 gives the rule far more chances to disagree).

| outcome | reading |
|---|---|
| ≈ 0 | the method is inert — it produced a number without ever changing a decision. No accuracy figure would reveal this |
| ≈ 1 | the negative branch is uninformative and the rule is overriding the model rather than correcting it |

SID additionally records `sid_n_kept` per step, and CausalMM records
`cf_gain_mean` / `cf_gain_std`, so a run whose mechanism silently degraded
mid-way is visible in the record rather than only in the score.

---

## V7 — Does the diagnosis matter more when fewer heads are edited?

`--mode random_heads` against the default `as_implemented`, at
`k ∈ {0.10, 0.20, 0.45}`, POPE-adversarial, sampling, seeds 42/43/44, full
3000. The released `k = 0.35` already has ten seeds of each (Figure 8 above).
**16.2 h.**

This is the axis Figure 8 sweeps, and the one reading that could still rescue
the paper's account. At `k = 0.35` the diagnosis is worth 0.49 of 5.03 points
— but 11 of 32 heads is a third of them, and with a third of the heads edited
*any* selection catches some high-score heads by chance. `k = 0.10` edits
**3 heads**, where picking the right three should matter most if the ranking
means anything. `k = 0.45` is the ratio the **paper** states, versus the 0.35
the code ships.

**Prediction: the gap stays under 1 accuracy point at every K, and does not
grow as K shrinks.** Concretely: `|Δ(random − diagnosed)| < 1.0` at all three
ratios, with no monotone increase toward small K.

The reasoning is V2's result, not a guess. The intervention's ~2.8 points are
an fp16 requantisation of the attention logits (`ulp_control` ≡ `fox` at
±0.38, `ld=fp32` kills the effect entirely). Requantisation is indifferent to
*which* logits it rounds, so the arm's size should track **how many** heads
are edited, not which — falling for both arms together as K falls, while the
gap between them stays small.

| outcome | reading |
|---|---|
| gap < 1 pt at every K, flat | Figure 8 plots a real but small effect as validation of a causal story that the rest of the gain does not support. The requantisation account survives its sharpest test |
| gap > 2 pts at `k = 0.10` | **the prediction fails and the diagnosis is doing real work** that `k = 0.35` masked by editing enough heads to make selection nearly irrelevant. The requantisation account would then be incomplete, not wrong — it would explain the magnitude but not the localisation |
| both arms collapse to `fox off` at `k = 0.10` | the effect is purely the *number* of heads, and even 3-head requantisation is too little to move POPE. Consistent with the prediction and a cleaner demonstration of it |

Three seeds resolves a gap of roughly 1.0 point here, which is the resolution
the question needs — whether the gap is small or large, not its third digit.
`k = 0.35` carries ten seeds for the precise estimate.

---

## V8 — Does the intervention window matter at all?

`--intervention-layers` at `11-24` and `13-26` against the shipped `2-15`,
POPE-adversarial, sampling, seeds 42/43/44. **5.4 h.**

r13 measured the per-layer diagnostic strength the paper's own automatic rule
is defined on, and the shipped window loses on it: mean |AUC − 0.5| over
L2–15 is 0.0305 for `H_vis` and 0.0458 for `m_sys`, against all-layer averages
of 0.0373 and 0.0762. The best 14-layer windows — same width, so the budget
matches — are **L11–24** for `H_vis` (0.0571) and **L13–26** for `m_sys`
(0.1075). Table 15 already showed the paper's stated `2-13` is equivalent to
the code's `2-15` (±0.42), but both of those are inside the same weak region;
this asks the question against the region r13 says the signal is actually in.

**Prediction: both measured windows are equivalent to `2-15` at ±0.5.**

Same reasoning as V7: 14 layers of requantisation is 14 layers of
requantisation wherever they sit.

| outcome | reading |
|---|---|
| equivalent | the window is not load-bearing, and the paper's automatic rule selects a window whose choice does not matter. Three of three components of `S = m_sys · H_vis` over L2–15 then have a measurement against them |
| `11-24` or `13-26` **beats** `2-15` by > 0.5 | **the prediction fails, and constructively.** The diagnosis would be localising something real, and the released code would be shipping the wrong window — the paper's method would work *better* than the paper's implementation. That is a finding worth more than a confirmation |
| the measured windows are **worse** | layer position matters and the diagnosis points the wrong way, which would be the first evidence that the window choice is load-bearing *against* the paper |

This is the one prediction in the suite whose failure would partly rescue the
paper, which is the reason to run it.

---

## Results, round 14 (2026-11-12) — V7 holds where it was sharpest, V8 fails

**Both were pre-registered**, in `2e683d6`, before the jobs existed. V7's
prediction **splits** — the clause that carried the argument holds, the
numeric bound does not — and V8's **fails outright**. The gate moves to
**19 held, 2 failed**: V7 counts as held on its falsifier and V8 as failed,
which is the honest reading of a document whose whole point is that a
prediction written afterwards is worth nothing.

24 jobs, 3 sessions, 3 Kaggle accounts, all green. POPE-adversarial,
sampling, seeds 42/43/44, full 3000 each, paired bootstrap at 90 % over
9000 (seed, sample) pairs. Anchors on the same three seeds: `sampling`
76.72, `fox off` 78.97, `fox` (shipped L2–15) 81.56.

### V7 — the prediction splits, and the half that mattered holds

| K | heads edited | diagnosed | random | gap [90 %] |
|---|---|---|---|---|
| 0.10 | 3 | 79.40 | 79.14 | **+0.26 [−0.20, +0.71]**, p = 0.37 |
| 0.20 | 6 | 81.16 | 79.79 | +1.37 [+0.91, +1.80] |
| 0.45 | 14 | 82.28 | 81.49 | +0.79 [+0.36, +1.22] |

The prediction had two clauses. "Gap < 1 point at every K" **fails** at
`k = 0.20` on the point estimate (1.37, though its interval still contains
1.0). "Does not grow as K shrinks" **holds, decisively**: at `k = 0.10` —
three heads, where picking the right three should matter most — the gap is
**indistinguishable from zero**. The pre-registered falsifier was a gap above
2 points there; the measurement is 0.26.

What the arms do over the baseline is the clearer statement:

| K | diagnosed over baseline | random over baseline |
|---|---|---|
| 0.10 | +2.68 | +2.42 |
| 0.20 | +4.43 | +3.07 |
| 0.45 | +5.56 | +4.77 |

Both arms grow with K, and **random heads at `k = 0.45` (+4.77) beat
diagnosed heads at `k = 0.20` (+4.43)**. The effect is bought by *how many*
heads are edited, not by which — editing more of them at random buys back
everything the ranking provides, and more. That is V2's requantisation
account making a quantitative prediction and the sweep confirming it.

### V8 — the prediction fails, and the failure is the finding

| window | width | accuracy | vs L2–15 | vs `fox off` |
|---|---|---|---|---|
| **L2–15** (shipped) | 14 | 81.56 | — | **+2.59 [+2.09, +3.09]** |
| L11–24 (best for `H_vis`) | 14 | 78.49 | **−3.07 [−3.59, −2.54]** | −0.48 [−0.91, −0.06] |
| L13–26 (best for `m_sys`) | 14 | 79.31 | **−2.24 [−2.73, −1.77]** | +0.34 [−0.07, +0.77] |

Predicted equivalence at ±0.5. The measured gaps are 4× to 6× that, and both
in the worse direction. **The intervention window is load-bearing, and
"14 layers of requantisation is 14 layers of requantisation wherever they
sit" is simply wrong.**

Read the last column, because it is the sharper half. `fox off` is the arm
that keeps the dual pass and the fusion and performs **no intervention at
all**. Moving the window to L11–24 is *worse* than not intervening, and
L13–26 is **statistically indistinguishable from not intervening**
(+0.34, p = 0.18). All +2.59 of the intervention's contribution requires it
to happen **early**.

That corrects this document's own account in one direction and sharpens it in
another:

* **Against us.** V2's framing treated requantisation as position-blind. It
  is not: an edit at layer 2 passes through 30 more layers of processing, an
  edit at layer 26 through six. Depth of propagation belongs in the account,
  and r14 is what put it there;
* **Against the paper, harder.** r13 measured the per-layer diagnostic
  strength on the paper's own criterion and found it **peaks at L11–26** —
  which is exactly where intervening does nothing. So the place the
  diagnosis points and the place the intervention works are **different
  places**. Figure 7's automatic rule, applied to the signal this
  reproduction measured, selects the two worst windows tested.

The shipped L2–15 is therefore the right window for a reason the paper does
not give. Table 15 already showed the paper's stated L2–13 is equivalent to
it (±0.42) — both early, both work. The diagnostic argument for *why* those
layers is what r14 removes.

**What this does not say.** It does not say early layers are special to
*Fox*; the obvious alternative is that any logit perturbation applied early
propagates further, which would make this a depth effect of the model rather
than a property of the method. Separating those needs a position sweep at
matched width, which is r15.

---

## V9 — Is the fusion GATE doing the work the intervention is not?

`--fuse-strategy fixed` and `dynamic` against the released hybrid rule, on
POPE-adversarial (3000) **and** CHAIR (val2014_500), sampling, seeds 42/43/44.
**14.6 h.** This is the paper's own Table 14, which the released code has no
flag for; Figure 19's "always apply the intervention" arm is the `fixed` row,
so one sweep answers both.

Every other prediction in this suite interrogates the **diagnosis**. This one
interrogates the component the measurements keep pointing at instead:

| arm | over baseline | what it isolates |
|---|---|---|
| `fox` | +5.03 | everything |
| `fox random_heads` | +4.54 | the edit, with the ranking thrown away |
| `fox off` | +2.21 | the dual pass and the fusion, no intervention at all |
| `ulp_control` | ≡ `fox` (±0.38) | rounding the logits, no diagnosis |

`off` keeps 44 % of the gain while doing nothing the paper's causal framework
describes. What is left to explain Fox is the fusion rule — and the gate
inside Eq. 7 is the one piece of it nothing here has varied.

### The gate is already measured, and it almost never fires on POPE

Every archived Fox run records `d_t_mean`, `d_t_max` and `lambda_mean` per
sample, so the gate's behaviour does not have to be assumed. On the headline
arms, at `tau_js = 0.15`:

| | mean `d_t` | mean λ | samples ever reaching `d_t ≥ tau_js` |
|---|---|---|---|
| POPE-adversarial, 3000 | 0.0161 | 1.9964 | **0.2 %** |
| CHAIR, val2014_500 | 0.1285 | 1.3848 | **100 %** |

POPE emits **one** token, so its `d_t` is a single number per sample, and it
sits below the threshold on 2993 of 3000. CHAIR emits up to 512, so every
caption crosses the threshold somewhere and λ averages 1.38 rather than 2.
One axis, two completely different regimes — which is why this runs on both.

**Prediction, POPE: `fixed` ≡ `hybrid` within 0.3 points, and `dynamic`
loses most of the +5.03 — landing within 1 point of the `sampling`
baseline.**

This is close to arithmetic rather than a hunch. On POPE `fixed` can only
differ from `hybrid` on the 0.2 % of samples where the gate fires, so the two
arms are the same run for 2993 of 3000 samples. `dynamic` replaces λ = 2 with
λ = `d_t` ≈ 0.016 on the other 2993 — a 125-fold reduction — which switches
the negative branch off almost entirely and should leave something very close
to plain sampling.

**Prediction, CHAIR: `fixed` is the arm that moves, and `dynamic` moves
further.** λ already averages 1.38 there, so `fixed` is a real change (1.38 →
2.0) and `dynamic` a larger one in the other direction.

**The paper reports the opposite ordering.** Table 14 gives `fixed` as *worse*
than `dynamic` — 49.20 vs 47.68 CHAIR_S, 74.91 vs 75.83 F1 — i.e. the rule
that raises λ doing more damage than the rule that removes it. On this stack,
removing λ removes the method. One of the two accounts is wrong about this
fusion rule, and 14.6 h settles which.

| outcome | reading |
|---|---|
| POPE: `fixed` ≡ `hybrid`, `dynamic` ≈ baseline | the gate is a **floor, not a gate**: what matters is that λ is large, not that it is conditional. Eq. 7's threshold is then decoration on POPE, where the paper's headline accuracy numbers live, and `tau_js` could be set to 0 with no loss |
| CHAIR: `dynamic` beats `hybrid` | **the prediction fails and the gate is load-bearing against the paper** — amplifying on consensus would be the harmful part, and the released rule would be worse than the simpler one it replaced |
| the paper's ordering reproduces on CHAIR (`fixed` worse than `dynamic`) | **the prediction fails constructively.** Amplifying on conflict is actively harmful, which is a real mechanism and the first component of Fox to survive this audit intact |
| all three within 0.5 on both | the fusion rule does not matter either, and `off`'s +2.21 belongs to the dual pass — the plausibility mask and the second forward — rather than to any choice of λ. The strongest version of the requantisation account |

Both benchmarks also because this project has twice found them disagreeing:
random head selection loses 0.49 on POPE and **wins** 6.2 CHAIR_S points at
equal recall. A fusion rule that moved POPE and CHAIR the same way would
itself be worth reporting. CHAIR gets the standing three seeds — against a
measured 5.20-point draw-to-draw drift, three give a direction with an
interval, and ten would cost 15 h to refine a question 500 images cannot
answer more precisely anyway.

---

## V10 — Is "early" a property of Fox, or just of depth?

`--intervention-layers` at nine windows, POPE-adversarial, sampling, seeds
42/43/44. **24.8 h.** This prediction exists because **V8 failed**, and it
asks the question that failure opened rather than the one it closed.

r14 established that position is load-bearing: at matched width, L11–24 is
worse than performing no intervention at all and L13–26 is indistinguishable
from it, while the shipped L2–15 is +2.59 over it. Two readings survive, and
they are different claims:

* **depth** — any logit perturbation applied at layer 2 propagates through 30
  further layers and one applied at layer 26 through six, so earlier is
  stronger for reasons that have nothing to do with Fox;
* **selection** — something about the early layers Fox picks.

Two sweeps separate them, both at `k = 0.35`, both leaving every other
hyperparameter at the released value.

**Position, at fixed width 14** (so the number of requantised layers never
changes): starts at L0, L4, L8, L16, L18, filling in around the three windows
already measured (L2, L11, L13).

**Width, from the shipped start** L2: L2–5, L2–9, L2–23, L2–31, against the
shipped L2–15.

**Prediction: the position curve is monotone decreasing in start layer, with
no local structure, and L2–5 — four layers — already recovers more than half
of L2–15's +2.59 over `fox off`.**

Both halves follow from depth rather than from selection. If the mechanism is
that an early perturbation has more layers left to grow in, then moving the
window later can only lose, smoothly; and a *narrow* early window should
retain most of the effect, because the layers doing the work are the first
few in it.

| outcome | reading |
|---|---|
| monotone decay, L2–5 ≥ half of L2–15 | **depth, not selection.** Fox's window is "early" and that is the whole content of it; the diagnostic that selects it is unnecessary, and r13's measurement — that the diagnostic signal peaks at L11–26, where intervening does nothing — becomes the clean statement that the paper's two halves point at different layers |
| structure in the position curve (a bump away from the earliest start) | **the prediction fails and selection matters.** Some layers would be genuinely better targets than their neighbours, and the next question is whether the diagnostic predicts which — a question r13's per-layer AUCs can answer without new GPU time |
| width scales the effect, L2–5 ≪ half | the count of requantised layers matters after all, and V2's original position-blind account was closer than r14 suggested. Then L11–24's failure needs a different explanation and this audit has a loose end |
| L2–31 (every layer) beats L2–15 | the released window is not even a good early window, and nothing about the selection is doing work — the strongest version of the depth reading |

Three seeds at full 3000 resolves roughly 0.9 points here, against effects of
2 to 3; that is the resolution the question needs.

---

## Results, round 15 (2026-11-13) — the effect lives in six layers

39 jobs, 10 sessions on two Kaggle accounts, all green — six of the ten
waited in the bot's queue and were launched by cron as slots freed, which is
the first time that path has run on GPU.

**All three predictions were pre-registered** in `556b699`, before the jobs
existed. V9 holds on POPE and misses on CHAIR's direction; V10 fails on both
clauses, and the failure localises the effect better than the prediction
would have. Gate moves to **20 held, 3 failed**.

POPE-adversarial, sampling, seeds 42/43/44,
full 3000, paired bootstrap at 90 % over 9000 pairs. Anchors unchanged:
`sampling` 76.72, `fox off` 78.97, `fox` (L2–15) 81.56.

### V10a — the position curve is a cliff, not a slope

| start | window | accuracy | vs L2–15 | vs `fox off` |
|---|---|---|---|---|
| 0 | L0–13 | 81.61 | +0.06 [−0.37, +0.48] | **+2.64** |
| 2 | **L2–15** (shipped) | 81.56 | — | **+2.59** |
| 4 | L4–17 | 81.53 | −0.02 [−0.44, +0.40] | **+2.57** |
| 8 | L8–21 | 79.29 | −2.27 | +0.32, p = 0.23 |
| 11 | L11–24 | 78.49 | −3.07 | −0.48 |
| 13 | L13–26 | 79.31 | −2.24 | +0.34, p = 0.18 |
| 16 | L16–29 | 79.38 | −2.18 | +0.41, p = 0.10 |
| 18 | L18–31 | 79.43 | −2.12 | +0.47, p = 0.07 |

**The prediction fails on its shape.** It said monotone decay in start layer.
What the sweep shows is a **step**: starts at 0, 2 and 4 are mutually
indistinguishable and all deliver the full ≈ +2.6; starts at 8 and beyond
deliver nothing distinguishable from not intervening, and are flat from there
to the end of the model. There is no slope to speak of in either region.

### V10b — and the width sweep says which layers

| window | layers edited | accuracy | vs `fox off` | share of L2–15's gain |
|---|---|---|---|---|
| L2–5 | 4 | 79.91 | +0.94 | 0.36 |
| L2–9 | 8 | 81.29 | +2.32 | **0.90** |
| **L2–15** | 14 | 81.56 | +2.59 | 1.00 |
| L2–23 | 22 | 81.53 | +2.57 | 0.99 |
| L2–31 | 30 | 81.30 | +2.33 | 0.90 |

Differencing the two sweeps localises the effect to six layers:

| band | contribution | from |
|---|---|---|
| layers 2–3 | **+0.02** | L2–15 minus L4–17 |
| layers 4–5 | +0.92 | L2–5 minus the above |
| layers 6–9 | **+1.38** | L2–9 minus L2–5 |
| layers 10–15 | +0.27 | L2–15 minus L2–9 |
| layers 16–23 | −0.02 | L2–23 minus L2–15 |
| layers 24–31 | −0.24 | L2–31 minus L2–23 |

The two sweeps cross-check independently: L8–21 retains only layers 8 and 9
of the live band and scores +0.32, the size the width sweep implies for that
tail. ~~**Roughly 89 % of the intervention's contribution comes from layers
4–9.**~~ — **retracted by r16.** The differencing is exact arithmetic but not
a valid attribution: each difference is the marginal value of a layer *given
the window it is added to*, and r16 measures that marginal swinging by over a
point with the path. L4–17 excludes layers 2–3 and keeps 99 % of the effect;
L2–3 excludes 4–9 and keeps 47 %. What survives is that an early run of
layers is needed and that the effect saturates. That everything past layer 15
is inert or slightly harmful does survive.

The second clause of the prediction also fails, narrowly: L2–5 recovers
**0.36** of L2–15's gain, not the "more than half" predicted. It fails for a
locatable reason — the peak band is 6–9, and L2–5 stops one layer short of
it.

### V9 — the gate is a floor on POPE, and a liability on CHAIR

POPE-adversarial, same three seeds:

| strategy | accuracy | vs hybrid | vs `sampling` | POPE F1 |
|---|---|---|---|---|
| **hybrid** (Eq. 7, shipped) | 81.56 | — | +4.84 | 81.98 |
| `fixed` (λ = α always) | 81.91 | **+0.36 [−0.07, +0.77]**, p = 0.17 | +5.19 | 82.22 |
| `dynamic` (λ = d_t always) | 76.74 | **−4.81 [−5.47, −4.15]** | **+0.02** | 78.87 |

**Both POPE clauses hold.** `fixed` is within 0.5 of `hybrid` as predicted —
indistinguishable, in fact. `dynamic` loses more than a point as predicted,
and the magnitude is the striking part: at +0.02 over the baseline it has
**no effect at all**. Removing the consensus floor removes the method.

That is the pre-registered "floor, not a gate" outcome, and it follows from
the measurement made before the run: the gate sits in its consensus branch on
99.8 % of POPE samples, so `hybrid` is `fixed` almost everywhere, and
`dynamic` replaces λ = 2 with λ ≈ 0.016. Eq. 7's threshold — one of the
paper's two named contributions in the fusion — does nothing on the benchmark
that carries its headline accuracy numbers.

CHAIR, where the gate actually fires, with the recall guard this project
requires:

| arm | CHAIR_S | CHAIR_I | recall | distinct objects | words |
|---|---|---|---|---|---|
| `sampling` | 54.40 | 16.90 | 75.64 | 1180 | 102.1 |
| `fox off` | 49.20 | 14.05 | 78.57 | 1226 | 99.2 |
| **hybrid** | 48.47 | 13.89 | 75.79 | 1182 | 96.3 |
| `fixed` | **32.20** | **10.12** | 70.73 | 1103 | 102.8 |
| `dynamic` | 49.47 | 14.77 | 76.84 | 1199 | 99.5 |

**The paper's ordering does not reproduce — it inverts.**

| | best | middle | worst |
|---|---|---|---|
| Table 14 | hybrid 46.40 | dynamic 47.68 | **fixed 49.20** |
| measured | **fixed 32.20** | hybrid 48.47 | dynamic 49.47 |

Our `hybrid` at 48.47 against the paper's 46.40 sits inside the 5.20-point
image-set drift, so that row is consistent. `fixed` at 32.20 against the
paper's 49.20 is a **17-point** gap, far outside it. The paper ranks "always
apply the intervention" last; here it is first by sixteen points.

**The recall guard, applied honestly.** This is not free, and it is not the
trap either. `fixed` cuts CHAIR_I by 27 % relative (13.89 → 10.12) while
recall falls 6.7 % relative (75.79 → 70.73) and distinct correct objects fall
from 1182 to 1103. A favourable trade, not a clean win — and notably **not**
the "shorter caption" artefact the project has been caught by before:
`fixed`'s captions are the **longest** of any arm at 102.8 words. It writes
more and names fewer objects, rather than writing less.

One more row deserves reading: `fox off` reaches CHAIR_S 49.20 at the
**highest recall of any arm** (78.57, 1226 objects). The full method scores
48.47 at 75.79. On CHAIR the intervention buys 0.73 points of CHAIR_S for 2.8
points of recall, which is close to no trade at all.

**The CHAIR clause of the prediction fails.** It said `dynamic` would move
further than `fixed`. `dynamic` barely moves (+1.00 CHAIR_S); `fixed` moves
16 points. The reasoning was that λ already averages 1.38 on CHAIR so the
distance to α = 2 is short — true, but it treated the two directions as
symmetric in effect, and they are not.

Gate: **20 held, 3 failed.** V9 held on both POPE clauses and missed the
CHAIR direction; V10 failed on both of its clauses.

### What this settles, and what it costs each side

The pre-registered reading for "monotone decay" was *depth, not selection*.
The cliff supports the same conclusion by a sharper mechanism, so the
conclusion survives its prediction failing:

* **Position within the live band does not matter.** L0–13, L2–15 and L4–17
  are indistinguishable. Whatever the paper's automatic rule selects, any
  early start in 0–4 gives the same number;
* **Width does not matter either**, past layer 9. Fourteen layers, twenty-two
  layers and the first eight are all within 0.27 of each other;
* **So nothing in Fox's window selection is doing work.** The only thing that
  matters is whether the window covers enough early layers, and every early
  window does. (r15 wrote "layers 4–9" here; r16 retracts the specific band —
  the effect is sub-additive, so no band owns a fixed share — while the
  conclusion itself stands.)

Against the paper that is the strongest statement this suite has produced.
r13 measured the diagnostic signal — the quantity Figure 7 plots and the
automatic rule consumes — as peaking at **L11–26**. That range is now
measured to be **entirely inert**: every window starting at 8 or later is
statistically indistinguishable from performing no intervention. The
diagnosis points at layers where intervening does nothing, and the
intervention works at layers the diagnosis ranks weakest.

**What it costs us.** r14 put "depth of propagation" into the requantisation
account. The cliff does not support a propagation-depth story either: under
propagation, layer 10 should be worth a little less than layer 9, not nothing
at all, and layers 16–31 should still be worth something. A step at 9–10 with
a flat floor after it is a different phenomenon, and this document does not
have an account of it. Naming it is honest; claiming otherwise would not be.

---

## V11 — What is the cliff at layer 9?

`--intervention-layers` at cumulative windows `L2-k` for every k from 2 to 14,
POPE-adversarial, sampling, seeds 42/43/44. **27.5 h.** This is the one
question in this document that neither the paper's account nor ours answers.

r15 established that 89 % of the intervention's contribution comes from
layers 4–9, that starts at 0, 2 and 4 are interchangeable, and that starts at
8 or later are worth nothing. Neither story survives that:

* **the paper's** — the diagnostic signal peaks at L11–26, which is the inert
  half;
* **ours** — "depth of propagation" predicts a decay, and a decay does not
  look like a step with a flat floor after it.

**The design is cumulative, not per-layer, and that is the point.** A single
layer is worth roughly 0.35–0.45 points and three seeds on 3000 samples
resolve about 0.4, so a single-layer sweep would be under-powered exactly
where it must be sharp — and would return a curve of noise with the shape of
structure. Each cumulative point measures 0.9 to 2.6 points instead, and
consecutive differences recover the per-layer contributions from
well-powered measurements. k = 5, 9, 13 and 15 are already on the curve from
r15 and Table 15, so they anchor it for free.

**Prediction: the curve is flat from k = 2 to k = 3, rises roughly linearly
from k = 4 to k = 9 at 0.3–0.5 points per layer, and is flat from k = 10
onward. No single layer contributes more than 0.8 points.**

That is the shape the three points already measured imply if the band is
uniform: layers 2–3 are worth +0.02 together, layers 4–5 are worth +0.92,
layers 6–9 are worth +1.38 (0.35 each), layers 10–15 are worth +0.27 in
total.

| outcome | reading |
|---|---|
| flat, linear, flat, no layer above 0.8 | the live band is a **contiguous region**, not a privileged layer. "Which layers" then has no finer answer than "the early-middle ones", and the diagnosis cannot be rescued by pointing at a particular layer it ranks well |
| one layer contributes **> 1.0** | **the prediction fails, and interestingly.** A privileged layer would be a real localisation, and the next question is free: r13's per-layer AUCs already exist, so whether the diagnosis ranks that layer highly can be answered with no further GPU time |
| the rise continues past k = 10 | r15's width sweep was aliased by its coarse spacing (5, 9, 15), and the band is wider than six layers. The "89 % in layers 4–9" figure would need restating |
| no structure anywhere — every k within noise | three seeds are too few even cumulatively, and the honest move is to say so rather than read a curve out of it |

The fourth row is a real possibility and is why the prediction names a
resolution. If consecutive differences are all inside ±0.4 the curve will not
support per-layer claims, and this document should say the cliff is located
between k = 9 and k = 15 and no more precisely.

---

## Results, round 16 (2026-11-14) — no layer is necessary, and r15's attribution does not survive

30 of 30 cliff jobs returned (two of them partial at the session wall: L2–14
at seeds 43 and 44, 2972 and 2599 of 3000, paired on the intersection
throughout). Session 5 did not come back, so Table 1's completion is 16 of 24
jobs and is reported separately below. POPE-adversarial, sampling, seeds
42/43/44, against `fox off`.

**V11's prediction fails on both clauses, and the failure is larger than the
prediction.** It also falsifies a claim this document made in r15.

### The curve, and what each layer adds

The right statistic is the **paired step** — L2-k against L2-(k−1) on the same
samples. The two windows share almost everything, so the step is measured far
more precisely (±0.2) than either window's own interval against `off` (±0.45).

| layer k | step | 90 % CI | verdict |
|---|---|---|---|
| 3 | **+1.12** | [+0.88, +1.37] | adds |
| 4 | −0.10 | [−0.30, +0.09] | nothing |
| 5 | −0.18 | [−0.37, +0.01] | nothing |
| 6 | −0.01 | [−0.18, +0.16] | nothing |
| 7 | **+0.60** | [+0.40, +0.81] | adds |
| 8 | **+0.71** | [+0.49, +0.93] | adds |
| 9 | +0.08 | [−0.06, +0.21] | nothing |
| 10 | +0.08 | [−0.08, +0.23] | nothing |
| 11 | −0.18 | [−0.32, −0.02] | **negative** |
| 12 | **+0.43** | [+0.24, +0.62] | adds |
| 13, 14, 15 | −0.09, +0.06, −0.08 | all span 0 | nothing |

Predicted: a roughly linear rise from k = 4 to k = 9 at 0.3–0.5 per layer, and
no single layer above 0.8. Measured: layers 4, 5 and 6 add **nothing**, layer
3 adds **+1.12**, and the layers that do add are 3, 7, 8 and 12.

### But no layer is necessary, because the effect is sub-additive

| window | layers | vs `fox off` |
|---|---|---|
| L2–3 | 2, 3 only | **+1.22** |
| L4–17 | 4…17, **no 2 or 3** | **+2.57** |
| L2–15 | 2…15 | +2.59 |
| L2–6 | 2…6, **no 7 or 8** | +0.93 |
| L8–21 | 8…21, **no 2–7** | +0.32 |

Layer 3 is worth +1.12 when it is the second layer in the window and **+0.02**
when layers 4–15 are already there. L4–17 drops both of the layers the step
table makes look most valuable and keeps 99 % of the effect. Two layers alone
get 47 % of what fourteen get.

Additivity, stated as a number: L2–3 (+1.22) plus L4–17 (+2.57) would be
+3.79 if the contributions added. Measured together, L2–15 gives **+2.59** —
a shortfall of **−1.20**, almost half the total effect.

> [!warning] This retracts r15's "89 % of the effect is in layers 4–9"
> That figure came from differencing cumulative windows (L2–5, L2–9, L2–15).
> The **arithmetic was right** — a telescoping sum along one path is exact —
> but the **attribution was not**. Those differences are the marginal value of
> each layer *given the particular layers already in the window*, and r16
> shows that marginal value swings by more than a point depending on the
> path. Reading them as intrinsic per-layer importance was the error, and it
> was mine, in `f9e0916`.
>
> What survives is weaker and different: **the intervention needs a run of
> early layers beginning at or before about layer 7, and saturates once it
> has enough of them.** ~~Which particular layers is largely
> interchangeable.~~ — **that second sentence is retracted by r17**, which
> measured `3,7,8,12` at +1.64 and `4,5,6,9` at +0.02. No single layer is
> necessary; the labels are not interchangeable. Both can hold, because
> several disjoint sets suffice and `4,5,6,9` is not one of them.

### What that does to the three accounts

* **The paper's localisation story is no better off.** Its diagnostic still
  peaks at L11–26, and layers 9, 10, 13, 14, 15 are measured here as adding
  nothing while 11 is slightly negative. Nothing in the diagnosis predicts
  layers 3, 7, 8;
* **Our depth story is now clearly wrong**, not merely unsupported. Depth of
  propagation predicts monotone decay in layer index. Layers 4–6 adding
  nothing while 7 and 8 add 1.31 between them is not decay;
* **Requantisation fits best of the three.** If the mechanism is fp16
  rounding of attention logits, then what matters is that *enough* early
  layers are rounded, not which — and the effect should saturate. It does,
  sharply, and the sub-additivity is what saturation looks like.

None of that is a positive account of why the live region ends around layer
7–8. This suite still does not have one, and r16 narrows the question rather
than closing it: the untested gap is now starts at 5, 6 and 7, between L4–17
which works and L8–21 which does not.

### Table 1 — 16 of 24, because session 5 did not return

VCD, ICD, SID and CausalMM on the popular and random splits: two of the three
seed-sessions came back. The eight missing jobs are one seed of each
method × split pair. Not a failure of the arm — the session never reported —
so re-releasing the same frozen plan picks up exactly those eight and nothing
else, since resume is keyed on the run file.

Gate: **20 held, 4 failed.**

---

## V12 — Where does the live region end, and does layer identity matter?

POPE-adversarial, sampling, seeds 42/43/44. **13.9 h** of new work, plus the
10 jobs r16 left unfinished. Two questions, both opened by r16.

### V12a — the untested boundary, starts 5, 6 and 7

r16 leaves a three-layer gap. At matched width 14, L4–17 keeps 99 % of the
effect and L8–21 keeps none of it; starts 5, 6 and 7 have never been run.

**Prediction: a monotone decline across starts 4 → 8, with L7–20 clearly
above L8–21's +0.32 and L5–18 above +2.0.**

The reasoning is coverage of the layers r16 found live. Taking those as
roughly 3–8, a window starting at 5 contains four of them, one starting at 6
contains three, at 7 contains two, and at 8 contains one — so the decline
should be gradual rather than another cliff edge.

| outcome | reading |
|---|---|
| gradual monotone decline | the boundary is **coverage**, not a threshold. Consistent with r16's saturation picture and with requantisation: the more of the live region a window rounds, the more effect, with diminishing returns |
| another sharp step, somewhere in 5–7 | **the prediction fails** and there is a genuine edge at a specific layer. That would be the first evidence in this suite for a privileged *location*, and r13's per-layer AUCs could then be asked whether they see it |
| L7–20 at or below L8–21 | the live region ends earlier than 7, and r16's "at or before about layer 7" needs tightening to 6 |

### V12b — the sharper one: are the four "adding" layers special?

r16's paired steps say layers 3, 7, 8 and 12 add and that 4, 5, 6 and 9 do
not — but r16 *also* says no layer is necessary, because those steps are
marginals conditional on the window they are added to. Both readings fit the
step table, and nothing run so far separates them.

The direct test is to run each set **alone**, as a non-contiguous window:
`--intervention-layers 3,7,8,12` against `4,5,6,9`.

**Prediction: the two are within 0.5 points of each other, and both land
between +1.0 and +2.2 — below L2–15's +2.59 and above L2–3's +1.22.**

That is the sub-additivity reading taken seriously: if marginal value is
path-dependent and no layer is necessary, then four early layers are four
early layers and the labels on them do not matter.

| outcome | reading |
|---|---|
| within 0.5 of each other | **layer identity is interchangeable.** The step table measured the order of a walk, not a property of layers. Combined with r14 (head selection worth nothing) and r15 (the gate worth nothing on POPE), the method would have no component whose *choice* has been shown to matter — only its magnitude |
| `3,7,8,12` beats `4,5,6,9` by > 1 point | **the prediction fails and identity matters.** Some layers really are better targets. The next question is free: r13's per-layer AUCs exist, so whether the diagnosis ranks 3, 7, 8 and 12 highly can be answered with no GPU time — and if it does, that is the first thing in this audit to go the paper's way |
| both near +2.59 | four layers are as good as fourteen, saturation is even sharper than r16 suggested, and the window width is irrelevant over a much wider range than tested |
| both near zero | contiguity matters, not count — a scattered window breaks something a contiguous one does not. Would need its own follow-up |

The second row is the one worth wanting. It is the only outcome left in this
suite that would restore a load-bearing role to the diagnosis.

---

## Results, round 17 (2026-11-15) — layer identity matters, and the diagnosis misses it

25 jobs, 3 sessions, no failures. The two L2–14 windows r16 left partial were
merged to complete, so the plan is 373/373. POPE-adversarial, sampling, seeds
42/43/44, against `fox off` (78.97).

### V12a — holds. The boundary is coverage, not a threshold

| start | window | vs `fox off` | 90 % CI |
|---|---|---|---|
| 2 | L2–15 | +2.59 | [+2.09, +3.10] |
| 4 | L4–17 | +2.57 | [+2.09, +3.04] |
| 5 | L5–18 | +2.34 | [+1.88, +2.83] |
| 6 | L6–19 | +2.34 | [+1.87, +2.82] |
| 7 | L7–20 | **+1.36** | [+0.91, +1.80] |
| 8 | L8–21 | +0.32 | [−0.10, +0.76] |
| 11 | L11–24 | −0.48 | [−0.90, −0.04] |

Monotone throughout, L7–20 clearly above L8–21, L5–18 above +2.0. **Both
clauses of the prediction hold.** The decline is gradual — there is no single
edge layer — which is what "coverage of the live region" predicts and what a
threshold does not.

### V12b — fails, by 1.62 points, and this is the result

| set | layers | vs `fox off` |
|---|---|---|
| `3,7,8,12` | the four r16's steps said add | **+1.64** [+1.21, +2.10] |
| `4,5,6,9` | four that added nothing | **+0.02** [−0.40, +0.44] |
| difference | | **+1.62** [+1.30, +1.97], p < 0.0001 |

Predicted within 0.5 of each other. Measured 1.62 apart, and the second set
is **exactly nothing** — four early layers, the same count, the same
benchmark, zero effect. For scale, fourteen layers (L2–15) give +2.59, so
four chosen layers recover **63 %** of what fourteen do, and four other early
layers recover none of it.

**Layer identity is not interchangeable.** r16 concluded the opposite, and
r16 was wrong about it — see the retraction below.

### The free follow-up, as promised: does the diagnosis find them?

The pre-registration said that if V12b failed this way, r13's per-layer AUCs
could answer the next question at no GPU cost. Figure 7 plots |AUC − 0.5| per
layer, and that is the quantity the paper's automatic rule ranks layers by.

| layer | H_vis \|ΔAUC\| | rank /32 | m_sys \|ΔAUC\| | rank /32 | |
|---|---|---|---|---|---|
| 3 | 0.0217 | 20 | 0.0044 | **31** | live |
| 7 | 0.0085 | 29 | 0.0109 | 29 | live |
| 8 | 0.0229 | 19 | 0.0644 | 17 | live |
| 12 | 0.0621 | **7** | 0.0171 | 24 | live |
| 4 | 0.0164 | 24 | 0.0027 | 32 | dead |
| 5 | 0.0095 | 28 | 0.0288 | 21 | dead |
| 6 | 0.0023 | 32 | 0.0255 | 22 | dead |
| 9 | 0.0123 | 26 | **0.1066** | **9** | dead |

Mean rank of the live four against the dead four: **18.8 vs 27.5** on `H_vis`,
and **25.2 vs 21.0** on `m_sys` — on the paper's own anchor quantity the dead
layers rank *better*.

**No.** Layer 3 carries more of the effect than any other single layer and
ranks **31st of 32** on `m_sys`. Layer 9 is worth nothing and ranks 9th.
Three of the four live layers sit in the bottom half of both rankings.

This is the sharpest statement this audit has produced, and it is sharper
than the one it replaces. The earlier reading was "nothing about the window
choice matters, so the diagnosis is harmless decoration". The measured
reading is worse for the paper: **there is a real localisation, worth 1.62
points, and the diagnosis points somewhere else.**

> [!warning] This retracts r16's "which particular layers is largely
> interchangeable"
> r16 saw that no single layer is *necessary* — L4–17 omits layer 3 and keeps
> 99 % — and generalised that to interchangeability. The two are different
> claims, and V12b separates them. Not necessary, because several disjoint
> sets suffice; not interchangeable, because `4,5,6,9` is one of the sets
> that does not. L4–17 works because it contains 7, 8 and 12, not because the
> labels do not matter.
>
> What survives from r16 unchanged: the sub-additivity (+1.22 and +2.57
> combining to +2.59), and that no single layer is necessary.

### The caveat this result needs, stated plainly

**V12b is a confirmation on the same data that chose its own hypothesis.**
The two sets were picked from r16's step table, which came from these seeds,
this split and this benchmark; V12b then ran on the same seeds, split and
benchmark. That is not an out-of-sample test.

It is not noise-mining either — the split was made on intervals that exclude
zero (layers 3, 7, 8, 12 at [+0.88,+1.37], [+0.40,+0.81], [+0.49,+0.93],
[+0.24,+0.62]) rather than on point estimates, and a 1.62-point gap is far
outside what selection on well-powered estimates can manufacture. But the
honest statement is that the *localisation* is established and its *specific
membership* is not yet validated out of sample.

The fix is cheap and is r18: run the same two sets on POPE-popular and
POPE-random. If the localisation is a property of the model, it transfers. If
`3,7,8,12` is partly an artefact of this split, it will not.

Gate: **21 held, 5 failed.** V12a held on both clauses; V12b failed.

---

## V13 — Does the localisation transfer off the split that found it?

`--intervention-layers 3,7,8,12` and `4,5,6,9`, plus `fox off` as the
baseline, on **POPE-popular and POPE-random**, seeds 42/43/44. **16.5 h.**
18 jobs, no new code.

This round exists for one reason. r17's 1.62-point gap is the largest single
finding in this audit, and it has one weakness: the two sets were chosen from
r16's step table, measured on POPE-adversarial at these seeds, and then
confirmed on POPE-adversarial at these seeds. A confirmation on the data that
chose the hypothesis is not evidence that the hypothesis is about the model.

The other two POPE splits are the cheapest honest test — same model, same
layers, different questions and different images. `fox off` has never run on
them, so it is included; without a baseline on each split the comparison has
no zero.

**Prediction: the gap survives at more than 1.0 point on both splits, with
`4,5,6,9` remaining statistically indistinguishable from `fox off`.**

The reasoning is that the three POPE splits differ in how the negative
questions are chosen — random, frequent-object, co-occurring-object — and not
in the images or the model. A localisation inside the model's layers should
not care which distractor policy generated the question.

| outcome | reading |
|---|---|
| gap > 1.0 on both, dead set still ≈ 0 | **the localisation is real and is a property of the model.** r17's finding stands without its caveat, and this audit's headline becomes: there is a genuine localisation worth 1.6 points, and the paper's diagnostic ranks those layers in the bottom half |
| gap shrinks below 1.0 but stays > 0 | the membership is partly adversarial-specific. The *existence* of a localisation survives; `{3,7,8,12}` as the answer does not, and the honest statement is that some early layers matter more than others without naming them |
| gap vanishes | **r17 was selection on its own data after all**, despite the intervals excluding zero. The retraction would be mine again, and r16's "interchangeable" reading would be restored |
| the dead set becomes non-zero | the live/dead split is split-specific in both directions, which would point at the question distribution rather than the model and would need a different experiment entirely |

The third row is why this runs before anything else. r17's result currently
sets the conclusion of the whole audit, and it rests on a test that chose its
own hypothesis.

---

## V14 — Tables 4 and 12: the configuration the paper describes has never been run

`--anchor` at `x_last`, `both`, `mean_all` and `random` against the released
`y_prev`, on POPE-adversarial and CHAIR, seeds 42/43/44. **29.2 h.** 24 jobs.

This is the last component of the method with no measurement against it. The
paper prints the table twice — "temporal anchor" in the main text, "query
position" in the appendix, identical rows — and names five policies:

| row | Acc | CHAIR_S | CHAIR_I |
|---|---|---|---|
| random token | 83.45 | 53.42 | 15.94 |
| mean-pool all tokens | 84.08 | 52.06 | 15.21 |
| x_last only | 85.02 | 48.63 | 13.88 |
| y_{t−1} only | 84.91 | 49.12 | 14.07 |
| **x_last + y_{t−1}** | **85.99** | **46.40** | **12.90** |

The released code implements **one** of them: `tail_n = 1`, which during
generation is `y_prev` and never `x_last`. So the bottom row — the paper's
stated main configuration, and the one whose CHAIR numbers are quoted in
Table 2 — **has never been run by anyone, including the authors' own
harness.**

### What this costs to run, corrected

This project's audit estimated 12 h and said it "needs cached query vectors
across decode steps, which the KV cache does not keep". That was wrong about
the mechanism. `head_scores` reduces a query row to **two scalars per head**,
and prefill carries every prompt row in a single pass — so `x_last` is a
`[B, H]` tensor captured once, `mean_all` is a running sum, and `random` is a
reservoir sample. The whole anchor machinery is a few floats per layer, not a
second KV cache. Implemented in `tests/test_anchor.py`'s 20 tests, with the
`y_prev` path kept as its own branch so the default stays bit-identical.

### The prediction, and why it is not a hunch

**All five anchors land within 0.5 points of each other on POPE.**

The anchor changes exactly one thing: which heads the top-k selects, by
changing the query row `m_sys · H_vis` is read from. And r14 already measured
what head selection is worth — replacing the entire ranking with
`torch.randperm` costs **0.26 points at k = 0.10** and 1.37 at its worst.
An anchor change is a *milder* perturbation of the same ranking than
replacing it outright, so it cannot be worth more than that.

The paper reports a 1.08-point spread between its best and its `y_prev` row,
and 2.54 points from `random token` to `x_last + y_{t−1}`. **Both exceed what
destroying the ranking entirely costs on this stack.** One of the two
accounts is wrong.

| outcome | reading |
|---|---|
| all within 0.5 | the anchor is the **fourth** component measured to not matter, after head selection, window position within the early band, and the JSD gate. The audit would then have a measurement against every part of the method |
| `both` beats `y_prev` by > 1 point | **the prediction fails**, and the paper's own main configuration is better than its released code — the method would work better than the implementation, which is the second time this suite has found that shape (V8's windows were the first, and went the other way) |
| `random` is 2.5 points below the rest | head selection matters far more than r14 measured, and r14's random-head result needs re-examining — the two cannot both be true |

Note the third row carefully. `random token` in the paper costs 2.54 points,
while `random heads` in r14 costs 0.49 at the same k. Those are two ways of
destroying the same ranking, and they should cost about the same.

---

## Results, round 18 (2026-11-16) — V13 fails on its own units; V14 is not answered

42 jobs, 6 sessions. 30 landed; **12 crashed** — every CHAIR job of V14, in
0.3 s, on a bug this project had already paid for once. See the last section.

### V13 — the prediction fails, and it fails because I wrote it in the wrong units

| split | `3,7,8,12` | `4,5,6,9` | gap | 90 % CI | p |
|---|---|---|---|---|---|
| adversarial | +1.64 | +0.02 | **+1.62** | [+1.30, +1.97] | <0.0001 |
| popular | +1.03 | +0.38 | **+0.66** | [+0.39, +0.93] | <0.0001 |
| random | +0.27 | +0.21 | +0.06 | [−0.21, +0.32] | 0.76 |

Predicted the gap would stay above **1.0 on both** new splits. It is 0.66 and
0.06. **Fails.**

But the control changes what that means:

| split | full `fox` − `off` | `3,7,8,12` − `off` | share |
|---|---|---|---|
| adversarial | +2.59 | +1.64 | 0.64 |
| popular | +1.41 | +1.03 | 0.73 |
| random | +0.62 | +0.27 | 0.43 |

**The whole intervention is 2–4× weaker on the other splits.** There is less
effect to localise, so an absolute threshold was the wrong instrument — four
layers recover 43–73 % of whatever effect each split has, and on popular the
gap is still significant at p < 0.0001.

On random the effect is +0.62 in total. A proportional gap would be about
+0.39, and this interval's upper bound is +0.32 — so three seeds there are
at the edge of resolving anything, and "the gap vanished" overstates what
+0.06 [−0.21, +0.32] licenses. **Underpowered, not refuted.**

**What stands:** the localisation transfers to POPE-popular, significantly,
at a similar share of a smaller effect. r17's finding survives its
out-of-sample test on the split that had the power to run it. What does not
stand is my prediction, and the fault is in its design: *it was stated in
accuracy points when the quantity it was about is a fraction of an effect
that varies 4× across the splits it was tested on.*

### V14 — not answered, and POPE cannot answer it

| anchor | vs `off` | vs `y_prev` |
|---|---|---|
| `y_prev` | +2.59 | — |
| `x_last` | +2.84 | +0.26, p = 0.33 |
| `both` | +2.84 | +0.26, p = 0.33 |
| `mean_all` | +2.77 | +0.18, p = 0.50 |
| `random` | +2.84 | +0.26, p = 0.33 |

Three arms share a number, a confidence interval and a p-value. That is not a
coincidence and it is not a bug:

> `x_last`, `both` and `random` are **byte-identical on all 3000 samples**.

POPE emits **one token**. With a single query position there is no `y_{t-1}`
distinct from `x_last`, so three of the five policies are *definitionally the
same arm*. `mean_all` is the only one that differs, because it averages over
the prompt rows (2936/3000 identical).

And the +0.26 those three share against `y_prev` is not an anchor effect
either. It is reduction order: `y_prev` runs `head_scores` over a `[B,H,K]`
slice and the others run `head_scores_rows` over `[B,H,Q,K]`, the two agree
bit-for-bit on CPU at test sizes, and at 600×600 on a T4 they do not — which
flips near-tied top-k selections on 189 of 3000 samples. **The measured
"spread across five anchors" of 0.26 points is floating-point noise between
two reductions of the same number.**

So the prediction is neither confirmed nor refuted. **The only place the
anchor question is well posed is CHAIR**, which generates up to 512 tokens,
and that is the half that crashed.

### A consequence for the paper, conditional but checkable

The same argument applies to **Table 4's own POPE column**. Fox's released
`pope_eval.py` passes `max_new_tokens = 1` (recorded in `plan.py`'s OPERA
note, where the three forks' differing budgets are documented). With one
token there is one query position, so the paper's rows `x_last only`,
`y_{t−1} only` and `x_last + y_{t−1}` describe **the same computation** — yet
Table 4 reports 85.02, 84.91 and 85.99 for them, a 1.08-point spread.

Stated as a conditional because it rests on their POPE runs using the budget
their released POPE script sets. If Table 4's POPE column was produced with a
longer budget, the argument does not apply — and the paper does not say.
Either way the CHAIR columns are unaffected, which is where r19 measures.

### The crash, and why only CHAIR died

```
RuntimeError: Expected a 'cpu' device type for generator but found 'cuda'
```

`AnchorState`'s reservoir draw called `torch.rand(1, generator=...)` without a
device. A seeded run puts its generator on the logits device, and torch
refuses a CUDA generator for a CPU draw.

The draw only happens from the **second** `observe` onward. POPE emits one
token, reaches one forward per layer, and never gets there — so all 12 POPE
anchor jobs passed while all 12 CHAIR jobs died at token two. Fixed with
`device=self._gen.device`.

This project had already paid for this once: `TestGeneratorDevice` in
`tests/test_attention_wiring.py` exists because `fox_generate` built a CPU
generator against CUDA logits on the first real GPU run. Two tests now cover
the anchor path, one of them asserting on the call rather than on behaviour,
because a CPU-only test suite cannot reproduce a cross-device error and an
invariant only a GPU can check is one only a GPU run will break.

Gate: **21 held, 6 failed.** V13 failed; V14 is unscored.

---

## Results, round 19 (2026-11-16) — half of Table 4 refuted, half beyond our power

12 jobs, 3 sessions, all green. The generator-device fix held: every CHAIR
anchor job that died in r18 completed here.

### First, the check that r18 earned

On POPE, three of the five anchors came back byte-identical. That must not
repeat on CHAIR, or the table is unreadable:

| anchor | captions identical to `y_prev` |
|---|---|
| `x_last` | **0 / 500** |
| `both` | **0 / 500** |
| `mean_all` | **0 / 500** |
| `random` | **0 / 500** |

Every arm generates differently. With 512 tokens the anchors are genuinely
distinct quantities, so the table below means something.

### V14 on CHAIR, with the recall guard

| anchor | CHAIR_S | Δ vs `y_prev` [90 %] | p | CHAIR_I | recall | objects |
|---|---|---|---|---|---|---|
| `y_prev` (released) | 48.47 | — | — | 13.89 | 75.79 | 1182 |
| **`both`** (paper's main) | **46.93** | −1.53 [−3.80, +0.67] | 0.26 | 13.76 | 77.16 | 1204 |
| `mean_all` | 47.60 | −0.87 [−3.00, +1.33] | 0.54 | 13.93 | 76.60 | 1195 |
| `random` | 48.20 | −0.27 [−2.60, +2.07] | 0.89 | 14.19 | 77.09 | 1203 |
| `x_last` | 48.27 | −0.20 [−2.53, +2.13] | 0.90 | 14.52 | 77.35 | 1207 |

**No pairwise difference reaches significance.** The point-estimate spread is
**1.53** CHAIR_S against the paper's **7.02**.

Two things are worth separating, because they have different verdicts.

**The paper's `random token` row does not reproduce.** Table 4 puts random
token 7.02 CHAIR_S points behind the two-anchor configuration. We measure
**+1.27 [−0.93, +3.60]**, and the paper's value sits **outside** that
interval. Picking the query position at random costs nothing we can detect.

**The paper's headline anchor gain is not resolved, and cannot be here.**
Table 4's `x_last + y_{t−1}` beats `y_{t−1} only` by 2.72 points; our
`both` beats `y_prev` by 1.53 [−3.80, +0.67], and **2.72 is inside that
interval**. So the claim is neither confirmed nor refuted — our interval is
3.8 points below to 0.7 above, and it contains both the paper's value and
zero.

That is a power limit, and it is structural rather than a budget choice.
CHAIR here is 500 images × 3 seeds, and this project measured a **5.20-point
draw-to-draw drift** across five image draws (§3.8.1). More seeds reduce the
generation component and leave the image-set component untouched, so no seed
count available to us resolves a 1.5-point CHAIR difference. **CHAIR at
n = 500 cannot test Table 4's finer rows.**

### Is the prediction scored?

No, and saying so is more useful than forcing it. V14 predicted "all five
anchors within 0.5 points **on POPE**", and r18 established that POPE cannot
pose the question — one token, so three of the five policies are the same
computation. The substance of the prediction — that the anchor should matter
about as little as head selection does — is *consistent* with five
indistinguishable arms, but an experiment that cannot resolve 0.5 points is
not a test of a 0.5-point claim.

Gate stays **21 held, 6 failed**; V14 is recorded as unscoreable rather than
counted either way.

### What r19 does establish

* the **ordering** at the top matches the paper: `both` is our best anchor
  too, at 46.93 against the paper's 46.40 — inside the image-set drift;
* `both` is better than the shipped `y_prev` on CHAIR_S, CHAIR_I **and**
  recall (77.16 vs 75.79, 1204 objects vs 1182). Not a trade. If the effect
  is real, **the configuration the paper describes is better than the one
  its code ships** — the second time this suite has found that shape, after
  V8's windows, and this time pointing the paper's way;
* the released `y_prev` has the **lowest recall of all five anchors**;
* and the magnitudes in Table 4 are, on this stack, 4.6× larger than
  anything we can see.

---

## V15 — Is POPE-random underpowered, or is the localisation adversarial-specific?

`3,7,8,12`, `4,5,6,9` and `fox off` on POPE-popular and POPE-random at seeds
45–51, bringing both splits to **ten seeds**. **38.5 h**, 42 jobs, no new
code.

r18 read the random split's +0.06 [−0.21, +0.32] as *underpowered rather than
refuted*, on the grounds that the whole intervention is only +0.62 there and a
proportional gap would be about +0.39. That reading is an inference about
power, and this round checks it instead of resting on it. Ten seeds shrinks
the interval by roughly √(10/3) ≈ 1.8×, to about ±0.15 — enough to separate
+0.39 from zero.

**POPE and not CHAIR, deliberately.** More seeds shrink the *generation*
draw. POPE scores all 3000 questions, so the draw is the only variance it
has. CHAIR is limited by which 500 images were chosen, which no seed count
touches — r19 established that, and it is why V14's CHAIR rows stay
unresolved no matter what is spent on them.

**Prediction: the gap on random comes in at +0.2 to +0.5, with an interval
excluding zero; popular tightens around +0.66 and stays significant.**

That is what "the localisation is real but scales with a shrinking effect"
predicts. The alternative it is being separated from — "the localisation is
an artefact of the adversarial split" — predicts random stays at zero with
the tighter interval too.

| outcome | reading |
|---|---|
| random lands +0.2…+0.5, excludes zero | **underpowered, as r18 guessed.** The localisation is a property of the model and transfers to all three splits, scaling with the effect available on each. r17's finding is then established as firmly as this project can establish anything |
| random stays at zero with ±0.15 | **r18's charitable reading was wrong and this is a real negative.** The localisation would be adversarial-specific, and since adversarial is the split that *chose* `{3,7,8,12}`, the honest conclusion becomes that the four layers are an artefact of the selection split after all |
| random goes negative beyond −0.15 | the live/dead split inverts somewhere, which no account here predicts and which would need its own round |

The second row is the one that would hurt, and it is the reason to run this
rather than leave r18's sentence standing. "Underpowered, not refuted" is a
claim about an experiment that was not run; this runs it.

---

## V16 — MME: does Fox's gain survive a benchmark it was not tuned on?

`sampling`, `fox` and `fox off` on **MME** (2374 questions, 14 subtasks),
seeds 42/43/44. **5.4 h**, 9 jobs.

MME is the first benchmark here outside POPE and CHAIR, and Figures 5 and 18
report MME results that **the release ships no script for** — so there is
nothing to transcribe and this harness is written from the benchmark's own
definition. That is the same shape as the dead VCD/ICD flags and Table 13's
undefined quantity: a published number whose production is not reconstructible
from what was released.

### Why `off` is in the round and not left for later

On POPE, `fox off` — the dual pass and the fusion with no intervention at
all — carries **+2.21 of Fox's +5.03**. Without it an MME gain cannot be
split between the mechanism the paper describes and the two-branch decode
that comes along with it. Running the method without its own control is how
a benchmark becomes decoration.

### The metric is not POPE accuracy

MME scores `(acc + acc_plus) × 100` per subtask and **sums** over ten
Perception and four Cognition subtasks, so the totals run to 1000 and 400.
[Wrong, and left standing because this is a pre-registration: each
subtask maxes at 200, so the totals are **2000 and 800**. Corrected
below and in the r21 results; the scoring code was never wrong, only
this sentence.]
`acc_plus` counts IMAGES where both questions were right. An always-yes model
scores acc 0.50 and acc_plus **0.00**; a genuinely-half-right one scores 0.50
and 0.25. POPE accuracy cannot separate those.

**Prediction: Fox beats the baseline on MME by less than its POPE margin in
relative terms, and `off` carries at least half of whatever it gains.**

The reasoning is V2 and r15. The effect is an fp16 requantisation of attention
logits, which does not know what benchmark it is on — so a gain should appear.
But POPE-adversarial is the split Fox's hyperparameters were chosen on, and
`off` has carried 44 % of the gain everywhere it has been measured.

| outcome | reading |
|---|---|
| Fox > baseline, `off` ≥ half of it | the account holds on a third benchmark: a precision effect plus a dual-pass effect, neither of them the causal story |
| Fox > baseline, `off` ≈ 0 | **the prediction fails** and the intervention does something on MME that it does not do on POPE. The first result that would make the diagnosis look load-bearing |
| Fox ≈ baseline | the gain is specific to POPE-style yes/no about object presence, and MME's fourteen subtasks dilute it. Then the paper's MME figures need explaining, not ours |
| acc_plus moves opposite to acc | the arms are trading per-question accuracy for per-image consistency, which POPE could never have shown and which would be worth its own round |

---

## Results, round 21 (2026-11-17) — on MME the intervention SUBTRACTS

9 jobs, 1 session, all green at 24–46 min each. Two earlier attempts at
this round died in the startup path and are written up in the commit log;
this is the first MME measurement.

MME, 2374 questions over 14 subtasks, 3 seeds. Score is
`(acc + acc_plus) × 100` summed within each group, so Perception runs to
2000 and Cognition to 800.

| arm | Perception | Cognition | overall | accuracy |
|---|---|---|---|---|
| `sampling` (baseline) | 1290.1 | 334.4 | 1624.5 | 71.31 |
| `fox` | 1387.2 | **304.8** | 1691.9 | 74.31 |
| **`fox off`** | **1447.3** | 314.8 | **1762.1** | **76.96** |

`fox` beats the baseline by **+67.5**. And `fox off` — the dual pass and
the fusion with **no intervention at all** — beats the baseline by
**+137.7**, which is **+70.2 ahead of the full method**.

**The prediction holds, and by more than it asked for.** It said `off`
would carry at least half of whatever `fox` gained. `off` carries **204 %**
of it: on MME the intervention does not merely fail to contribute, it
**subtracts**.

### Where it subtracts

| subtask | baseline | fox | Δ |
|---|---|---|---|
| count | 107.2 | 137.8 | **+30.6** |
| OCR | 104.2 | 128.3 | **+24.2** |
| posters | 124.8 | 141.0 | +16.2 |
| commonsense_reasoning | 98.6 | 108.1 | +9.5 |
| landmark | 130.7 | 139.8 | +9.2 |
| … | | | |
| text_translation | 80.0 | 75.8 | −4.2 |
| numerical_calculation | 67.5 | 55.8 | **−11.7** |
| code_reasoning | 88.3 | 65.0 | **−23.3** |

Split by group, `fox` is **+97.1 on Perception and −29.6 on Cognition**,
and the three worst subtasks are all Cognition ones. The dual pass helps
perception; the head edit on top of it costs reasoning.

That is the cleanest statement this suite has of what the intervention
does, because MME is the first benchmark here with a reasoning half. POPE
and CHAIR are both object-presence tasks, so neither could show a
mechanism that helps seeing and hurts computing.

### A measurement that read as a result, and was not

The first scoring of these runs reported **Perception 0.0, Cognition 0.0**.
Nothing raised. `generate` had never been taught to persist the sample's
`category`, so every item bucketed into `"?"`, which belongs to neither
group, and the sums over both groups were therefore empty.

The accuracies were right the whole time — 71.31 / 74.31 / 76.96 — which
is what made the zero plausible rather than obviously broken.

It cost no GPU time to fix: `sample_id` is `mme/<category>/<image>#<yes|no>`,
so the category was recoverable from the records already written.
`generate` now persists it, the scorer derives it when absent, and a record
with neither **raises** instead of scoring as zero. Three tests pin all
three paths.

Gate: **22 held, 6 failed.**

---

## Results, round 20 (2026-11-19) — V15 fails, and r17's claim has to be narrowed

42 jobs, 5 sessions, all green. The plan is empty at 466/466. Session 2 ran
two days past the others and its zip was never clicked; it was pulled from
Kaggle with `scripts/fetch_session_zip.py` after MongoDB reported it done.

| split | seeds | `3,7,8,12` | `4,5,6,9` | gap | 90 % CI | p |
|---|---|---|---|---|---|---|
| adversarial | 3 | +1.64 | +0.02 | **+1.62** | [+1.30, +1.97] | <0.0001 |
| popular | 3 | +1.03 | +0.38 | +0.66 | [+0.39, +0.93] | <0.0001 |
| **popular** | **10** | +0.77 | +0.22 | **+0.55** | [+0.39, +0.71] | <0.0001 |
| random | 3 | +0.27 | +0.21 | +0.06 | [−0.21, +0.32] | 0.76 |
| **random** | **10** | +0.28 | +0.14 | **+0.13** | [−0.01, +0.27] | 0.12 |

**The prediction fails.** It said random would land between +0.2 and +0.5
with an interval excluding zero. It lands at **+0.13**, below that range,
and the interval includes zero — by one hundredth of a point, but it
includes it.

### r18's "underpowered, not refuted" was half right, and the half that was wrong matters

Ten seeds did move it: the interval narrowed from ±0.26 to ±0.14 and the
point estimate doubled from +0.06 to +0.13. So the three-seed result *was*
partly a power problem.

But it did not move to where proportionality predicted, and now there is
enough power to say so. Scaling adversarial's gap by the effect available
on random gives **0.62 × 0.63 = +0.39**, and the measured interval
[−0.01, +0.27] **excludes +0.39**. The shortfall is no longer attributable
to noise.

The share of the available effect declines monotonically across the three
splits:

| split | gap | effect available (`fox` − `off`) | share |
|---|---|---|---|
| adversarial | +1.62 | +2.59 | **63 %** |
| popular | +0.55 | +1.41 | **39 %** |
| random | +0.13 | +0.62 | **21 %** |

> [!warning] This narrows r17's finding; it does not retract it
> What survives: `{3,7,8,12}` beats `{4,5,6,9}` on **adversarial**
> (+1.62) and on **popular** (+0.55 at ten seeds, p < 0.0001). Layer
> identity is not interchangeable, and that claim stands on two splits with
> real power behind it.
>
> What does not: that the membership is a property of the model. The three
> splits differ only in how the negative questions are chosen — random,
> frequent-object, co-occurring-object — and the localisation's grip
> declines in exactly that order, from 63 % to 21 %. **`{3,7,8,12}` is
> partly a property of the adversarial question distribution**, which is
> also the distribution that selected it.
>
> r17 said the localisation "transfers". The supported word is **weakens**.

### What this leaves

The audit's strongest claim is now two claims, and only the first is firm:

1. **Some early layers matter more than others.** Four chosen layers
   recover 63 % of the effect on adversarial where four other early layers
   recover none, and the ordering holds on popular;
2. ~~those four layers are the answer~~ — **not established**. Which four
   depends on the split, and this suite never ran a selection on popular or
   random to compare. Doing that is cheap and is the honest next step if
   the membership matters.

The separate finding is untouched either way: r13 measured the paper's
diagnostic as peaking at L11–26, and on **every** split the layers that
carry the effect are early ones the diagnostic ranks in the bottom half.
Whatever the right four are, the diagnosis does not find them.

Gate: **22 held, 7 failed.**

---

## V17 — MME at ten seeds: does the intervention really subtract?

`sampling`, `fox` and `fox off` on **MME**, seeds 45–51. **12.7 h**, 21 jobs.
Pre-registered before the round ran.

r21 produced the strongest single claim this audit has: on MME **`fox off`
(1762.1) beats `fox` (1691.9)**. Not "the gain is smaller than reported" —
the intervention the paper is named for **subtracts 70.2 points** once the
dual-pass fusion it ships with is held constant. The split was +97.1
Perception, **−29.6 Cognition**.

It rests on three seeds, and the Cognition half is **260 questions of 2374**.
This project refused to believe r17's localisation claim at three seeds and
was right to — V15 took it to ten and the claim narrowed from "transfers" to
"weakens". The same standard has to apply to a result that favours our own
account, and more so, because this one inverts the paper's.

### Why the baseline arm is not trimmed

It is the cheapest of the three — one pass at 0.579 s/sample against 1.105
— and without it only `off − fox` gets a ten-seed interval while `fox −
baseline` stays at three. The comparison that matters to a reader is
reported at the same width as the comparison that flatters us, or the table
is an argument rather than a measurement.

**Prediction: `fox off` still beats `fox` overall at ten seeds, and the
Cognition deficit survives with a 90% interval excluding zero.**

If instead the Cognition gap collapses toward zero, the r21 result was
three-seed noise on a 260-question subset and **the audit's strongest claim
has to be withdrawn**, not softened. Writing that down now is the only thing
that makes the prediction worth having: the failure mode is that a result we
like gets quietly re-described as "suggestive" once the seeds disagree.

MME's totals run to 2000 Perception and 800 Cognition — not 1000 and 400 as
V16 states above; that error is corrected in the r21 results section and the
scoring code was never wrong.

### Result, r22 — the prediction holds, and the explanation was wrong

21 jobs. One was cut by the session wall: `fox off` seed 45 stopped at
**1816 of 2374** records. MME sums over subtasks, so a truncated run reads
as a low score rather than as a missing one — it is excluded by name, not
averaged in. Every arm is therefore reported over the **nine seeds they
share** (42–44, 46–51). `fox` and the baseline each have a complete seed 45
that is deliberately unused: an arm averaged over more seeds than the arm
it is compared against is not a paired contrast, and the contrast at issue
here is exactly the one that would have absorbed the difference.

| arm | Perception | Cognition | overall | accuracy |
|---|---|---|---|---|
| `sampling` (baseline) | 1278.0 | 333.7 | 1611.7 | 71.46 |
| `fox` | 1377.5 | 304.2 | 1681.7 | 74.26 |
| **`fox off`** | **1423.7** | 312.3 | **1736.0** | **76.59** |

Paired by seed, 90% bootstrap intervals over the nine seed-level
differences:

| contrast | Perception | Cognition | overall |
|---|---|---|---|
| `fox` − baseline | +99.5 [+88.4, +110.5] | **−29.4** [−42.9, −15.4] | +70.0 [+52.5, +87.9] |
| `fox off` − baseline | +145.7 [+131.5, +158.6] | **−21.4** [−32.4, −9.7] | +124.3 [+106.9, +141.8] |
| **`fox off` − `fox`** | **+46.2** [+36.6, +55.3] | **+8.1** [+1.7, +14.4] | **+54.2** [+41.2, +67.3] |

**Both halves of the prediction hold.** `fox off` still beats `fox`
overall, by +54.2 with an interval well clear of zero, so the intervention
**subtracts** at nine seeds as it did at three. And `fox`'s Cognition
deficit against the baseline survives at −29.4, also clear of zero.

**And the reason r21 gave for it is wrong.** r21 read the result as
"+97.1 Perception, −29.6 Cognition" — Perception is where Fox helps,
Cognition is where it hurts — and tied that to MME being the first
benchmark here with a reasoning half. The `off` arm splits what that
framing merged:

* of the −29.4 Cognition deficit, **−21.4 belongs to the dual pass and the
  fusion**, which `fox off` carries without any intervention at all. Only
  −8.1 is the intervention's;
* the intervention's cost is **mostly Perception**: −46.2 against −8.1.

So the headline claim is stronger than it was — the interval is narrow and
excludes zero — while its stated mechanism does not survive. Fox does not
trade Perception for reasoning. It gives up points on **both** halves
relative to its own two-branch decode, and gives up more of them on the
half the paper reports as its strength. The reasoning half is still the
reason MME was worth running, since POPE and CHAIR have none; it is no
longer the explanation of what MME found.

The gap also narrowed with seeds, 70.2 → 54.2, the same direction V15 moved
r17. Three seeds overstate an effect this project wants to be true.

**Gate: the V17 prediction held. The r21 interpretation is withdrawn and
replaced above, not softened.**

### Result, r23 — the missing seed, and ten seeds

r23 resumed `fox off` seed 45 from record 1816 and wrote the remaining 558
(12.2 minutes), so all three arms now have the same ten complete seeds
(42–51) and `scripts/score_mme.py` needs no seed dropped. Seed 45 of `fox`
and the baseline, deliberately unused above, is now paired with a complete
`fox off` seed 45.

| arm | Perception | Cognition | overall | accuracy |
|---|---|---|---|---|
| `sampling` (baseline) | 1281.7 | 336.4 | 1618.1 | 71.48 |
| `fox` | 1377.5 | 303.6 | 1681.0 | 74.22 |
| **`fox off`** | **1426.0** | 313.4 | **1739.4** | **76.66** |

| contrast | Perception | Cognition | overall |
|---|---|---|---|
| `fox` − baseline | +95.8 [+84.3, +107.2] | **−32.8** [−46.0, −18.9] | +63.0 [+43.6, +82.2] |
| `fox off` − baseline | +144.3 [+131.5, +156.3] | **−23.0** [−33.2, −12.2] | +121.3 [+105.4, +137.7] |
| **`fox off` − `fox`** | **+48.6** [+38.9, +57.6] | **+9.8** [+3.7, +16.1] | **+58.4** [+44.9, +71.9] |

Nothing in the nine-seed reading changes. The intervention still subtracts
overall, its cost is still mostly Perception (48.6 against 9.8), and most of
`fox`'s Cognition deficit is still the dual pass (−23.0 of −32.8). Every
interval excludes zero, the Cognition one for the intervention's own cost
(+3.7 at the low end) by less than the others.

One thing does move. The overall gap read 70.2 at three seeds and 54.2 at
nine, and the nine-seed text above called that a shrinkage with seeds. At ten
it is 58.4: the tenth seed pulled it back up, so the gap did not keep
shrinking. What the three numbers support is that three seeds overstated it,
not that it converges toward zero.

---

## V20 — Table 11: MMBench and MathVista (multiple choice)

`sampling`, `vcd` and `fox` on **MMBench dev** (4377 questions) and
`sampling` and `fox` on **MathVista MC500**, seeds 42/43/44. 15 jobs,
estimated **~13 GPU-h** (MMBench 11.6, MathVista 1.3). **Not run. No round is
frozen.** The per-sample costs in `plan.COST_S` for these two benchmarks are
estimates built from MME's measured 0.579 s single / 1.105 s dual plus a
decode step priced from CHAIR, not measurements; `plan --calibrate` replaces
them after the first session.

The harness and its protocol deviations are in `DEVIATIONS.md` §3.17. What
the paper claims (Table 11): MMBench overall / reasoning / perception of
63.1 / 62.4 / 63.8 for Sampling, 62.7 / 61.8 / 63.5 for VCD and 63.8 / 62.7 /
64.6 for Fox; MathVista 19.53 for Sampling and 20.16 for Fox.

### Pre-registered predictions

Written before any run, from published LLaVA-1.5 results and the paper's own
claimed gaps, **not from any run of ours**; so they are priors, and the
thresholds are deliberately wide. Each is stated so that one number can
falsify it.

1. **MMBench baseline level.** The 3-seed mean `sampling` overall accuracy is
   in **[60.0, 65.0]**. (LLaVA-1.5-7B scores about 64 greedy; sampling at
   `T=1` should cost a little. A value outside the band means the prompt or
   the extractor is not doing what §3.17 says.)
2. **MMBench Fox gap.** The paper claims +0.7 overall (+0.3 reasoning, +0.8
   perception). The 3-seed mean `fox - sampling` is within **[-1.0, +1.5]**
   on overall, and on each of perception and reasoning. A larger gap in
   either direction falsifies this. Separately, **no claim is made about the
   sign**: this project's POPE result (+5.03) and MME result (the intervention
   subtracts) point in opposite directions for a benchmark of this shape, and
   that is exactly what the run is for.
3. **MMBench VCD.** The paper has VCD 0.4 below Sampling. The 3-seed mean
   `vcd - sampling` has absolute value below **1.5** on overall.
4. **MathVista level.** Because this is multiple choice with a ~30% chance
   floor, the 3-seed mean `sampling` accuracy is in **[25, 40]** and is
   **not** within 3 points of the paper's 19.53. (If it is, the subset is not
   behaving like multiple choice and the loader is the first suspect.)
5. **MathVista Fox gap.** At 500 questions a single run's standard error is
   about 2 points, so the paper's +0.63 cannot be resolved by this design.
   The 3-seed mean `fox - sampling` has absolute value below **3.0**, and its
   paired interval contains zero.
6. **Extraction.** The unparsed fraction is below **2%** on MMBench and
   coverage is above **90%** on MathVista, for every arm. Higher unparsed
   means the rules do not fit LLaVA-1.5's answers; change them **and record
   the change in DEVIATIONS §3.17** before reading any Fox-vs-baseline number.

What a pass does **not** mean: that the paper's Table 11 reproduces. These
bound where our numbers should fall; whether `fox` beats `sampling` is read
from the interval, not from these bands.

## What this suite does **not** establish

* **That our number should match the paper's.** It cannot: the paper's run
  is not ours, the CHAIR image set is unrecoverable (§3.8), and CausalMM in
  particular runs here under the shared protocol (`top_p=0.9`, Fox's
  generation length) rather than its own (`top_p=1`, 1024 tokens). A
  mismatch there is **expected** and is not evidence of a defect.
* **That a method helps.** These arms check that each method is the thing
  its paper describes. Whether that thing improves POPE or CHAIR is what the
  `table1_methods` / `table2_methods` rows are for.
* **Anything about OPERA on CHAIR.** Its rollback is implemented now
  (`DEVIATIONS.md` §3.13, "The rollback, built") and checked on stubs against
  a transcription of the release, but it has not run on a GPU, and it is
  released with an fp16 saturation in the trigger that can drive every
  candidate to `-inf`. A CHAIR run reports `n_nonfinite_steps` per caption:
  if any is non-zero the fp16 arm is measuring its own arithmetic, and the
  fp32 control (`score_precision="fp32"`) has to run before the number is
  read as OPERA's.

## Order of operations

The validation tier sits **before** the table rows in `plan.PLAN`, so it
lands in session 1. That ordering is deliberate: running it last would risk
spending 40 h producing table rows from an implementation that one of these
arms would have shown to be wrong in the first hour.

## V18, V19 and the OPERA protocol arms — what r24 asks before it runs

Written before r24 ran. The baseline audit (docs/PAPER_AUDIT.md, triage
section) found no decoding-rule defect in our compared methods, only protocol
differences never run. Each arm below isolates one, and each states what would
count as the difference not mattering.

**V18 — CausalMM under its own POPE harness** (suffix "Please answer this
question with one word.", `top_p = 1`), adversarial and popular, 3 seeds.
Our CausalMM scores 77.86 on adversarial against the paper's 81.27 (−3.41).

*Prediction: adversarial accuracy rises by at least 1.5 points, with a paired
90 % interval excluding zero.* The mechanism is concrete: without the suffix
the first token can be neither Yes nor No, and the released parser scores such
answers as "yes", which is a bias on a benchmark whose adversarial split is
the hardest. If the rise is under 1.5 points the protocol does not explain the
gap, it is recorded as unexplained, and no further CausalMM arm is run.

**V19 — SID at `cd_alpha = 1.0`**, adversarial, 3 seeds. The release parses
`--cd-alpha 1` and never passes it on, so it ran 0.5; whether the paper's row
used 1.0 cannot be recovered. This is a sweep over a guessed value, not a test
of a stated cause, so it has **no directional prediction**. It is reported as
what α does to SID, and if SID lands within 0.5 of the paper's 81.10 the
result is stated as "consistent with", never "explained by".

**OPERA at its own 10-token protocol, random and popular.** On adversarial
this reproduces the paper's 81.13 exactly. *Prediction: random and popular land
within 0.5 of the paper's 89.27 and 86.80.* If either misses by more, the
"Fox copied OPERA's own numbers" reading is wrong for that split and the
adversarial match was one coincidence.

### Results, r24 (partial) — V19 and the Table 9 cells

r24's session wall and two bugs left half the round unrun (see the next
section); what did run:

**V19 — SID at `cd_alpha = 1.0`, POPE-adversarial, 3 seeds (42–44).** No
directional prediction was made, and none is claimed.

| | seed 42 | seed 43 | seed 44 | mean |
|---|---|---|---|---|
| SID, `cd_alpha = 0.5` (released) | 79.63 | 79.90 | 79.47 | 79.67 |
| SID, `cd_alpha = 1.0` | 80.23 | 81.17 | 80.43 | **80.61** |
| difference | +0.60 | +1.27 | +0.97 | **+0.94** |

The sign agrees on all three seeds. The paper's SID adversarial row is 81.10,
so the gap goes from −1.43 to **−0.49**, inside the 0.5 band the pre-registration
named. Stated as the pre-registration said it must be: **consistent with** the
paper having used `cd_alpha = 1.0`, not explained by it. The value is a guess
the released code makes unrecoverable, and 0.5 is what the release actually ran.

**Table 9, VCD and SID greedy on the two remaining splits** (one deterministic
run each, seed 42):

| | random | popular | adversarial |
|---|---|---|---|
| VCD, ours (paper) | 86.90 (87.97) | 83.23 (85.33) | 76.93 (78.43) |
| SID, ours (paper) | 89.57 (89.33) | 85.93 (86.47) | 80.23 (81.77) |

SID is within 0.54 on random and popular and 1.54 low on adversarial; VCD is
low everywhere (−1.07, −2.10, −1.50), consistently, which is the sign a
protocol difference leaves rather than noise.

### Results, r24 — what did not run, and why

**V18 (CausalMM protocol), six jobs: all died with CUDA out of memory on the
fourth sample.** The failing allocation was 28.00 MiB with 26.81 MiB free, which
is exactly one MLP tensor of a 2 × 633-token prefill (2·633·11008·2 bytes).
The shared-protocol arm ran 3000 samples on the same code, so the margin on GPU
0 is thin or the code regressed; three 20-sample probe jobs in r25 separate the
suffix, `top_p = 1` and the control. V18's prediction stays open.

**OPERA 10-token on random and popular, two jobs: died on `cache.crop(625)`.**
transformers 5.x refuses a positive length ("use a negative integer to remove
that number of tokens"); 4.x reads it as "keep n tokens". Fixed with
`opera.crop_cache_to`, which uses the negative spelling both accept. The
prediction (within 0.5 of the paper's 89.27 and 86.80) stays open.

### Results, r25 and r26 — OPERA's protocol, MMBench baseline, and a regression I merged

**OPERA at its own 10-token protocol: the pre-registered prediction held, to
the digit.** Predicted within 0.5 of the paper on random and popular.

| split | ours | paper's OPERA row |
|---|---|---|
| random | **89.27** | 89.27 |
| popular | **86.80** | 86.80 |
| adversarial | **81.13** | 81.13 |

All three cells match. Fox's Table 1 OPERA row is OPERA run at OPERA's own
10-token harness, not Fox's 1-token one (79.10 / 85.93 / 89.37 on adversarial
/ popular / random), which is why the paper's OPERA looks so much stronger than
OPERA does in the harness the paper says it used. This is the strongest
single-line result about Table 1's compared rows.

**MMBench baseline (sampling), LLaVA-1.5, dev, 3 seeds.** Overall 71.96
(72.29 / 71.99 / 71.60), perception 76.2, reasoning 64.4; every answer parsed
by rule (4377 / 4377 exact on two seeds, one `lead`). The paper's Sampling row
is 63.1 / 63.8 / 62.4. The 9-point gap is probably the protocol: MMBench's
official score is CircularEval (a question counts only if all option rotations
are right), which is stricter than the single pass measured here, and LLaVA-1.5-7B's
published MMBench-dev is in the 60s under it. Only Fox minus baseline is
comparable to Table 11. The Fox and VCD arms did not run (below).

**The OOM in V18, the probes, VCD and Fox on MMBench, and MathVista had one
cause, and it was mine.** The per-GPU log added after r25 showed it: the model
loads balanced (6.50 / 6.65 GiB), the single-pass baseline holds 6.51 GiB after
every sample, and CausalMM's GPU 0 grows **+1.26 GiB per sample** (7.78, 9.04,
10.30, then out of memory on the fourth). Cause: the InstructBLIP port inserted
two helper functions between `@torch.inference_mode()` and `def fox_generate`,
so the decorator moved onto the first helper and `fox_generate` ran with
autograd ON; every forward kept its graph. It shipped in `b233d74`, was merged
into r24, and affected every job that goes through `fox_generate` from then on.
Fixed, with a structural and a behavioural test that fail on the old code.

*Caveat on r24's completed results (V19, Table 9 VCD/SID greedy, SID α=1.0):*
autograd changes memory, not values, and the Fox attention path is custom, so
no numeric change is expected; but this was not verified bit for bit, and the
project's subject is fp16 rounding. Those r24 numbers should be read as
provisional until the same jobs are rerun under the fix.

*InstructBLIP smoke:* the original checkpoint now loads (so a 29.5 GiB download
fits the disk), then died on "no image token" because the repo's
`processor_config.json` names `InstructBlipVideoProcessor` and `AutoProcessor`
followed it. `load_backbone` now uses `InstructBlipProcessor` explicitly,
checked offline to yield 32 image tokens.

### Results, r27 — V18 holds, and V20's first band fails

r27 reran everything that died of the autograd leak. All 22 jobs exited 0; the
per-GPU memory log shows allocation flat after every sample.

**V18 — CausalMM under its own harness (suffix, `top_p = 1`), 3 seeds.**
Prediction: adversarial accuracy rises by at least 1.5 points. **Held, by far.**

| split | shared protocol | own harness | paired difference | paper |
|---|---|---|---|---|
| adversarial | 77.86 | **83.31** | **+5.46** (+5.87, +5.43, +5.07) | 81.27 |
| popular | 84.68 | 85.34 | +0.67 (+0.93, +0.70, +0.37) | 86.63 |

The protocol difference explains the gap and overshoots it: adversarial goes
from 3.41 below the paper to 2.04 above. The mechanism named in the
pre-registration (a first token that is neither Yes nor No scored as "yes" by
the released parser, which is a bias on the hardest split) is consistent with
a gain concentrated on adversarial, but this run does not separate it from
`top_p`; no further CausalMM arm is planned for it. With three seeds the
bootstrap interval [+5.19, +5.72] is too narrow to trust (it cannot exceed the
observed range); the t-interval [+4.78, +6.13] is the honest one and both are
far from zero.

**V20 — Table 11 predictions scored, 3 seeds.**

| # | prediction | observed | verdict |
|---|---|---|---|
| 1 | MMBench Sampling overall in [60, 65] | **71.96** | **falsified** |
| 2 | Fox − Sampling within [−1.0, +1.5] on overall, perception, reasoning | +0.36, +0.55, +0.02 | held |
| 3 | \|VCD − Sampling\| < 1.5 overall | −0.28 | held |
| 4 | MathVista Sampling in [25, 40] and not within 3 of 19.53 | 33.80 | held |
| 5 | \|Fox − Sampling\| < 3.0 on MathVista, interval contains zero | −1.33, t-interval [−2.93, +0.26] | held on the t-interval; the bootstrap over three seed differences ([−1.93, −0.73]) would exclude zero, which at n = 3 is not trustworthy |
| 6 | unparsed < 2% (MMBench), coverage > 90% (MathVista) | 0.0%, 98.2–99.6% | held |

**Prediction 1 failed, and its own note says what that implies**: "a value
outside the band means the prompt or the extractor is not doing what §3.17
says". The extractor parses every answer (4377 exact, 1 lead), so the likelier
reason is the protocol: MMBench's official score is CircularEval, which counts a
question right only if every option rotation is right, and is much stricter than
a single pass. LLaVA-1.5-7B's published dev score under it is in the low 60s.
That is an explanation, not a result; it is tested by running CircularEval on
one arm per method (V20b below: implemented, not yet run). Until then **only differences are comparable
to Table 11**, and the differences reproduce in sign and are smaller:

| | ours | paper |
|---|---|---|
| Fox − Sampling, overall | +0.36 | +0.7 |
| Fox − Sampling, perception | +0.55 | +0.8 |
| Fox − Sampling, reasoning | +0.02 | +0.3 |
| VCD − Sampling, overall | −0.28 | −0.4 |
| Fox − VCD, overall | +0.64 | +1.1 |

MathVista runs the other way (−1.33 against the paper's +0.63) and is not
resolved at this size.

## V20b — Table 11 under CircularEval: does the MMBench level move to ~63?

Written before any run. **Implemented, not run, no round frozen.** Plan target
`table11_mmbench_circular`: `sampling`, `fox` and `vcd` on `mmbench_circular`
(MMBench dev, every question asked once per cyclic rotation of its options),
**seed 42 only**. One seed is enough for the question asked, which is whether
the *level* moves by about nine points; the single-pass seed-to-seed spread was
a few tenths of a point. It does **not** resolve arm differences (see 4).

**What the benchmark is** (`DEVIATIONS.md` §3.22). The Hub's
`lmms-lab/MMBench_EN` dev rows are single-order (4377 rows, `index` unique per
row, checked by `fetch_mmbench.py` on the real split), not pre-rotated, so the
rotations are built here: a question with N options is asked N times, option
list `new[j] = old[(j + k) % N]` relabelled A, B, C..., the gold letter
following the answer's position. A question scores 1 only if all N rotations
are answered correctly. The scorer raises on any question with a missing
rotation, on an empty run and on an unknown category, and reports the circular
score beside the single-pass accuracy of the same run (rotation 0 only, which
is the single-pass question as asked) and the per-rotation accuracy.

**Cost, ESTIMATE.** Rows = the sum of the questions' option counts, which was
not known when this was written (no network). `plan.N_SAMPLES` uses the upper
bound 4 x 4377 = 17508 rows, so the figures are ceilings: Sampling about
17508 x 0.68 s = 3.3 GPU-h, Fox about 17508 x 1.25 s = 6.1 GPU-h, VCD like Fox,
about 15.5 GPU-h in total at the bound. The per-row seconds are the unmeasured
MMBench estimates of `plan.COST_S`; the true row count (and so the cost) is
lower by the share of 2- and 3-option questions.

### Pre-registered predictions

Priors from published LLaVA-1.5 CircularEval numbers (low 60s) and from the
size of the effect (circular is a conjunction of N answers), **not from any
run of ours**. Each can be falsified by one number from the single-seed run.

1. **Level.** `sampling` circular overall is in **[58.0, 68.0]**. This
   is the test of the V20 explanation: held means the 9-point gap to Table 11's
   63.1 is plausibly the protocol; above 68 or below 58 means CircularEval does
   *not* by itself explain it, and the next suspects are the prompt (hints,
   option formatting), the split (`dev` vs the server-scored `test`) and
   sampling at T=1. A sharper reading, not the pre-registered band: within 3
   of 63.1 is a close match, not just a plausible one.
2. **The drop.** Single-pass accuracy of the same run (rotation 0) minus its
   circular overall is in **[4.0, 14.0]** points. (The single-pass figure
   should be near the 71.96 of V20, within its sampling noise; if it is not,
   something differs from the V20 runs and nothing else here can be read.)
3. **Perception vs reasoning.** Circular perception minus circular reasoning
   is **positive** for `sampling` (single-pass: +11.7).
4. **Differences, one seed.** `fox - sampling` circular overall in
   **[-2.0, +2.5]** and `|vcd - sampling|` below **2.5**. One seed cannot
   resolve the paper's +0.7 (a single circular run's standard error is
   roughly 0.7-0.8 points over 4377 questions), so no sign is claimed and no
   conclusion about Fox is drawn from this run; it bounds the arms only.
5. **Extraction.** Unparsed rotations below **2%** for every arm. More means
   the rules do not fit a rotated option order; change them and record it
   before reading anything else.

**What would change what we conclude.** Prediction 1 held: the level gap in
`PAPER_AUDIT.md` is attributed to CircularEval (explained, with this run as
evidence), and only then. Prediction 1 failed: the level stays unexplained, and
the "differences only" reading of Table 11 stands.

## V21. verify-r31: code của repo không làm đổi kết quả đã lưu; chênh lệch đến từ host (2026-11-25)

Phiên `verify-r31` (zip `fox_smoke_ab8e62d_s5.zip`) chạy lại 4 job greedy POPE-adversarial (200 mẫu) ở HEAD và ở hai commit cũ (`1e9901e`, `a8ac2e5`) trong cùng một session, rồi so từng bit với record đã lưu trong `results/runs`.

| Job | HEAD vs lưu trữ (số output khác / 200) | HEAD vs commit cũ |
|---|---|---|
| Sampling | 2 | giống hệt |
| Fox | 6 (d_t_max đổi ở 200/200 mẫu) | giống hệt |
| VCD | 10 | giống hệt |
| SID | 1 | giống hệt |

Kết luận: cả ba commit cho cùng một kết quả trên cùng một host, nên các sửa đổi code (autograd, mask, cache_position, last-row-only) không đổi kết quả greedy. Phần khác với bản lưu là do host (phiên bản transformers/torch và số học fp16 của image Kaggle hiện tại). Mức lệch là 0.5–5% số output (1–10/200), lớn nhất ở VCD. Kết quả r24 (SID α=1.0, Table 9 VCD/SID) vẫn dùng được, kèm ghi chú nhiễu host cỡ vài điểm phần trăm trên 200 mẫu. Session báo `failed` vì script thoát khác 0 khi có job không giống bản lưu, không phải vì crash.

### V20b result (r33, 2026-11-26): Sampling and VCD scored, Fox not finished

`sampling` and `vcd` on `mmbench_circular` ran to the full 16864 rotation rows
(4377 questions), seed 42. `fox` stopped at 15442 of 16864 rows when its
session hit the ~9.8 h limit (the 1422 left are in a later round), so the
Fox-dependent parts of prediction 4 are **not scored**.

| | Sampling | VCD | paper (Table 11) |
|---|---|---|---|
| circular overall | **58.05** | 59.24 | 63.1 (Sampling) |
| circular perception / reasoning | 63.17 / 48.92 | 64.24 / 50.32 | |
| single-pass (rotation 0) overall | 71.01 | 71.26 | |
| per-rotation accuracy overall | 71.42 | 71.71 | |
| unparsed rotations | 1 (0.006 %) | 1 | |

1. **Level in [58.0, 68.0]: held, at the very edge.** 58.05 is 0.05 above the
   lower bound and 5.05 below the paper's 63.1, so it is *not* the "within 3 of
   63.1" close match. CircularEval moves our level the right way and
   overshoots: the paper's 63.1 sits between our single-pass 71.0 and our
   circular 58.1.
2. **Drop in [4.0, 14.0]: held.** 71.01 - 58.05 = **12.95**, near the upper
   end. Single-pass 71.01 is 0.95 under V20's 71.96 (within the sampling noise
   the prediction allowed).
3. **Perception - reasoning positive: held.** +14.25 circular (+11.7 single-pass).
4. **Differences, VCD half only:** |VCD - Sampling| = 1.19, under 2.5: held.
   Fox - Sampling: not scored.
5. **Unparsed below 2 %: held** (0.006 %).

What this does and does not settle. Under the rule written above, prediction 1
held, so the level gap is attributed to the protocol (CircularEval) **in part**:
the direction and rough size are right, the landing point is 5 points low. What
is left unexplained is therefore a gap of the opposite sign (ours below the
paper's), which points at the prompt, option formatting or sampling at T=1 for
this arm, not at CircularEval. We make no claim about which.

## V22 — Table 10, Qwen3-VL POPE with the one-word suffix (r39, 2026-11-28)

Not pre-registered: the arm was added **after** the bare-question runs showed
Qwen3-VL Sampling at 67.8 (paper 86.43) and 902 of 3000 answers equal to the
single token "Based" (DEVIATIONS 3.25). The diagnosis made one prediction that
could fail: if the truncated "Based on the image ..." answers are the gap, adding
"Please answer this question with one word." should bring Sampling to the
paper's level without any other change.

| POPE-Adversarial, 3 seeds | bare question (r32-r37) | one-word suffix (r39) | paper |
|---|---|---|---|
| Sampling accuracy | 67.79 | **87.32** (87.43, 87.13, 87.40) | 86.43 |
| Fox accuracy | 69.84 | **86.89** (86.90, 86.77, 87.00) | 87.03 |
| Fox - Sampling | +2.05 | **-0.43** (-0.53, -0.36, -0.40) | +0.60 |
| Sampling F1 | 74.9 | 87.00 | 85.90 |
| Fox F1 | 76.1 | 86.54 | 86.57 |
| yes ratio (Sampling) | 0.79 | 0.47 | n/a |
| unparsed | 0 | 0 | |

* **The level is explained.** With the suffix the answers are "no" 1579 / "yes"
  1421 (seed 42), no unparsed, and Sampling lands 0.9 above the paper. The 18-point
  gap was the prompt, not the model or the harness. Caveat: the suffix was chosen
  after seeing the gap, so this confirms the diagnosis; it does not validate the
  paper's prompt, which is not stated.
* **The Fox effect does not reproduce.** Fox - Sampling is negative on all three
  seeds, mean -0.43 (90% t-interval about [-0.58, -0.28]), against the paper's
  +0.60. The +2.05 under the bare question was an artefact of the truncation
  (Fox moved the "Based" rate), not a gain. The effect is small and the opposite
  sign; at three seeds and 3000 questions we do not claim more than "no benefit
  found on this backbone under this prompt".
* InternVL3 (about 6% truncated answers under the bare question) is not re-run
  with the suffix (its Fox POPE costs about 5.5 h per seed); its Table 10 rows
  stay as measured and carry the same caveat.

### V20b, Fox arm scored (2026-11-28): prediction 4 fails

The Fox CircularEval run is now complete (16864 rotation rows; r33 wrote 15442, the
other 1422 came from r37 session 9 and were merged by `sample_id`, so the file is the
union of two sessions' draws, not one run). Seed 42.

| | Sampling | VCD | Fox |
|---|---|---|---|
| circular overall | 58.05 | 59.24 | **61.34** |
| single-pass overall (rotation 0) | 71.01 | 71.26 | 72.22 |

* **Prediction 4 fails.** It said `fox - sampling` circular overall lies in [-2.0, +2.5];
  it is **+3.29**. `|vcd - sampling|` = 1.19 still holds (below 2.5).
* This is one seed and the run is a two-session union; a single circular run's
  standard error is about 0.7-0.8, so +3.29 is about four of them. We do not claim
  the effect is real from one seed, but the prediction was falsifiable and it failed.
* Direction: positive and larger than the single-pass +1.21 and the paper's +0.7
  (63.8 vs 63.1). Under the 3-seed single-pass runs Fox - Sampling is +0.36 (72.32 vs 71.96).

## V23 — OPERA on CHAIR, the full 500 captions (r34, r38, r41, r42, r43; 2026-11-29)

The rollback implementation (DEVIATIONS 3.13) ran as five chunks on one run file
(seed 42, greedy, 512 tokens). Chunk 3's first attempt (r39 session 2) hung and was
re-run in r41; each chunk took 144 to 154 minutes per 100 captions, against the
planner's 8.1 h upper bound.

| captions scored | CHAIR_S | CHAIR_I |
|---|---|---|
| 200 | 49.50 | 12.84 |
| 300 | 53.33 | 14.60 |
| 400 | 51.75 | 14.10 |
| **500** | **51.20** (95% [46.8, 55.6]) | **14.24** |
| paper (Table 2) | 49.00 | 13.52 |

Recall 78.08%, mean caption 101.6 words. The paper's 49.00 lies inside our interval; our
point estimate is 2.2 points higher on CHAIR_S and 0.7 on CHAIR_I. One seed, and the
500 val2014 images are not the paper's (they are not named; CHAIR_S moves 5.20 points
across draws of them), so the 2.2-point difference is smaller than the image-set
uncertainty and we do not read it as a gap. Running 200, 300, 400 and 500 in sequence
showed the estimate wandering by 3.8 points, which is the sampling noise of a
partial run.
