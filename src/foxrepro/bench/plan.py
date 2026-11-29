"""The reproduction target matrix, what is done, and what to run next.

The paper prints 15 tables and 22 figures. This module encodes which of those
this hardware can actually reproduce, tracks progress by scanning the run
files on disk, and emits the next batch of commands that fits a stated GPU-hour
budget. It exists because the work spans many Kaggle sessions and nothing else
remembers where it got to.

Honest feasibility, on 2x Tesla T4 16 GB with a 30 GPU-h weekly quota
---------------------------------------------------------------------
REPRODUCIBLE, and planned here:

=====================================  ======================================
Table 1 / 8 (POPE accuracy and F1)     LLaVA-1.5 column; same runs serve both
Table 2 (CHAIR)                        LLaVA-1.5 column
Table 9 (greedy control)               same runs with --decoding greedy
Table 6 (latency)                      nearly free; already measured per record
Table 7 (alpha ablation)               POPE sweep over alpha
Table 3 (recent backbones)             Qwen3-VL-8B and InternVL3-8B are both
                                       ~16 GB fp16 and HF-native, so they fit
                                       sharded. Needs a loader generalisation.
Figures 3, 7, 12, 13, 14               diagnostic only -- one forward pass per
                                       sample, no generation, so cheap
Figure 1a                              same data as Figure 12
Figure 8 (random vs diagnosed heads)   ran in r6 at the released K; r15
                                       sweeps K, which is the figure's axis
Figure 9 (k / tau_JS / beta)           500 COCO samples, as the paper states
Figure 19 (JSD gating)                 mode=off vs always-intervene
Tables 4, 13, 14, 15                   temporal anchors, prior source, fusion
                                       rule, auto layer window
=====================================  ======================================

NOT REPRODUCIBLE here, and why -- stated so the report can say so plainly
rather than leaving a hole:

=====================================  ======================================
Table 1/2/8/9, InstructBLIP column     PORTED, not yet run (DEVIATIONS 3.16):
                                       the repo's SECOND intervention copy,
                                       which drops m_sys and uses layers 4-10
                                       with k=0.4, as `fox_instructblip`.
                                       Jobs: table1_/table2_instructblip.
Table 1/2/8/9, Shikra column           Shikra's checkpoint has no maintained
                                       HF conversion, and the released code
                                       identifies its visual span by the magic
                                       numbers img_s==33 and img_e==290.
Figure 5 (MME)                         Needs the MME dataset; the Fox release
                                       ships no MME script at all despite
                                       reporting MME results.
Figure 6 (GPT-4V judge)                Needs a paid OpenAI API key. The
                                       protocol is in Appendix C.3 if funded.
MMBench / MathVista (Table 11)         Harness written (V20), no run yet. MathVista
                                       is its multiple-choice subset with a
                                       rule-based extractor (DEVIATIONS.md).
Figures 16, 17                          Sensitivity on InstructBLIP / Shikra.
ICD, SID, OPERA, CausalMM baselines    Each needs its upstream repo. The Fox
                                       release has only a FastV skeleton for
                                       SID, argparse flags for OPERA, and runs
                                       "VCD" through its own fusion.
=====================================  ======================================

So roughly two thirds of the paper's numbers are in reach, the LLaVA-1.5
column of every main table among them, plus every mechanism ablation -- which
is where this reproduction's own contribution lies.

Cost model
----------
Measured on the host, not guessed: 1.315 s per POPE sample for a single-branch
method (608-token prefill, one generated token, sharded across 2x T4). POPE is
prefill-bound, so a dual-branch method runs at batch 2 and roughly doubles it.
CHAIR is decode-bound at ~100 generated tokens per caption. Diagnostic-only
passes generate nothing and cost about one prefill.

Re-measure with ``--calibrate`` once real runs exist; the estimates below are
scaled from that single number and will drift.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from foxrepro.storage import (
    BENCHMARK_SPLITS, CHAIR_DRAWS, MAX_NEW_TOKENS_DEFAULT,
    MMBENCH_CIRCULAR_ROWS, RunKey, paths,
)
from foxrepro.data.loaders import DEFAULT_TEMPLATE_IDS

__all__ = [
    "Job", "PLAN", "measured_cost", "scan_progress", "next_jobs", "render_plan",
    "partition_jobs", "partition_by_priority", "pair_key", "pending_jobs",
    "ingest_runs", "archive_runs", "DUAL_BRANCH", "SPLIT_BRANCH",
    "BEAM_SEARCH", "method_from_filename",
]

#: Seconds per sample on 2x T4 with LLaVA-1.5-7B fp16 sharded. Measured, not
#: scaled: these are session 1 round r2's wall times divided by the sample
#: count (logs/_job_times_r2.tsv). The earlier figures were extrapolated from
#: one short probe and ran 2.5x high on POPE, which inflated the whole plan.
#:
#: POPE is a 625-token prefill and 1 token out, so it is prefill-bound and the
#: second branch roughly doubles it. CHAIR decodes ~120 tokens, and there the
#: two branches batch, so dual costs well under 2x.
#: ``split`` is the two-sequential-passes shape: ICD's negative branch has its
#: own token sequence, so the rows cannot share a batch and the weights are
#: read twice per token. Costed at 2x single on CHAIR rather than the batched
#: dual's 1.33x. On POPE, which is prefill-bound, batching already buys little
#: and the two shapes land in the same place.
COST_S: Dict[Tuple[str, str], float] = {
    ("pope", "single"): 0.55,     # 27.3 min / 3000
    ("pope", "dual"): 1.10,       # 55.1 min / 3000
    ("pope", "split"): 1.10,      # prefill-bound; batching saves nothing here
    ("chair", "single"): 8.2,     # 68.4 min / 500
    ("chair", "dual"): 10.9,      # 90.6 min / 500
    ("chair", "split"): 16.4,     # estimated: 2x single, no batching to share
    ("diag", "single"): 0.55,     # one prefill, no generation
    # MME is one generated token on one image -- exactly POPE's shape -- so
    # it inherits POPE's numbers until its own runs calibrate them. The
    # prompts are a little longer, so these are a floor, not a promise.
    ("mme", "single"): 0.55,
    ("mme", "dual"): 1.10,
    ("mme", "split"): 1.10,
    # MMBench dev and MathVista-MC. ESTIMATES, not measurements: no run of
    # either exists yet. Derived from the two measured anchors -- MME at one
    # token, 0.579 s single and 1.105 s dual (docs/VALIDATION.md V17) -- plus
    # a decode step priced from CHAIR, ((8.2 - 0.55) / ~120 tokens) = 0.064 s
    # single and 0.082 s dual per generated token.
    #   MMBench: the letter plus EOS is ~2 tokens, and hint passages add some
    #     prompt: 0.579 * 1.05 + 0.064 = 0.67, 1.105 * 1.05 + 0.082 = 1.24.
    #   MathVista: the prompt asks for a letter "at the end", so some answers
    #     reason first; at an assumed mean of 6 tokens that is 0.96 / 1.60,
    #     rounded up to 1.2 / 2.0 for the tail (the cap is 64 tokens).
    # `plan --calibrate` replaces these once a session has run.
    ("mmbench", "single"): 0.68,
    ("mmbench", "dual"): 1.25,
    ("mmbench", "split"): 1.25,
    # CircularEval is the same per-row work as the single pass (one prompt,
    # a letter), so it inherits MMBench's per-ROW estimates; its cost differs
    # only through the row count (N_SAMPLES). MEASURED in r33 over 16864 rows
    # on a T4: Sampling 206 min = 0.73 s/row, Fox 1.47 s/row (the log's
    # 0.68 samples/s). The MMBench estimate above (1.25 dual) under-priced Fox
    # by 15% and the 6.9 h job was cut by the ~9.8 h session limit.
    ("mmbench_circular", "single"): 0.73,
    ("mmbench_circular", "dual"): 1.47,
    ("mmbench_circular", "split"): 1.47,
    ("mathvista", "single"): 1.2,
    ("mathvista", "dual"): 2.0,
    ("mathvista", "split"): 2.0,
    # No ("*", "beam") entry on purpose: OPERA is the one shape whose cost
    # scales with the generation length, so it is not a flat per-sample
    # number -- see BEAM_COST_S and Job.est_seconds.
    #
    # MEASURED, r13 session 1: 3000 samples in 2119.1 s. The estimate here was
    # 1.2 s, reasoning that eager attention's [1, 32, Q, Q] fp32 materialisation
    # and extra fp32 softmax per layer would roughly double the 0.55 s SDPA
    # prefill. Eager actually costs 28% more, not 100% -- at Q ~ 620 the
    # quadratic term is still small next to the projections and the MLP. The
    # estimate was 1.7x high, which is the safe direction, but it is the second
    # time a hand-reasoned multiplier on this table has been wrong by more than
    # half (see BEAM_COST_S), so prefer one cheap measured job over arithmetic.
    ("pope", "diagnose"): 0.71,    # 35.3 min / 3000
    # Still unmeasured. A diagnose pass generates nothing, so the bill is one
    # prefill and the 576 image tokens dominate Q in both benchmarks; CHAIR's
    # prompt is the only difference and it is a few tokens. Hence POPE's number
    # rather than CHAIR's 8.2 s, which is almost entirely generation.
    ("chair", "diagnose"): 0.71,
}

#: OPERA's cost, split because it is the only arm where ``max_new_tokens``
#: changes the bill: one prefill at ``num_beams`` rows, then
#: ``max_new_tokens x (1 + num_attn_candidates)`` decode forwards, also at
#: ``num_beams`` rows.
#:
#: MEASURED, and the two unknowns are solved from two lengths rather than
#: estimated. The first guess -- 1.1 s prefill, 0.04 s forward, from FLOPs and
#: weight bandwidth -- fits the 1-token arm (1.34 predicted, 1.116 measured)
#: and is 2.2x WRONG at 10 tokens: it predicted 2.9 h for `opera_protocol`,
#: which took 5.2 h. Two measurements determine both constants exactly:
#:
#:     prefill + 6  * forward = 1.116   (the 1-token arms, pope/beam)
#:     prefill + 60 * forward = 6.235   (opera_protocol, 18706 s / 3000)
#:
#: giving forward = 0.0948 s, 2.4x the FLOP estimate. The prefill is cheaper
#: than guessed and the decode forwards far dearer, which is what sharding
#: across two T4s does: each of the six forwards per step crosses PCIe twice
#: and is latency-bound, not bandwidth-bound. Any arm whose length differs
#: from these two is an extrapolation on a line through two real points.
BEAM_COST_S: Dict[str, float] = {
    "prefill": 0.5472,
    "forward": 0.0948,
}

N_SAMPLES: Dict[Tuple[str, str], int] = {
    ("pope", "random"): 3000,
    ("pope", "popular"): 3000,
    ("pope", "adversarial"): 3000,
    ("chair", "val2014_500"): 500,
    **{("chair", d): 500 for d in CHAIR_DRAWS},
    # The whole released test split. NOT splittable by subtask: the MME
    # score is a SUM over fourteen subtasks, so a partial set of jobs would
    # produce a total that silently means something else.
    ("mme", "test"): 2374,
    # Table 11. MMBench dev as released on the Hub (4377 rows; `test` has no
    # answers). MathVista is the multiple-choice subset only, a fixed random
    # 500 of its 540 testmini MC rows (storage.MATHVISTA_SUBSET_SEED).
    ("mmbench", "dev"): 4377,
    # CircularEval rows: one per (question, rotation). UPPER BOUND, ESTIMATE:
    # 4 x 4377, i.e. every question at four options. The true count is the
    # sum of the questions' option counts and was not available when this was
    # written (no network); the loader reads it from the manifest. The cost of
    # these jobs is therefore a ceiling, not a measurement.
    ("mmbench_circular", "dev"): MMBENCH_CIRCULAR_ROWS,
    ("mathvista", "testmini_mc500"): 500,
}

#: The backbone every Job runs on unless it says otherwise. It was a literal in
#: ``run_key`` and ``command`` until a second backbone existed.
LLAVA_MODEL_ID = "llava-hf/llava-1.5-7b-hf"

#: InstructBLIP-vicuna-7b, the public original. A pre-cast fp16 copy
#: (docs/DEVIATIONS.md 3.10) would save each session a 29.5 GiB download, but
#: ``kietnt0603/instructblip-vicuna-7b-fp16`` was created and never populated
#: (smoke-r27 found it empty), so runs load the original, and
#: ``from_pretrained(dtype=fp16)`` performs the same cast at load. The two ids
#: give different run files, so changing this constant starts a fresh set of
#: runs, by design.
INSTRUCTBLIP_MODEL_ID = "Salesforce/instructblip-vicuna-7b"

#: The two recent backbones of paper Table 10 / Table 3 (appendix D.1). Both
#: passed the real-GPU smoke (smoke-r29): load, patch reaches the decoder,
#: contiguous image span (196 / 256 tokens at the smoke image; dynamic).
QWEN3VL_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
INTERNVL3_MODEL_ID = "OpenGVLab/InternVL3-8B-hf"

#: Shikra-7B is not a checkpoint anyone can load: the Hub holds a DELTA that
#: must be added to ``huggyllama/llama-7b``. A session does that merge itself,
#: in RAM, from these two public repos (``fox/shikra.py``; docs/DEVIATIONS.md
#: 3.20), so the id a run records is the delta's and the base is recorded in
#: the run's provenance. Nothing is hosted, which keeps the licensing question
#: of 3.10 closed.
SHIKRA_MODEL_ID = "shikras/shikra-7b-delta-v1-0708"

#: Short tag put into ``job_id`` for a non-default backbone, so two backbones
#: never share an id and the ids of every existing job stay as they were.
BACKBONE_TAGS: Dict[str, str] = {
    INSTRUCTBLIP_MODEL_ID: "ib",
    QWEN3VL_MODEL_ID: "q3vl",
    INTERNVL3_MODEL_ID: "ivl3",
    SHIKRA_MODEL_ID: "sk",
}

#: Methods that are the InstructBLIP ports (``bench/methods.py``). They are
#: separate NAMES, not ``fox`` on another ``model_id``, so no aggregation that
#: groups by method can pool InstructBLIP's H_vis-only Fox with LLaVA's.
INSTRUCTBLIP_METHODS = frozenset({
    "sampling_instructblip", "fox_instructblip",
    # DEVIATIONS 3.23: the compared baselines that are well-defined there.
    "vcd_instructblip", "icd_instructblip"})

#: Methods that are the Shikra ports (``bench/methods.py``); own names for the
#: same reason as the InstructBLIP pair: ``fox_shikra`` runs layers 3-10,
#: k=0.4, tau_js=0.2 where ``fox`` runs 2-15, 0.35, 0.15.
SHIKRA_METHODS = frozenset({"sampling_shikra", "fox_shikra"})

#: ESTIMATES, NOT MEASUREMENTS, replaced by ``--calibrate`` once a Shikra run
#: exists (``measured_cost`` buckets it apart). Arithmetic on token counts, as
#: for InstructBLIP: the prompt is ~33 + 258 + ~15 = ~306 tokens against
#: LLaVA's ~620, and CLIP ViT-L/14 at 224 px reads 257 tokens against 577 at
#: 336 px, so POPE (prefill-bound) is taken at 0.6, with the fixed costs
#: (cross-GPU hops, sampling) keeping it well above the 0.5 token ratio.
#: CHAIR is decode-bound and a decode step reads the same 7B decoder: 0.95.
#: NOT included: the once-per-session cost of fetching ~26.7 GiB and merging
#: the delta, which is paid by whichever session loads Shikra first and is
#: not per-sample at all.
SHIKRA_COST_FACTOR: Dict[str, float] = {"pope": 0.6, "chair": 0.95}

#: Methods that take ``--mode`` / ``--logit-dtype``.
#: Table 10 ports: separate NAMES for the same reason as InstructBLIP's.
RECENT_BACKBONE_METHODS = frozenset({
    "sampling_qwen3vl", "fox_qwen3vl", "sampling_internvl3", "fox_internvl3",
    # DEVIATIONS 3.27: the compared baselines, ported without a GPU run.
    "vcd_qwen3vl", "sid_qwen3vl", "vcd_internvl3", "sid_internvl3"})

FOX_METHODS = frozenset({"fox", "fox_instructblip", "fox_qwen3vl",
                         "fox_internvl3", "fox_shikra"})

#: ESTIMATE, A GUESS. Both are ~8B decoders (Qwen3-VL-8B: 36 layers; InternVL3-
#: 8B: a Qwen2.5-7B decoder), so the T4x2 footprint is taken to be LLaVA's and
#: the per-sample costs are LLaVA's unchanged (factor 1.0). The unknowns point
#: both ways: more image tokens per sample (InternVL3 tiles, 256 per tile;
#: Qwen3-VL scales with resolution) make prefill dearer than LLaVA's fixed
#: 576, while a smaller decoder KV (GQA) makes decode a bit cheaper. Replace
#: with ``--calibrate`` after one measured job; ``measured_cost`` buckets these
#: apart from LLaVA.
RECENT_BACKBONE_COST_FACTOR: Dict[str, float] = {"pope": 1.0, "chair": 1.0}

#: MEASURED in r32-r35 on a T4x2 (actual / the LLaVA-priced estimate): the
#: guess above was 3-6x too low, and a 9.7 h session limit cut the jobs it
#: mispriced. Qwen3-VL POPE: Sampling 25.4 min vs 27.5, Fox 40.1 vs 55.0.
#: Qwen3-VL CHAIR: Sampling 254.9 vs 68.3 (3.7x), Fox 263.5 / 315.5 vs 90.8
#: (3.2x). InternVL3 POPE Fox: 335 min vs 55 (6.1x; 0.15 samples/s, tiles).
#: InternVL3 Sampling POPE and InternVL3 CHAIR have NO measurement yet and take
#: the factor of their nearest measured neighbour (a guess, so over- rather
#: than under-priced).
RECENT_BACKBONE_METHOD_COST_FACTOR: Dict[Tuple[str, str], float] = {
    ("sampling_qwen3vl", "pope"): 0.92,
    ("fox_qwen3vl", "pope"): 0.73,
    ("sampling_qwen3vl", "chair"): 3.73,
    ("fox_qwen3vl", "chair"): 3.19,
    ("sampling_internvl3", "pope"): 6.1,
    ("fox_internvl3", "pope"): 6.1,
    ("sampling_internvl3", "chair"): 3.7,
    ("fox_internvl3", "chair"): 3.2,
    # VCD and SID on the same backbones (DEVIATIONS 3.27). Never run: priced as
    # their Fox dual-branch twin, which is the same two-row decode, so a guess
    # again, and InternVL3 SID (an extra [2,1,Q,K] mask per layer on 3.3k-token
    # prompts) is the arm most likely to cost more than this.
    ("vcd_qwen3vl", "pope"): 0.73, ("sid_qwen3vl", "pope"): 0.73,
    ("vcd_qwen3vl", "chair"): 3.19, ("sid_qwen3vl", "chair"): 3.19,
    ("vcd_internvl3", "pope"): 6.1, ("sid_internvl3", "pope"): 6.1,
    ("vcd_internvl3", "chair"): 3.2, ("sid_internvl3", "chair"): 3.2,
}

#: ESTIMATES, NOT MEASUREMENTS. Multipliers on LLaVA's per-sample cost for the
#: same (benchmark, branches), to be replaced by ``--calibrate`` once an
#: InstructBLIP run exists (``measured_cost`` buckets InstructBLIP apart from
#: LLaVA for exactly that reason). Reasoning, which is arithmetic on token
#: counts and not a timing: POPE is prefill-bound, and InstructBLIP's prefill
#: is ~36 text tokens plus 32 image tokens through the 7B decoder, against
#: LLaVA's ~620, but it adds a ViT-g/14 (~1B parameters over 257 patches) and
#: the Q-Former. So the 7B-decoder FLOPs fall about 15x and the fixed costs
#: (vision tower, cross-GPU hops, sampling) stay: 0.5 is deliberately high.
#: CHAIR is decode-bound at up to 512 tokens and a decode step reads the same
#: weights whichever backbone, so only the smaller KV cache helps: 0.9.
#: This table has already been wrong by more than half twice (see BEAM_COST_S);
#: prefer one cheap measured job to trusting it.
INSTRUCTBLIP_COST_FACTOR: Dict[str, float] = {"pope": 0.5, "chair": 0.9}

#: Methods that run two forward branches per token as rows of one batch.
#: ``mode="off"`` does NOT take a method out of this set: it disables the head
#: edit and keeps the second branch, which is the point of that control.
DUAL_BRANCH = frozenset({"fox", "vcd", "sid", "causalmm", "vcd_fox_fusion",
                         "fox_instructblip", "fox_qwen3vl", "fox_internvl3",
                         "fox_shikra", "vcd_instructblip",
                         "vcd_qwen3vl", "sid_qwen3vl",
                         "vcd_internvl3", "sid_internvl3"})

#: Methods whose two branches cannot be batched, so the weights are read twice
#: per token. ICD disturbs the instruction, so the sequences differ in length.
SPLIT_BRANCH = frozenset({"icd", "icd_instructblip"})

#: Methods that run a beam search: ``num_beams`` rows plus
#: ``num_attn_candidates`` speculative forwards per step. A different cost
#: shape from either branch count, and the only one whose cost scales with
#: ``max_new_tokens``.
BEAM_SEARCH = frozenset({"opera"})

#: ``--num_attn_candidates``: how many speculative forwards each step pays
#: for, on top of the main one.
OPERA_N_CANDIDATES = 5

#: Samples per chunk of OPERA's CHAIR run. 100 x 291.8 s = 8.1 h at the
#: 512-token upper bound, which leaves room in a 10 h session for the model
#: load and the final pack; 125 (four chunks) would be 10.1 h and be deferred.
OPERA_CHAIR_CHUNK = 100

#: What docs/PAPER_AUDIT.md calls "40.5 GPU-hours": 500 captions, every one
#: running the full 512 tokens. A bound, not a measurement.
OPERA_CHAIR_UPPER_BOUND_H = 40.5


@dataclass(frozen=True)
class Job:
    """One generate invocation, and which paper artefact it feeds."""

    target: str                      # e.g. "table1", "fig9"
    method: str
    benchmark: str
    split: str
    decoding: str = "sampling"
    mode: str = "as_implemented"
    system_prompt_id: str = "llava_v1"
    wrapper_id: str = "released"
    prompt_template_id: Optional[str] = None   # None -> faithful default
    logit_dtype: str = "native"
    gamma: Optional[float] = None
    k: Optional[float] = None
    tau_js: Optional[float] = None
    alpha: Optional[float] = None
    #: Figure 9's third axis. Already in VARIANT_FIELDS, so the run file
    #: reflects it; it just had no way of being set from the plan.
    beta: Optional[float] = None
    #: Table 15. "2-13" is what the PAPER says the window is; "2-15" is what
    #: the code does, and is the default, so this is only ever set to the
    #: paper's value.
    intervention_layers: Optional[str] = None
    seed: int = 42
    limit: Optional[int] = None
    #: Chunked jobs: how many records of THIS job's run file earlier chunks
    #: are expected to have written. ``limit`` is cumulative (``generate``
    #: stops once the file holds ``limit`` records), the run file does not
    #: depend on either, and resume is keyed on the file -- so a job too long
    #: for one session is written as several jobs on the same file with
    #: growing ``limit``, each with ``resume_from`` = the previous one's. It
    #: only changes the COST (a chunk pays for ``limit - resume_from``
    #: samples, not ``limit``) and READINESS (a chunk whose predecessors have
    #: not landed is not scheduled: it would redo their work, cumulative
    #: ``limit`` and all). See ``Job.chunk_samples`` and ``_ready_chunks``.
    resume_from: int = 0
    #: Overrides the per-benchmark default. OPERA is the only user: its own
    #: harness generates 10 tokens on POPE where ours generates 1, and with
    #: beam search that is not a cosmetic difference -- the search optimises
    #: the whole sequence, so the first token it picks depends on how many
    #: follow. It is in VARIANT_FIELDS, so the run file reflects it.
    max_new_tokens: Optional[int] = None
    #: A validation arm rather than a table row; see storage.CONTROL_ARMS.
    control: Optional[str] = None
    #: Table 14 / Figure 19. None is the released hybrid rule of Eq. 7, so
    #: this is only ever set to one of the paper's two other rows. Optional
    #: in the run key, so the 241 existing runs keep their file names.
    fuse_strategy: Optional[str] = None
    #: Tables 4 and 12. None is the released single anchor.
    anchor: Optional[str] = None
    #: Nucleus cutoff. None is the shared protocol's 0.9; CausalMM's own
    #: harness runs 1.0, which is the only reason this is ever set.
    top_p: Optional[float] = None
    #: Which checkpoint. The default is LLaVA-1.5, which is what every job in
    #: the archive ran, so nothing about an existing job's run key, command or
    #: ``job_id`` changes. It was ALREADY part of the run key (as a literal);
    #: this only makes it settable.
    model_id: str = LLAVA_MODEL_ID
    note: str = ""

    def template_id(self) -> str:
        """The faithful default unless the job overrides it.

        ``pope_v0_raw`` sends the POPE question verbatim, which is what the
        release does; ``pope_v1`` appends the "single word or phrase"
        instruction and is an ablation.
        """
        if self.prompt_template_id:
            return self.prompt_template_id
        return DEFAULT_TEMPLATE_IDS[self.benchmark]

    def job_id(self) -> str:
        """Stable, readable identifier used in the frozen plan and the
        calibration TSV. Derived from the fields that distinguish jobs, so it
        survives plan edits as long as the job itself is unchanged."""
        bits = [self.target, self.method, self.benchmark, self.split]
        if self.model_id != LLAVA_MODEL_ID:
            # Only when non-default, so the 400-odd ids already written to
            # logs/_job_times_r*.tsv and the frozen plans keep matching.
            bits.append(BACKBONE_TAGS.get(
                self.model_id,
                "m" + "".join(c for c in self.model_id.lower()
                              if c.isalnum())[-12:]))
        if self.decoding != "sampling":
            bits.append(self.decoding)
        if self.method in FOX_METHODS and self.mode != "as_implemented":
            bits.append(self.mode)
        if self.control is not None:
            bits.append(self.control)
        if self.logit_dtype != "native":
            bits.append(f"ld{self.logit_dtype}")
        if self.system_prompt_id != "llava_v1":
            bits.append(f"sp{self.system_prompt_id}")
        if self.wrapper_id != "released":
            bits.append(f"w{self.wrapper_id}")
        if self.prompt_template_id:
            bits.append(self.prompt_template_id)
        if self.intervention_layers is not None:
            bits.append(f"L{self.intervention_layers}")
        if self.fuse_strategy is not None:
            bits.append(f"fs{self.fuse_strategy}")
        if self.anchor is not None:
            bits.append(f"anc{self.anchor}")
        if self.top_p is not None:
            bits.append(f"tp{self.top_p:g}")
        for nm, v in (("g", self.gamma), ("k", self.k),
                      ("t", self.tau_js), ("a", self.alpha),
                      ("b", self.beta)):
            if v is not None:
                bits.append(f"{nm}{v:g}")
        if self.seed != 42:
            # Without this, ten seeds of one job share a job_id: the frozen
            # plan keeps one of them, progress tracking reports nine as
            # pending forever, and --calibrate sums ten runs into one
            # estimate. 42 is left bare so the ids session 1 already wrote to
            # logs/_job_times_r*.tsv still match.
            bits.append(f"s{self.seed}")
        if self.limit:
            bits.append(f"n{self.limit}")
        if self.resume_from:
            bits.append(f"from{self.resume_from}")
        return ":".join(bits)

    @property
    def n_samples(self) -> int:
        try:
            n = N_SAMPLES[(self.benchmark, self.split)]
        except KeyError:
            # Defaulting to 0 here made a new split look free: the estimate
            # was zero, the session packer placed it anywhere, and the budget
            # it was supposed to respect no longer meant anything.
            raise KeyError(
                f"no sample count for ({self.benchmark!r}, {self.split!r}); "
                f"add it to N_SAMPLES. Known: {sorted(N_SAMPLES)}"
            ) from None
        return min(n, self.limit) if self.limit else n

    @property
    def is_continuation(self) -> bool:
        """A later chunk of a run file an earlier job already owns.

        The one way two jobs may share a run file; tests that assert "one
        file per job" are over the jobs for which this is False.
        """
        return self.resume_from > 0

    @property
    def chunk_samples(self) -> int:
        """Samples THIS job is expected to generate: ``n_samples`` less what
        earlier chunks of the same run file already wrote."""
        if self.resume_from and not 0 < self.resume_from < self.n_samples:
            raise ValueError(
                f"{self.job_id()}: resume_from={self.resume_from} must lie "
                f"inside (0, {self.n_samples}); a chunk that starts at or "
                "past its own limit generates nothing"
            )
        return self.n_samples - self.resume_from

    @property
    def branches(self) -> str:
        if self.control == "negative_only":
            # The whole point of that arm: no pair, so no second branch.
            return "single"
        if self.method == "diagnose":
            # Forward-only, but EAGER on all 32 layers: it materialises a
            # [1, 32, Q, Q] fp32 attention matrix per layer and softmaxes a
            # second fp32 copy for the statistics. Cheaper than a decode loop,
            # dearer than the SDPA single-branch prefill it would otherwise
            # be costed as.
            return "diagnose"
        if self.method in BEAM_SEARCH:
            return "beam"
        if self.method in SPLIT_BRANCH:
            return "split"
        return "dual" if self.method in DUAL_BRANCH else "single"

    def est_seconds(self) -> float:
        if self.branches == "beam":
            n_fwd = 1 + OPERA_N_CANDIDATES
            per_sample = (
                BEAM_COST_S["prefill"]
                + self.n_new_tokens() * n_fwd * BEAM_COST_S["forward"]
            )
            return self.chunk_samples * per_sample
        base = COST_S.get(
            (self.benchmark, self.branches), COST_S[("pope", "single")]
        )
        if self.method in INSTRUCTBLIP_METHODS:
            base *= INSTRUCTBLIP_COST_FACTOR.get(self.benchmark, 1.0)
        if self.method in RECENT_BACKBONE_METHODS:
            base *= RECENT_BACKBONE_METHOD_COST_FACTOR.get(
                (self.method, self.benchmark),
                RECENT_BACKBONE_COST_FACTOR.get(self.benchmark, 1.0))
        elif self.method in SHIKRA_METHODS:
            base *= SHIKRA_COST_FACTOR.get(self.benchmark, 1.0)
        return self.chunk_samples * base

    def n_new_tokens(self) -> int:
        """Generation length: the benchmark default unless overridden."""
        if self.max_new_tokens is not None:
            return int(self.max_new_tokens)
        # From the registry, not a literal. The hard-coded form silently gave
        # MME 512 tokens on a yes/no benchmark -- a 512x cost increase and a
        # different run key, neither of which would have raised.
        return MAX_NEW_TOKENS_DEFAULT[self.benchmark]

    def run_key(self) -> RunKey:
        """Must match what ``generate.py`` would build, or progress is wrong."""
        variant = {
            "gamma": self.gamma, "k": self.k, "tau_js": self.tau_js,
            "alpha": self.alpha, "beta": self.beta,
            "max_new_tokens": self.n_new_tokens(),
            "prompt_template_id": self.template_id(),
            "model_id": self.model_id,
            "decoding": self.decoding,
            "top_p": 0.9 if self.top_p is None else self.top_p,
            "temperature": 1.0,
            "intervention_layers": self.intervention_layers,
            "logit_dtype": self.logit_dtype, "softmax_dtype": "fp32",
            "mode": self.mode, "system_prompt_id": self.system_prompt_id,
            "wrapper_id": self.wrapper_id,
        }
        # Omitted when unset, so a run without a control keeps exactly the
        # file name it had before the field existed -- see
        # storage.OPTIONAL_VARIANT_FIELDS.
        if self.control is not None:
            variant["control"] = self.control
        if self.fuse_strategy is not None:
            variant["fuse_strategy"] = self.fuse_strategy
        if self.anchor is not None:
            variant["anchor"] = self.anchor
        return RunKey(
            method=self.method, benchmark=self.benchmark, split=self.split,
            seed=self.seed, dtype="fp16", variant_fields=variant,
        )

    def command(self) -> str:
        parts = [
            "python -m foxrepro.bench.generate",
            f"--method {self.method}",
            f"--benchmark {self.benchmark}",
            f"--split {self.split}",
            f"--model-id {self.model_id}",
            "--dtype fp16 --device-map auto",
            f"--seed {self.seed}",
            f"--decoding {self.decoding}",
            f"--system-prompt {self.system_prompt_id}",
            f"--wrapper {self.wrapper_id}",
            f"--prompt-template-id {self.template_id()}",
        ]
        if self.method in FOX_METHODS:
            parts.append(f"--mode {self.mode}")
            parts.append(f"--logit-dtype {self.logit_dtype}")
        for flag, val in (("--gamma", self.gamma), ("--k", self.k),
                          ("--tau-js", self.tau_js), ("--alpha", self.alpha),
                          ("--beta", self.beta)):
            if val is not None:
                parts.append(f"{flag} {val:g}")
        if self.intervention_layers is not None:
            parts.append(f"--intervention-layers {self.intervention_layers}")
        if self.control is not None:
            parts.append(f"--control {self.control}")
        if self.fuse_strategy is not None:
            parts.append(f"--fuse-strategy {self.fuse_strategy}")
        if self.anchor is not None:
            parts.append(f"--anchor {self.anchor}")
        if self.top_p is not None:
            parts.append(f"--top-p {self.top_p:g}")
        if self.max_new_tokens is not None:
            parts.append(f"--max-new-tokens {self.max_new_tokens}")
        if self.limit:
            parts.append(f"--limit {self.limit}")
        return " ".join(parts)


def _pope_splits() -> Sequence[str]:
    return BENCHMARK_SPLITS["pope"]


#: Seeds for the arms that are actually stochastic.
#:
#: The paper's Tables 1 and 2 are "the best results averaged over 10
#: independent runs" (C.2, verbatim), with significance from "a two-sided
#: t-test (p < 0.05)" -- and no table anywhere reports a standard deviation,
#: so that test cannot be checked. One seed per approach here would reproduce
#: the same weakness: an interval computed from a single run captures only
#: which ITEMS are hard, never which GENERATION was drawn, and is therefore
#: too narrow by an unknown amount.
#:
#: Ten everywhere a comparison is reported under sampling, so the mean gap has
#: a real t-interval and "best of 10" can also be matched on its own terms.
#: Three where an arm is informative but not load-bearing. All start at 42,
#: the seed session 1 already spent, so none of its work is orphaned.
SEEDS_FULL = (42, 43, 44, 45, 46, 47, 48, 49, 50, 51)
SEEDS_BREADTH = (42, 43, 44)

#: Kept as an alias: ``SEEDS_HEADLINE`` was the name before the replication
#: was widened past the two headline arms.
SEEDS_HEADLINE = SEEDS_FULL

#: Arms replicated ten times on POPE-adversarial under sampling. Each is a
#: separate *approach*, so each needs its own interval rather than borrowing
#: fox's:
#:
#: ``sampling``       the baseline every gap is measured against
#: ``fox``            the method as released
#: ``off``            the fusion with the intervention disabled -- isolates
#:                    how much of the gain is the two-branch fusion alone
#: ``ulp_control``    the requantisation applied with no shift at all -- if
#:                    this matches ``fox``, the mechanism is the fp16 cast
#: ``random_heads``   the released edit on the released NUMBER of heads, but
#:                    chosen at random. Figure 8, and the one control that
#:                    tests the paper's actual claim: the causal story is that
#:                    the diagnosis finds the heads that matter. It gets the
#:                    same ten seeds as the arms it is compared against,
#:                    because it has to be read against `fox` and `off` on the
#:                    same footing.
#:
#: The remaining arms (``as_described``, ``noise_control``, ``boost_visual``,
#: the logit-dtype arms, the gamma sweep) are run under greedy instead, where
#: argmax is deterministic and one run is the complete answer. For the
#: mechanism question -- does the shift change the output at all -- that is
#: both cheaper and a sharper instrument than ten noisy sampling runs.
POPE_SEEDED_MODES = ("off", "ulp_control", "random_heads")


def _build_plan() -> List[Job]:
    """The plan, in priority order rather than cost order.

    Tiers, and why they are in this sequence:

    1. **The greedy control.** The paper offers it as its own strongest
       evidence: "These improvements persist without any sampling variance,
       suggesting that the gains are not attributable to temperature tuning or
       favorable sampling randomness, but stem from the proposed structural
       intervention" (C.7). Session 1 already found CHAIR greedy gives a null.
       POPE greedy is the other half and has never been run. Greedy is
       deterministic and the paper's Table 9 is explicitly single-run ("we
       omit averaged scores"), so this comparison needs no seeds on either
       side -- the cheapest decisive evidence in the whole plan.
    2. **Ten seeds on the two arms compared directly to Tables 1 and 2.**
    3. **Ten seeds on the two controls that decide the mechanism**, under the
       paper's own decoding, so their intervals are comparable to fox's.
    4. **The remaining mechanism arms, under greedy**, one run each.
    5. **Breadth**: the other POPE splits, the prompt and system-prompt arms,
       and the sweeps.
    6. **The VCD-noise arm**, last and at three seeds, because it is not VCD
       proper (see docs/DEVIATIONS.md) and so cannot be put against the
       paper's VCD row whatever its interval.
    """
    jobs: List[Job] = []

    # ---- Tier 1: the greedy control, 1 seed, deterministic --------------- #
    # CHAIR greedy ran in session 1 and stays in the plan: the plan is the
    # record of what the project ran, and dropping a finished job would orphan
    # its run file from progress tracking.
    for method in ("sampling", "fox"):
        jobs.append(Job("table9", method, "chair", "val2014_500",
                        decoding="greedy",
                        note="greedy CHAIR -- done, session 1 r2"))
    for split in _pope_splits():
        for method in ("sampling", "fox"):
            jobs.append(Job("table9", method, "pope", split,
                            decoding="greedy",
                            note="greedy POPE -- the paper's own control"))

    # Greedy is only deterministic if nothing else in the path is random.
    # Asserting that costs two short runs and converts the assumption this
    # whole tier rests on into a measurement.
    for bench, split in (("pope", "adversarial"), ("chair", "val2014_500")):
        jobs.append(Job("determinism", "fox", bench, split, decoding="greedy",
                        seed=997, limit=50,
                        note="same inputs, different seed: outputs must match"))

    # ---- Tier 2: ten seeds, the arms the paper prints -------------------- #
    for seed in SEEDS_FULL:
        for method in ("sampling", "fox"):
            jobs.append(Job("table1", method, "pope", "adversarial",
                            seed=seed, note="POPE accuracy (T1) and F1 (T8)"))
    # CHAIR_S has n=500 captions and resolves only 8.85 points on its own.
    # That is ITEM variance, which averaging seeds over the same 500 images
    # cannot shrink -- only more images would, and that would leave the
    # paper's protocol. What the seeds do shrink is the generation component
    # of the PAIRED gap, where the item difficulty largely cancels. CHAIR is
    # also where the abstract's headline lives ("29.1% over SID" is CHAIR_S).
    for seed in SEEDS_FULL:
        for method in ("sampling", "fox"):
            jobs.append(Job("table2", method, "chair", "val2014_500",
                            seed=seed, note="CHAIR_S / CHAIR_I"))

    # ---- Tier 3: ten seeds on the controls that decide the mechanism ----- #
    for mode in POPE_SEEDED_MODES:
        for seed in SEEDS_FULL:
            jobs.append(Job("controls", "fox", "pope", "adversarial",
                            mode=mode, seed=seed,
                            note=f"mode={mode}, sampling, seeded"))
    # Three on CHAIR: enough for a direction with an interval, where ten would
    # cost 30 h to refine a question the greedy arms already answer.
    for mode in POPE_SEEDED_MODES:
        for seed in SEEDS_BREADTH:
            jobs.append(Job("controls", "fox", "chair", "val2014_500",
                            mode=mode, seed=seed,
                            note=f"mode={mode}, sampling, seeded"))

    # ---- Tier 4: the rest of the mechanism audit, under greedy ----------- #
    for mode in ("as_described", "noise_control"):
        for bench, split in (("pope", "adversarial"), ("chair", "val2014_500")):
            jobs.append(Job("controls", "fox", bench, split, mode=mode,
                            decoding="greedy", note=f"mode={mode}, greedy"))
    # boost_visual is this repo's own arm: the intervention the paper argues
    # from and never performs. Small delta, because it is an attention bias
    # meant to be felt, not a precision artifact.
    for bench, split in (("pope", "adversarial"), ("chair", "val2014_500")):
        jobs.append(Job("boost_visual", "fox", bench, split,
                        mode="boost_visual", gamma=4.0, decoding="greedy",
                        note="amplify visual attention, delta=4"))
    for ld in ("fp32", "bf16"):
        for bench, split in (("pope", "adversarial"), ("chair", "val2014_500")):
            jobs.append(Job("dtype_arms", "fox", bench, split, logit_dtype=ld,
                            decoding="greedy",
                            note=f"logit_dtype={ld}, greedy"))
    # fp16 ULP at 1e2 and 1e4 is 0.0625 and 8.0, a 128x span. A response that
    # tracks ULP rather than gamma is the signature of the requantisation
    # account. 1e5 overflows fp16 and is out.
    for gamma in (1e2, 1e4):
        jobs.append(Job("gamma_sweep", "fox", "chair", "val2014_500",
                        gamma=gamma, decoding="greedy",
                        note=f"gamma={gamma:g}, greedy"))

    # ---- Tier 5: breadth ------------------------------------------------- #
    for seed in SEEDS_BREADTH:
        for split in ("random", "popular"):
            for method in ("sampling", "fox"):
                jobs.append(Job("table1", method, "pope", split, seed=seed,
                                note="POPE accuracy (T1) and F1 (T8)"))
    # Does the paper's shortcut survive without a system prompt to anchor it?
    for method in ("sampling", "fox"):
        jobs.append(Job("system_prompt", method, "pope", "adversarial",
                        system_prompt_id="none", decoding="greedy",
                        note="tests the X_sys anchor claim directly"))
    # The ways session 1 round r1's prompt differed from the release. r1 ran
    # all of them at once, which measured their sum (POPE-adversarial baseline
    # 81.90 against the paper's 76.77). These isolate them.
    for label, over in (
        ("newline", {"wrapper_id": "newline"}),
        ("single_word", {"prompt_template_id": "pope_v1"}),
        ("spaced_sysprompt", {"system_prompt_id": "llava_v1_spaced"}),
    ):
        jobs.append(Job("prompt_ablation", "sampling", "pope", "adversarial",
                        decoding="greedy", note=f"faithful + {label}", **over))
    for alpha in (1.0, 4.0):        # 2.0 is the default, already covered
        jobs.append(Job("table7", "fox", "pope", "adversarial", alpha=alpha,
                        decoding="greedy", note=f"alpha={alpha:g}"))
    for k in (0.25, 0.45):          # 0.35 is released; 0.45 is the PAPER's
        jobs.append(Job("fig9", "fox", "pope", "adversarial", k=k, limit=500,
                        decoding="greedy", note=f"k={k:g}, 500 samples"))
    for tau in (0.1, 0.2):          # 0.15 is released; 0.2 is the PAPER's
        jobs.append(Job("fig9", "fox", "pope", "adversarial", tau_js=tau,
                        limit=500, decoding="greedy",
                        note=f"tau_js={tau:g}, 500 samples"))

    # ---- Round 4 ---------------------------------------------------------- #
    # Three gaps the first three rounds left, each tied to a claim that is
    # currently weaker than the claim it supports.

    # A. How much of the CHAIR discrepancy is just WHICH 500 images?
    #    char_eval.py takes os.listdir of an unpublished directory, shuffles
    #    it and keeps 500, so the paper's image set is not recoverable even in
    #    principle. Our CHAIR baseline sits 3.88 points from theirs while our
    #    POPE baseline -- on POPE's fixed official files -- sits 0.05 from it.
    #    Four more independent draws turn "probably the image set" into a
    #    measured spread. Greedy, so one run per draw is the whole answer.
    for split in CHAIR_DRAWS:
        for method in ("sampling", "fox"):
            jobs.append(Job("chair_draws", method, "chair", split,
                            decoding="greedy",
                            note=f"image-set sensitivity, {split}"))

    # D. The dtype arms decide the mechanism, and they exist only as single
    #    greedy runs. Under sampling with ten seeds they become comparable to
    #    the fox and ulp_control intervals rather than a separate kind of
    #    evidence. fp32 is the one that matters: it removes the rounding while
    #    keeping the shift, and under greedy it took the whole effect with it.
    for ld in ("fp32", "bf16"):
        for seed in SEEDS_FULL:
            jobs.append(Job("dtype_arms", "fox", "pope", "adversarial",
                            logit_dtype=ld, seed=seed,
                            note=f"logit_dtype={ld}, sampling, seeded"))

    # F. boost_visual beat fox on CHAIR_I but not on CHAIR_S, on one run each.
    #    "The intervention the paper argues from works better than the one it
    #    ships" is the strongest claim in the project and currently rests on
    #    a single greedy pair.
    for seed in SEEDS_FULL:
        for bench, split in (("pope", "adversarial"), ("chair", "val2014_500")):
            jobs.append(Job("boost_visual", "fox", bench, split,
                            mode="boost_visual", gamma=4.0, seed=seed,
                            note="amplify visual attention, delta=4, sampling"))

    # ---- Round 9: the ablations the plan never carried --------------------- #
    # Everything here is in the paper and none of it needed new code beyond
    # the random-head mode: the knobs were already wired through
    # VARIANT_FIELDS and simply had no way to be set from a Job.

    # Table 15. The paper says the intervention window is layers 2-13; the
    # released code uses 2-15, and a leftover author log path agrees with the
    # code. One of the two produced the 81.93 in Table 1 and the project has
    # never measured which. Greedy, because the question is "does the window
    # change the output", and greedy answers it in one run per cell.
    for bench, split in (("pope", "adversarial"), ("chair", "val2014_500")):
        jobs.append(Job("table15", "fox", bench, split, decoding="greedy",
                        intervention_layers="2-13",
                        note="the window the PAPER states, against the code's 2-15"))
    # And under sampling on POPE, where the headline number lives.
    for seed in SEEDS_BREADTH:
        jobs.append(Job("table15", "fox", "pope", "adversarial", seed=seed,
                        intervention_layers="2-13",
                        note="paper's window, sampling"))

    # Table 7 completed. alpha = 2 is the default and alpha = 1 and 4 already
    # ran; 0 and 3 close the sweep. alpha = 0 is also a sanity check on our
    # own fusion -- at zero gain the fused logits must be the observational
    # ones, the same identity the compared methods were checked against.
    for alpha in (0.0, 3.0):
        jobs.append(Job("table7", "fox", "pope", "adversarial", alpha=alpha,
                        decoding="greedy", note=f"alpha={alpha:g}"))

    # Figure 9's third axis. k and tau_JS were swept; beta never was, because
    # Job had no field for it. 0.1 is the released value.
    for beta in (0.05, 0.2):
        jobs.append(Job("fig9", "fox", "pope", "adversarial", beta=beta,
                        limit=500, decoding="greedy",
                        note=f"beta={beta:g}, 500 samples"))

    # ---- Round 6, gate: do the ported methods work before we trust them? --- #
    # ---- Validation tier: is each ported method doing what its paper says?
    #
    # Bit-equality against a transcribed reference proves "our code == their
    # code". It does NOT prove "their code == the description in the paper",
    # and it proves nothing about whether the mechanism is active on the real
    # model. Five of the six compared methods here were implemented from
    # source by this project, so that gap has to be closed by measurement.
    #
    # Every job below is cheap, and every one is FALSIFIABLE -- each has a
    # stated outcome that, if it does not happen, means the method is not
    # doing what it claims.

    # V1. The premise all four contrastive methods share: "the negative
    #     branch is a WORSE model, so subtracting it helps". Run each
    #     negative branch alone, with no contrast. PREDICTION: every one of
    #     these must score BELOW the sampling baseline. One that does not is
    #     a branch whose subtraction cannot be doing what the paper says.
    #     None of the four papers reports this number.
    for method in ("vcd", "icd", "sid", "causalmm"):
        jobs.append(Job("validation", method, "pope", "adversarial",
                        control="negative_only",
                        note="the negative branch alone; must be worse than baseline"))

    # V2. The formula. At alpha = 0, (1 + a) z_obs - a z_cd collapses to
    #     z_obs, so the output must be TOKEN-IDENTICAL to the baseline. A
    #     sign error, a mis-scoped branch or a leaked perturbation all break
    #     exactness while leaving the accuracy plausible.
    #
    #     GREEDY, and that is a correction. Run under sampling it can never
    #     be identical, for two reasons the first attempt found the hard way:
    #     the sampling path decides on the BETA-MASKED logits, which the
    #     baseline does not apply, and the draw is stochastic. Under greedy
    #     with mask_greedy False the decision is `fused`, which at alpha = 0
    #     IS z_obs, and nothing is random -- so identity is both predicted
    #     and achievable. The sampling version was not wasted: it showed the
    #     distributions agree (76.4-78.2 against the baseline's 77.0) while
    #     14-19% of individual answers differed, which is what exposed the
    #     per-process seed defect that sample_seed now fixes.
    for method in ("vcd", "icd", "sid", "causalmm"):
        jobs.append(Job("validation", method, "pope", "adversarial",
                        alpha=0.0, limit=500, decoding="greedy",
                        note="alpha=0 must reproduce the greedy baseline token for token"))

    # V3. SID's direction and selection. The released source has
    #     `topk(ATTENTION_RANK)` commented out one line above the call it
    #     uses -- that is FastV, which keeps the MOST-attended tokens.
    #     PREDICTION: keeping the least-attended must build a worse reader
    #     than keeping the most-attended. And if keeping 100 RANDOM tokens
    #     builds an equally bad one, then CT2S's selection does no work and
    #     the method is "drop 476 vision tokens" -- the same control Figure 8
    #     applies to Fox's head scoring.
    for control in ("sid_keep_most", "sid_random"):
        jobs.append(Job("validation", "sid", "pope", "adversarial",
                        control=control,
                        note=f"CT2S direction control: {control}"))

    # V4. CausalMM's gain is 1/n_keys by construction: each attention row is
    #     a softmax, so the matrix sums to n_rows and a permutation cannot
    #     change a mean. Measured at 0.00172 against 1/577 = 0.00173, which
    #     makes the negative branch close to image-blind.
    #     PREDICTION: if `constant` (exactly 1/n_keys) and `blind` (features
    #     zeroed) give the same answers as `shuffle`, the vision
    #     counterfactual is a description of something the code does not do,
    #     and CausalMM is a language-prior contrast.
    for control in ("cf_constant", "cf_blind"):
        jobs.append(Job("validation", "causalmm", "pope", "adversarial",
                        control=control, limit=500,
                        note=f"is the shuffle load-bearing? {control}"))

    #     GREEDY repeat, and this is the same correction V2 needed. Read
    #     under sampling the arms above agreed on only 96.6% / 95.2% of the
    #     500 answers, which looks like "the shuffle carries signal" and is
    #     not evidence of anything: a multinomial draw flips whenever the
    #     logits move at all, however little, so a near-identical
    #     distribution still disagrees token by token. The accuracies were
    #     78.40 / 77.80 / 78.00 -- a 0.6-point spread on n=500, well inside
    #     the +-3.7 point interval. Under greedy there is no draw, so
    #     "do these three produce the same text" becomes answerable.
    #     PREDICTION: shuffle, constant and blind are token-identical under
    #     greedy. The plain arm is re-run at the same limit because the only
    #     greedy causalmm on disk is V2's alpha=0 row, which is the baseline
    #     rather than causalmm.
    #
    #     Run at 500 first, and the answer came back 498/500 for `constant`
    #     and 495/500 for `blind` -- with `blind` correct on 5 of the 5
    #     samples where it differs from `shuffle`, and on 6 of 7 against
    #     `constant`. Exact McNemar on those discordant pairs is p = 0.0625:
    #     the direction is consistent and 500 samples cannot establish it.
    #     At the same flip rate 3000 samples would give p < 1e-4, so the
    #     arms run on the full split. The 500 already written are kept and
    #     extended, because `limit` is not part of the run key.
    for control in (None, "cf_constant", "cf_blind"):
        jobs.append(Job("validation", "causalmm", "pope", "adversarial",
                        control=control, decoding="greedy",
                        note="is the shuffle load-bearing, with no draw to "
                             f"hide behind? {control or 'shuffle'}"))

    # V5. OPERA is three things at once: a beam search, a hard five-candidate
    #     restriction, and an attention bonus. These two rows separate them --
    #     whatever the restriction alone buys is `opera_no_penalty` minus a
    #     plain beam search, and whatever the penalty alone buys is
    #     `opera_unrestricted` minus the same.
    #     PREDICTION, from the diagnostic the ported run already records: the
    #     bonus is added in LOGIT space and its spread across the five
    #     candidates is tiny next to their logit spread, so `opera_no_penalty`
    #     should land on top of plain OPERA. If it does, OPERA's POPE number
    #     is beam search with a truncated candidate set.
    for control in ("opera_unrestricted", "opera_no_penalty"):
        jobs.append(Job("validation", "opera", "pope", "adversarial",
                        decoding="greedy", control=control,
                        note=f"OPERA decomposition: {control}"))


    # ---- Round 13: the diagnosis itself ----------------------------------- #
    # Everything so far has measured what the INTERVENTION does. This measures
    # what the DIAGNOSIS claims, which is the half of the paper no arm has
    # touched yet: that system-prompt reliance separates hallucinated from
    # faithful answers, and that the separation is sharp enough to pick an
    # intervention window from.
    #
    # Forward-only. No token is generated, so the labels come from the
    # archived greedy baseline joined on sample_id -- which is why a sweep
    # that would cost tens of hours as a table row costs one.
    #
    # Three claims, in descending order of how checkable they are:
    #
    #   Figure 3 / Figure 13   ROC-AUC of the sample-level score built from
    #                          Eq. 11-13. The paper reports 0.818 in the main
    #                          text and 0.8226 (tail=1) / 0.7626 (tail=32) in
    #                          the appendix. Both tails are recorded.
    #   Figure 7 / Table 15    |AUC - 0.5| for H_vis per layer, which is the
    #                          input to "retain the contiguous early-to-mid
    #                          window above the threshold". Needs EVERY layer,
    #                          not the window the rule is meant to choose.
    #   Table 13               m_vis 0.57, m_txt 0.62, m_sys 0.82. Those are
    #                          the three token groups of Eq. 11, whose masses
    #                          partition the keys and therefore sum to one;
    #                          0.57 + 0.62 + 0.82 = 2.01. Whatever Table 13
    #                          measures, it is not that, and the table gives
    #                          no other definition. Measured anyway, so the
    #                          report can state the gap rather than assert it.
    #
    # Eq. 13 also fits its ΔAUC weights on the same labels the resulting AUC
    # is reported against. The paper calls the aggregate "analysis-only... not
    # a deployed hallucination detector", which concedes the point in words;
    # the number is still in-sample, and scripts/analyse_diagnostics.py
    # reports a held-out split beside it.
    jobs.append(Job("diagnostics", "diagnose", "pope", "adversarial",
                    decoding="greedy",
                    note="attention statistics per head per layer; no generation"))

    # ---- Round 6: the compared methods, as themselves --------------------- #
    # Tables 1, 2 and 8 put Fox against Sampling, VCD, ICD, OPERA, CausalMM and
    # SID, and the paper re-ran all of them rather than quoting prior numbers
    # (its VCD row differs from VCD's own paper by up to 5.55 points and flips
    # sign on one split). So these rows are reproducible in principle, and
    # until they exist the only thing this project can say about Table 1 is
    # whether OUR fox beats OUR sampling.
    #
    # Three of the six are implemented and verified against their released
    # source (tests/test_kernel_equivalence.py, tests/test_attention_wiring.py):
    #
    #   vcd       Leng et al. 2024   negative = diffusion-noised image
    #   icd       Wang et al. 2024   negative = disturbed instruction
    #   sid       Huo et al. 2025    negative = the model's own worst read
    #   causalmm  Zhou et al. 2025   negative = shuffled CLIP attention
    #
    # All four share ONE decoding rule, (1 + a) z_obs - a z_cd with the beta
    # cutoff -- CausalMM calls the coefficients gamma and epsilon, but the
    # formula is the same term for term. They differ only in how the negative
    # branch is built, so a bug in the rule would move all four together and
    # a bug in one branch would move one. That is worth more than any single
    # row, and it is not stated in any of the four papers.
    #
    # Breadth seeds, not ten. The seed-level interval on POPE-adversarial is
    # about +/-0.6 points at n=3, which is well inside the 4-10 point gaps
    # these rows are being read for, and ten seeds for three methods on both
    # benchmarks would cost 80 h to refine a comparison against a number we
    # cannot pair with anyway (the paper's own run is not ours).
    #
    # Their own `target`, not table1/table2, so they form their own pair_key
    # groups. Sharing the headline target would graft them onto Tier 2's
    # groups and hand them Tier 2's priority -- and would put five methods in
    # one indivisible group, which on CHAIR is 7.9 h of a 9 h session. The
    # baseline they are read against is `sampling` at the same seed, which is
    # already archived for 42/43/44, so nothing here needs it in-session.
    # Grouping the three TOGETHER is the useful pairing: they share the
    # decoding rule, so a bug in it moves all three and a bug in one negative
    # branch moves one.
    for seed in SEEDS_BREADTH:
        for method in ("vcd", "icd", "sid", "causalmm"):
            jobs.append(Job("table1_methods", method, "pope", "adversarial",
                            seed=seed,
                            note="compared baseline, own decoding rule"))
            jobs.append(Job("table2_methods", method, "chair", "val2014_500",
                            seed=seed,
                            note="compared baseline, own decoding rule"))

    # The released harnesses argmax the UNMASKED fused logits whenever
    # --sample-greedy is set, and SID ships with it True -- so SID's published
    # POPE numbers are greedy whatever --sample says. One greedy run per
    # method makes that comparable instead of assumed, and costs one seed.
    for method in ("vcd", "icd", "sid"):
        for bench, split in (("pope", "adversarial"), ("chair", "val2014_500")):
            jobs.append(Job("table9_methods", method, bench, split,
                            decoding="greedy",
                            note="released --sample-greedy default"))
    # ---- OPERA: POPE only, and that is the method's own boundary --------- #
    # Beam search, so deterministic -- one run per split is the whole arm, and
    # the paper agrees: it prints the identical OPERA numbers in Table 1
    # (sampling) and Table 9 (greedy), because there is no sampling variant to
    # print. Hence `decoding="greedy"` and no seeds.
    #
    # No CHAIR row in THIS block. OPERA's second mechanism, retrospection-reallocation,
    # cannot fire below 16 response tokens (two independent gates; see
    # docs/DEVIATIONS.md Sec 3.13), so POPE at 10 tokens exercises exactly the
    # half of OPERA that the published POPE numbers came from, and CHAIR at
    # 512 needs the rollback, which fox/opera.py implements since this
    # comment was written: see the `table2_opera` chunks at the end of the
    # plan. `opera_generate` runs the rollback above 10 tokens and refuses
    # `rollback=False` there.
    #
    # TWO lengths, because the three forks disagree and for a beam search the
    # disagreement is load-bearing: it scores whole sequences, so the first
    # token depends on how many follow. Fox's pope_eval.py passes 1; OPERA's
    # and SID's pass 10. Fox re-ran its compared rows in its own harness, so
    # the OPERA number in Fox's Table 1 is a 1-token run -- that is the row
    # that belongs next to ours, and the 10-token run is the one that belongs
    # next to OPERA's own paper. For every other compared method the length
    # only changes how much text the parser reads, so they get one arm each.
    for split in _pope_splits():
        jobs.append(Job("table1_methods", "opera", "pope", split,
                        decoding="greedy",
                        note="beam-5 + over-trust penalty, Fox's 1-token harness"))
    # OPERA's own protocol. One split: this answers "does the length change
    # the answer for a beam search", and adversarial is where the gaps live.
    jobs.append(Job("opera_protocol", "opera", "pope", "adversarial",
                    decoding="greedy", max_new_tokens=10,
                    note="OPERA's own 10-token harness; still rollback-free"))

    # V5 AGAIN, at the length where OPERA actually does something. The
    # decomposition in VALIDATION.md V5 ran at max_new_tokens=1 and found all
    # three arms within 0.10 points -- but the 1-token run gains only +0.07
    # over the greedy baseline, so the whole METHOD is inert there and a
    # decomposition of nothing is not evidence about the penalty. At 10
    # tokens OPERA gains +2.10, and that is the +2.10 these two arms have to
    # split.
    #
    # HALF the split, 1500 questions, 2.6 h each. A 10-token beam-5 pass costs
    # 6.235 s per sample, so the full 3000 would be 5.2 h per arm and the pair
    # would not fit one session. It does not need to: the comparison is PAIRED
    # on identical questions, and at 1 token the penalty moved the top
    # candidate at 1 step in 3000. An arm that surrenders a real share of
    # +2.10 shows ~30 discordant pairs at n=1500, which no test could miss;
    # an arm that surrenders none shows ~0. Precision on each arm's absolute
    # accuracy is not what this measures, so the extra 2.6 h would buy
    # nothing the question needs.
    for control in ("opera_no_penalty", "opera_unrestricted"):
        jobs.append(Job("opera_protocol", "opera", "pope", "adversarial",
                        decoding="greedy", max_new_tokens=10, control=control,
                        limit=1500,
                        note=f"decompose the 10-token gain: {control}"))

    # CausalMM is not in that round: its harness never argmaxes the unmasked
    # logits, so there is no greedy default to reproduce. It does run
    # top_p=1 instead of 0.9, which is a protocol difference rather than a
    # decoding one and is recorded in DEVIATIONS 3.13 rather than run as an
    # arm -- changing top_p for one method would make its row the only one
    # not comparable to the others.

    # ---- Tier 6: the VCD-noise arm --------------------------------------- #
    # Not VCD: VCD's noised branch inside FOX's additive fusion. It ran in
    # rounds 1-5 under the name `vcd`, which now means VCD proper, so the
    # archived files are relabelled on read by
    # evaluate.LEGACY_METHOD_NAMES. Kept in the plan because its three seeds
    # exist and because the pair (vcd, vcd_fox_fusion) isolates the fusion
    # rule at a fixed negative branch -- the one thing neither paper ran.
    for seed in SEEDS_BREADTH:
        jobs.append(Job("table1_methods", "vcd_fox_fusion", "pope",
                        "adversarial", seed=seed,
                        note="VCD's noise in Fox's fusion"))
        jobs.append(Job("table2_methods", "vcd_fox_fusion", "chair",
                        "val2014_500", seed=seed,
                        note="VCD's noise in Fox's fusion"))

    # ---- Round 15, part 1: the two axes the diagnosis is defended on ----- #
    # V7 and V8 in docs/VALIDATION.md. Both ask whether the DIAGNOSIS does
    # work, as opposed to the edit it triggers -- which r6's `random_heads`
    # seeds and r13's per-layer measurement both put in doubt.

    # V7. Figure 8's actual axis. The paper plots the Fox-over-random gain
    #     across intervention ratios K and reads a consistent gain as proof
    #     that "targeting specific risky mediators is superior to stochastic
    #     head suppression". At the released K = 0.35 that gain is 0.49 of
    #     5.03 points. k = 0.10 edits THREE heads, where the ranking should
    #     matter most if it matters at all; k = 0.45 is the ratio the paper
    #     states against the 0.35 the code ships.
    #
    #     Full 3000, not the 500 fig9 used for its sweeps: the quantity is a
    #     sub-point difference and 500 samples cannot see one.
    for ratio in (0.10, 0.20, 0.45):
        for mode in ("as_implemented", "random_heads"):
            for seed in SEEDS_BREADTH:
                jobs.append(Job(
                    "fig8", "fox", "pope", "adversarial", seed=seed,
                    k=ratio, mode=mode,
                    note=f"Figure 8 sweep: k={ratio:g}, {mode}",
                ))

    # V8. The window, asked against the region r13 says the signal is in.
    #     Table 15 compared the paper's stated 2-13 with the code's 2-15 and
    #     found them equivalent, but both sit inside the same weak band: mean
    #     |AUC-0.5| over 2-15 is 0.0305 for H_vis against an all-layer 0.0373.
    #     These two are the best 14-layer windows r13 measured -- same width,
    #     so the number of requantised layers matches and only their POSITION
    #     differs.
    for layers, why in (("11-24", "best 14-layer window for H_vis"),
                        ("13-26", "best 14-layer window for m_sys")):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "fig8", "fox", "pope", "adversarial", seed=seed,
                intervention_layers=layers,
                note=f"V8: {why}, against the shipped 2-15",
            ))

    # ---- Round 15, part 1: where the intervention has to happen ---------- #
    # V10 in docs/VALIDATION.md, and it exists because V8 FAILED.
    #
    # V8 predicted the window would not matter and measured the opposite: at
    # matched width, L11-24 scores 3.07 BELOW the shipped L2-15 and is worse
    # than not intervening at all, while L13-26 is statistically identical to
    # not intervening. All +2.59 of the intervention needs to happen early.
    #
    # Two readings survive that, and they are not the same claim:
    #   (a) a DEPTH effect of the model -- any logit perturbation applied at
    #       layer 2 propagates through 30 more layers and one at layer 26
    #       through six, so earlier is stronger for reasons that have nothing
    #       to do with Fox;
    #   (b) something specific to the early layers Fox selects.
    # A sweep over window POSITION at fixed width separates them: (a) predicts
    # a smooth monotone decay in start layer, (b) predicts structure.
    #
    # Width 14 throughout, so the number of requantised layers is constant and
    # position is the only variable. L2-15 and L11-24 and L13-26 are already
    # run, so these five fill in the curve.
    for start in (0, 4, 8, 16, 18):
        layers = f"{start}-{start + 13}"
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "fig7_window", "fox", "pope", "adversarial", seed=seed,
                intervention_layers=layers,
                note=f"V10: window position sweep, width 14, start L{start}",
            ))

    # The other half of the same question: is it EARLY, or is it MANY? Fix the
    # start at the shipped layer 2 and vary the width. If the effect is depth
    # of propagation, four early layers should already buy most of it; if it
    # is the count of requantised layers, it should scale with width.
    for end in (5, 9, 23, 31):
        layers = f"2-{end}"
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "fig7_window", "fox", "pope", "adversarial", seed=seed,
                intervention_layers=layers,
                note=f"V10: width sweep from the shipped start, L2-{end}",
            ))

    # ---- Round 15, part 2: the gate, which is the half that survives ------ #
    # V9 in docs/VALIDATION.md. Every arm above interrogates the DIAGNOSIS.
    # This one interrogates the other component -- and it is the component
    # the measurements keep pointing at. `fox off` keeps the dual pass and
    # the fusion while disabling the intervention entirely, and still scores
    # +2.21 of Fox's +5.03; random head selection keeps +4.54 of it. What is
    # left to explain the method is the fusion rule, and Table 14 is the
    # paper's own ablation of exactly that.
    #
    # Three rows, of which the hybrid one is already run 10 times over:
    #   always fixed   (lambda = alpha)      49.20 / 13.74 / 74.91
    #   always dynamic (lambda = d_t)        47.68 / 13.21 / 75.83
    #   hybrid, Eq. 7                        46.40 / 12.90 / 76.57
    # Figure 19's "always apply the intervention" arm is the fixed row, so
    # the two artefacts cost one sweep rather than two.
    #
    # Both benchmarks, because Table 14 reports CHAIR and F1 together and
    # this project has repeatedly found the two disagreeing -- random heads
    # lose 0.49 on POPE and WIN 6.2 CHAIR_S points at equal recall. A fusion
    # rule that moved them the same way would itself be the finding.
    for strategy in ("fixed", "dynamic"):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "table14", "fox", "pope", "adversarial", seed=seed,
                fuse_strategy=strategy,
                note=f"Table 14: lambda is always {strategy}",
            ))
        # Three seeds on CHAIR, the project's standing tier-3 width: enough
        # for a direction with an interval, where ten would cost 15 h to
        # refine a question 500 images cannot answer more precisely anyway.
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "table14", "fox", "chair", "val2014_500", seed=seed,
                fuse_strategy=strategy,
                note=f"Table 14 / Figure 19: lambda is always {strategy}",
            ))

    # ---- Round 16, in PRIORITY order --------------------------------------
    # This round is frozen with --order priority rather than --order balanced,
    # and the reason is the queue. r15 drained in half a day because two
    # accounts had full quota; this one is planned against accounts that will
    # mostly be empty, so sessions may sit pending for days. Balanced order
    # scatters the tiers, so no prefix of the sessions answers anything --
    # exactly the wrong property when you do not know how many sessions will
    # run before the quota window closes. Priority order puts the decisive
    # work in session 1, and the bot's queue is FIFO by session number, so
    # session 1 is also the first thing launched.
    #
    # Hence the order below is deliberate and is the plan's priority order.

    # -- 1st: the cliff. Our open question, and nobody's account explains it --
    # V11 in docs/VALIDATION.md. r15 found 89% of the effect in layers 4-9 and
    # nothing after 9, which is neither the paper's story nor ours.
    #
    # CUMULATIVE windows from the shipped start, not single layers. A single
    # layer is worth roughly 0.35-0.45 points, and three seeds on 3000 samples
    # resolve about 0.4 -- so a single-layer sweep would be under-powered
    # exactly where it needs to be sharp, and would produce a curve of noise
    # that looks like structure. Each cumulative point instead measures an
    # effect of 0.9 to 2.6 points, and consecutive differences recover the
    # per-layer contributions from well-powered measurements.
    #
    # k = 5, 9 and 15 already ran in r15, so they anchor the curve for free.
    # 13 is absent too: Table 15's paper-window arm is L2-13 at these same
    # three seeds, so that point is already on the curve. Adding it here
    # would give one run file two job ids.
    for end in (2, 3, 4, 6, 7, 8, 10, 11, 12, 14):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "layer_cliff", "fox", "pope", "adversarial", seed=seed,
                intervention_layers=f"2-{end}",
                note=f"V11: cumulative window L2-{end}, one layer at a time",
            ))

    # -- 2nd: Table 1's missing columns, for the four cheap baselines --------
    # The paper's Table 1 is three POPE splits x seven methods. Ours is
    # complete down the adversarial column and along the `sampling` and `fox`
    # rows; the five compared methods exist on adversarial only. These four
    # are 0.9 h per job. OPERA is not, and goes last.
    for seed in SEEDS_BREADTH:
        for split in ("popular", "random"):
            for method in ("vcd", "icd", "sid", "causalmm"):
                jobs.append(Job(
                    "table1_methods", method, "pope", split, seed=seed,
                    note=f"Table 1, {split} split -- completes the column",
                ))

    # OPERA needs nothing here, which cost an hour of planning to notice.
    # It already has all three splits -- the loop over `_pope_splits()`
    # above covers them -- and it runs GREEDY, so one run per split is
    # complete and seeds do not apply. A first estimate costed it at 31 h
    # for "two missing splits x three seeds"; both halves of that were
    # wrong. Deterministic arms are complete at n=1, and the plan already
    # said so.

    # ---- Round 17 --------------------------------------------------------
    # Two questions, both opened by r16, plus whatever r16 left unfinished --
    # session 5 never reported and two L2-14 jobs were cut at the wall, and
    # both are picked up automatically because resume is keyed on the run
    # file, not on the round.

    # V12a. Where exactly does the live region end?
    # r16 left a three-layer gap: L4-17 keeps 99% of the effect and L8-21
    # keeps none of it, and starts 5, 6 and 7 are untested. Matched width 14
    # throughout, so only the start moves.
    #
    # Its OWN target, not `layer_cliff`. `pair_key` groups on target and
    # seed, and a group cannot be split across sessions, so folding these
    # into layer_cliff grew that group to 13 jobs -- 11.9 h against a 9 h
    # session. tests/test_plan.py::TestPriorityPartition caught it. The
    # separation is also honest: layer_cliff is the cumulative curve from a
    # fixed start, this is a fixed-width window being slid.
    for start in (5, 6, 7):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "layer_boundary", "fox", "pope", "adversarial", seed=seed,
                intervention_layers=f"{start}-{start + 13}",
                note=f"V12a: the untested boundary, start L{start}",
            ))

    # V12b. Is layer IDENTITY interchangeable, or did the step table mean
    # something? r16's paired steps say layers 3, 7, 8 and 12 add and that
    # 4, 5, 6 and 9 do not -- but it also says no layer is necessary, because
    # those steps are marginals conditional on the window. The direct test is
    # to run the two sets ALONE, as non-contiguous windows.
    #
    # If identity matters, {3,7,8,12} beats {4,5,6,9} clearly. If the steps
    # were pure path-dependence, the two are the same arm with different
    # labels. Nothing else in this suite separates those two readings.
    for layers, why in (("3,7,8,12", "the four that added"),
                        ("4,5,6,9", "four that added nothing")):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "layer_identity", "fox", "pope", "adversarial", seed=seed,
                intervention_layers=layers,
                note=f"V12b: {why}, run alone",
            ))

    # ---- Round 18: validate r17's localisation out of sample --------------
    # V13. r17 found {3,7,8,12} worth +1.64 and {4,5,6,9} worth +0.02, a
    # 1.62-point gap at p < 0.0001 -- the largest single finding in this
    # audit. It has one weakness and this round is only about that weakness.
    #
    # The two sets were SELECTED from r16's step table, which was measured on
    # POPE-adversarial at seeds 42/43/44; V12b then confirmed them on the
    # same split at the same seeds. That is a confirmation on the data that
    # chose the hypothesis, not an out-of-sample test. The selection was made
    # on intervals excluding zero rather than on point estimates, so it is
    # not noise-mining -- but "these four layers" is a claim about the model
    # and has only ever been checked on one split.
    #
    # The two other POPE splits are the cheapest honest test: same model,
    # same layers, different questions and different images. If the
    # localisation is a property of the model it transfers; if {3,7,8,12} is
    # partly an artefact of adversarial, it will not.
    #
    # Both sets on both splits, because a gap that shrinks is only
    # interpretable if the dead set stayed dead.
    for split in ("popular", "random"):
        for layers, why in (("3,7,8,12", "the live four"),
                            ("4,5,6,9", "the dead four")):
            for seed in SEEDS_BREADTH:
                jobs.append(Job(
                    "layer_identity", "fox", "pope", split, seed=seed,
                    intervention_layers=layers,
                    note=f"V13: {why}, out of sample on {split}",
                ))

    # The baseline each is read against, on splits where `fox off` has never
    # run. Without it the comparison has no zero.
    for split in ("popular", "random"):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "layer_identity", "fox", "pope", split, seed=seed,
                mode="off",
                note=f"V13: the no-intervention baseline on {split}",
            ))

    # ---- Tables 4 and 12, the last paper artefact of the method ----------
    # V14. The paper prints this table twice -- "temporal anchor" in the main
    # text, "query position" in the appendix, identical rows -- and names five
    # policies. The released code implements ONE, `tail_n = 1`, which during
    # generation is y_prev and never x_last. So the configuration the paper
    # DESCRIBES as its main one, `x_last + y_{t-1}`, has never been run by
    # anyone, including the authors' own harness.
    #
    # y_prev is the default and is already archived, so only four arms are
    # new. Both benchmarks, because the paper reports accuracy and CHAIR
    # together and this project has repeatedly found them disagreeing.
    for anchor in ("x_last", "both", "mean_all", "random"):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "table4", "fox", "pope", "adversarial", seed=seed,
                anchor=anchor,
                note=f"V14: query position = {anchor}",
            ))
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "table4", "fox", "chair", "val2014_500", seed=seed,
                anchor=anchor,
                note=f"V14: query position = {anchor}, CHAIR",
            ))

    # ---- Round 20: the one power gap worth closing ------------------------
    # V15 in docs/VALIDATION.md. r18 tested r17's localisation out of sample
    # and the gap came back +0.66 on popular (p < 0.0001) and +0.06 on random
    # (p = 0.76). The random result was read as underpowered rather than
    # negative, and that reading has to be checked rather than assumed: the
    # whole intervention is only +0.62 there, a proportional gap would be
    # about +0.39, and three seeds resolved +-0.26.
    #
    # Ten seeds is the project's tier-1 width and shrinks the interval by
    # roughly 1.8x, to about +-0.15 -- enough to separate +0.39 from zero.
    #
    # POPE and not CHAIR on purpose. More seeds shrink the GENERATION draw;
    # POPE uses all 3000 questions so that is the only variance it has. CHAIR
    # is limited by its 500-image draw, which no seed count touches (r19).
    for split in ("popular", "random"):
        for layers in ("3,7,8,12", "4,5,6,9"):
            for seed in SEEDS_FULL[3:]:
                jobs.append(Job(
                    "layer_identity", "fox", "pope", split, seed=seed,
                    intervention_layers=layers,
                    note=f"V15: {layers} on {split}, seeds 4-10",
                ))
        for seed in SEEDS_FULL[3:]:
            jobs.append(Job(
                "layer_identity", "fox", "pope", split, seed=seed, mode="off",
                note=f"V15: no-intervention baseline on {split}, seeds 4-10",
            ))

    # ---- Round 21: MME, the first benchmark outside POPE and CHAIR -------
    # V16 in docs/VALIDATION.md. Figures 5 and 18 report MME results that the
    # release ships no script for, so there is nothing to transcribe and this
    # harness is written from the benchmark's own definition.
    #
    # The arms are the minimum that makes the number mean something: the
    # baseline, the full method, and `off`. Without `off` an MME gain cannot
    # be split between the intervention and the dual-pass fusion -- which is
    # the split that mattered on POPE, where `off` turned out to carry +2.21
    # of Fox's +5.03.
    #
    # Three seeds. MME scores 2374 questions, so the sampling draw is the
    # only variance it has, and three is this project's breadth width.
    for method, mode, why in (
        ("sampling", "as_implemented", "baseline"),
        ("fox", "as_implemented", "the full method"),
        ("fox", "off", "fusion only, no intervention"),
    ):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "mme", method, "mme", "test", seed=seed,
                mode=mode if method == "fox" else "as_implemented",
                note=f"V16: MME, {why}",
            ))

    # ---- Round 22: MME at ten seeds ------------------------------------
    # V17. r21 found the audit's strongest single claim -- on MME the
    # intervention SUBTRACTS: `fox off` scores 1762.1 against `fox`'s
    # 1691.9, split as +97.1 Perception and -29.6 Cognition. MME is the
    # first benchmark here with a reasoning half, so POPE and CHAIR could
    # not have shown it either way.
    #
    # It rests on three seeds, and the Cognition half is 260 questions out
    # of 2374. A claim that inverts the paper's own result deserves the
    # same width this project demanded of V15 before believing it, so the
    # remaining seven seeds run on all three arms.
    #
    # The baseline arm is included rather than trimmed: it is the cheapest
    # of the three (single pass, 0.579 s/sample against 1.105) and without
    # it the ten-seed interval for `fox - baseline` cannot be stated
    # alongside the one for `fox off - fox`.
    for method, mode, why in (
        ("sampling", "as_implemented", "baseline"),
        ("fox", "as_implemented", "the full method"),
        ("fox", "off", "fusion only, no intervention"),
    ):
        for seed in SEEDS_FULL[3:]:
            jobs.append(Job(
                "mme", method, "mme", "test", seed=seed,
                mode=mode if method == "fox" else "as_implemented",
                note=f"V17: MME at ten seeds, {why}",
            ))

    # ---- Round 24: close the compared-method gaps that code can close ----
    # The audit of our baselines against their reference code found no
    # decoding-rule defect, but it did find protocol differences that were
    # never run. Each arm below tests one of them; a gap that survives its
    # arm is then recorded as unexplained rather than assumed to be ours.
    #
    # V18: CausalMM under its OWN POPE harness. The release appends "Please
    # answer this question with one word." and samples at top_p=1; we send
    # the bare question at top_p=0.9. Without the suffix the first token can
    # be neither Yes nor No, and the released parser scores those as "yes".
    # Adversarial and popular carry the gaps (-3.41, -1.95).
    for split in ("adversarial", "popular"):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "causalmm_protocol", "causalmm", "pope", split, seed=seed,
                prompt_template_id="pope_causalmm", top_p=1.0,
                note="V18: CausalMM with its own suffix and top_p=1",
            ))

    # r24's six V18 jobs all died with CUDA OOM on the fourth sample, in under
    # two minutes, while the same method at the shared protocol ran 3000. The
    # failing allocation was 28.0 MiB with 26.8 MiB free, which is one MLP
    # tensor of a 2 x 633-token prefill. The two changes in that arm are the
    # prompt suffix (+8 tokens) and top_p=1; this pulls them apart, on 20
    # samples each. If the OLD config also dies, the code regressed or the
    # headroom was always this thin; if only the suffix dies, it is the margin.
    for label, kw in (
        ("shared protocol, seed 98 (control)", {}),
        ("suffix only", {"prompt_template_id": "pope_causalmm"}),
        ("top_p=1 only", {"top_p": 1.0}),
    ):
        jobs.append(Job(
            "causalmm_oom_probe", "causalmm", "pope", "adversarial",
            seed=98 if not kw else 45,
            limit=20, note=f"OOM probe, 20 samples: {label}", **kw))

    # r25 showed the control above OOMs too, on both GPUs, so suffix and top_p
    # are not the cause. Two more probes, run with the per-GPU memory log that
    # generate.py now prints: the single-pass baseline as a control for what a
    # healthy load looks like, and Fox on MMBench, the arm that died on a long
    # prompt after minutes of working.
    jobs.append(Job(
        "causalmm_oom_probe", "sampling", "pope", "adversarial", seed=99,
        limit=20, note="OOM probe: the single-pass baseline, for the memory log"))
    jobs.append(Job(
        "causalmm_oom_probe", "fox", "mmbench", "dev", seed=45, limit=40,
        note="OOM probe: Fox on MMBench, long prompts, for the memory log"))

    # V19: SID at cd_alpha=1.0. pope_eval.py parses --cd-alpha 1 but never
    # passes it on, so the released run used 0.5; whether the paper's row
    # came from a checkout that honoured the flag is not recoverable. The
    # gap is -1.54 under greedy too, so it is not a sampling effect. This is
    # a sweep over a guessed hyperparameter, and is labelled as one.
    for seed in SEEDS_BREADTH:
        jobs.append(Job(
            "sid_alpha", "sid", "pope", "adversarial", seed=seed, alpha=1.0,
            note="V19: SID with cd_alpha=1.0 instead of the released 0.5",
        ))

    # Table 9's two missing POPE splits for the compared methods: only
    # adversarial was run greedy for VCD and SID.
    for method in ("vcd", "sid"):
        for split in ("random", "popular"):
            jobs.append(Job(
                "table9_methods", method, "pope", split, decoding="greedy",
                note="released --sample-greedy default, remaining splits",
            ))

    # OPERA at its own 10-token protocol on the two other splits. On
    # adversarial this gives 81.13, the paper's number to the digit, so Fox's
    # OPERA cells most likely are OPERA-protocol numbers; these two splits
    # test that on cells where it is not already known to hold.
    for split in ("random", "popular"):
        jobs.append(Job(
            "opera_protocol", "opera", "pope", split, decoding="greedy",
            max_new_tokens=10,
            note="OPERA's own 10-token harness on the remaining splits",
        ))

    # ---- InstructBLIP-vicuna-7b: the paper's InstructBLIP columns -------- #
    # Tables 1, 2 and 8 (and Figures 16 and 21) report a second backbone. It
    # runs the release's SECOND copy of the intervention -- H_vis-only head
    # scoring, layers 4-10, k=0.4 -- so these arms are a DIFFERENT METHOD from
    # `fox` and carry their own method names; see docs/DEVIATIONS.md 3.16.
    #
    # Three seeds, a breadth tier: the question is whether the paper's
    # InstructBLIP column is in reach at all, not the interval on it, and this
    # backbone has never been run here. Priority is last so that no existing
    # round's `plan plan` changes. Costs are ESTIMATES (INSTRUCTBLIP_COST_FACTOR).
    #
    # k, tau_js and the window are left None ON PURPOSE: pair_key includes k
    # and tau_js, so setting them on the fox arm alone would split it from its
    # own baseline. The method resolves them (0.4, 0.15, 4-10) and records the
    # resolved values in every record's provenance.
    #
    # system_prompt_id="none": InstructBLIP has no system message, and a run
    # file must not claim `llava_v1` for a prompt that does not contain it.
    for seed in SEEDS_BREADTH:
        for method in ("sampling_instructblip", "fox_instructblip"):
            for split in _pope_splits():
                jobs.append(Job(
                    "table1_instructblip", method, "pope", split, seed=seed,
                    model_id=INSTRUCTBLIP_MODEL_ID, system_prompt_id="none",
                    note="InstructBLIP POPE accuracy (T1) and F1 (T8)"))
            jobs.append(Job(
                "table2_instructblip", method, "chair", "val2014_500",
                seed=seed, model_id=INSTRUCTBLIP_MODEL_ID,
                system_prompt_id="none", note="InstructBLIP CHAIR (T2)"))

    # The paper says tau_JS = 0.2 for InstructBLIP; the release's InstructBLIP
    # code never passes it on, so the arm above runs 0.15 (DEVIATIONS 3.16).
    # Both readings are run, so the distance between "what the release did"
    # and "what the paper says" is a measurement rather than a choice. Fox only:
    # the baseline has no tau.
    for seed in SEEDS_BREADTH:
        for split in _pope_splits():
            jobs.append(Job(
                "table1_instructblip", "fox_instructblip", "pope", split,
                seed=seed, tau_js=0.2, model_id=INSTRUCTBLIP_MODEL_ID,
                system_prompt_id="none",
                note="InstructBLIP at the paper's stated tau_JS=0.2"))
        jobs.append(Job(
            "table2_instructblip", "fox_instructblip", "chair",
            "val2014_500", seed=seed, tau_js=0.2,
            model_id=INSTRUCTBLIP_MODEL_ID, system_prompt_id="none",
            note="InstructBLIP CHAIR at the paper's stated tau_JS=0.2"))

    # VCD and ICD on InstructBLIP (docs/DEVIATIONS.md 3.23), the two compared
    # baselines of Tables 1/2/8's InstructBLIP column that are well-defined
    # there. SID and CausalMM are NOT planned: see 3.23 for why they cannot be
    # run as specified. Same three seeds and splits as the pair above, same
    # sampling_instructblip baseline; costs are ESTIMATES (the InstructBLIP
    # factor applied to the LLaVA dual / split-branch cost).
    for seed in SEEDS_BREADTH:
        for method in ("vcd_instructblip", "icd_instructblip"):
            for split in _pope_splits():
                jobs.append(Job(
                    "table1_instructblip", method, "pope", split, seed=seed,
                    model_id=INSTRUCTBLIP_MODEL_ID, system_prompt_id="none",
                    note="InstructBLIP POPE accuracy (T1) and F1 (T8)"))
            jobs.append(Job(
                "table2_instructblip", method, "chair", "val2014_500",
                seed=seed, model_id=INSTRUCTBLIP_MODEL_ID,
                system_prompt_id="none", note="InstructBLIP CHAIR (T2)"))

    # ---- Table 10 / Table 3: Qwen3-VL-8B and InternVL3-8B ----------------
    # Sampling and Fox, POPE-Adversarial (3000 q) and CHAIR val2014_500, seeds
    # 42-44. VCD and SID rows are NOT planned: their negative branches are
    # LLaVA-specific here (VCD's noised pixel_values, SID's CT2S read) and the
    # Table 10 claim is Fox against sampling. Priority is last so no existing
    # round's `plan plan` changes. Costs are a GUESS
    # (RECENT_BACKBONE_COST_FACTOR).
    #
    # k, tau_js and the window are left None ON PURPOSE, as for InstructBLIP:
    # pair_key includes k and tau_js, so setting them on the fox arm alone would
    # split it from its own baseline. The method resolves D.1's values (k=0.4,
    # tau_js=0.2, alpha=2, beta=0.1) and Table 15's window and records them in
    # every run's provenance.
    for target, model_id, tag in (
            ("table10_qwen3vl", QWEN3VL_MODEL_ID, "qwen3vl"),
            ("table10_internvl3", INTERNVL3_MODEL_ID, "internvl3")):
        for seed in SEEDS_BREADTH:
            for method in (f"sampling_{tag}", f"fox_{tag}"):
                jobs.append(Job(
                    target, method, "pope", "adversarial", seed=seed,
                    model_id=model_id, system_prompt_id="none",
                    note=f"Table 10 {tag} POPE-Adversarial"))
                jobs.append(Job(
                    target, method, "chair", "val2014_500", seed=seed,
                    model_id=model_id, system_prompt_id="none",
                    note=f"Table 10 {tag} CHAIR"))

    # Table 10, Qwen3-VL POPE with the one-word suffix. r32-r37 measured Qwen3-VL
    # Sampling at 67.8 against the paper's 86.43, with 902 of 3000 answers
    # (30%) the single token "Based" (the start of "Based on the image ..."):
    # POPE generates one token, and the released parser scores any answer
    # without a negation as "yes". The paper states no prompt for these
    # backbones. This arm appends "Please answer this question with one
    # word." (the template CausalMM's own harness uses, V18) and nothing else;
    # it is a labelled variant, NOT a replacement for the table-10 rows above.
    for seed in SEEDS_BREADTH:
        for method in ("sampling_qwen3vl", "fox_qwen3vl"):
            jobs.append(Job(
                "table10_qwen3vl_oneword", method, "pope", "adversarial",
                seed=seed, model_id=QWEN3VL_MODEL_ID, system_prompt_id="none",
                prompt_template_id="pope_causalmm",
                note="Table 10 Qwen3-VL POPE-Adversarial, one-word suffix"))

    # Shikra on POPE at 10 generated tokens. r31 measured Sampling at 64.7 /
    # 64.1 / 64.6 against the paper's 81.6 / 80.2 / 75.6, with 21% of answers a
    # sentence ("There is no ...") cut to one token ("There"), which the
    # released parser scores as "yes": LLaVA answers Yes/No at once, Shikra does
    # not. The harness generates ONE token for POPE, so a truncated negation is
    # read as an affirmation. This reruns Sampling and Fox at 10 tokens (the
    # length OPERA's harness uses, which reproduced OPERA's row to the digit)
    # to test that explanation; it is a diagnostic arm, not a replacement for
    # the 1-token rows, which are the Fox harness.
    for seed in SEEDS_BREADTH:
        for method in ("sampling_shikra", "fox_shikra"):
            for split in _pope_splits():
                jobs.append(Job(
                    "table1_shikra_len10", method, "pope", split, seed=seed,
                    model_id=SHIKRA_MODEL_ID, max_new_tokens=10,
                    note="Shikra POPE at 10 tokens: is the gap truncation?"))

    # ---- Table 11: MMBench and MathVista-MC (V20) ----------------------
    # Not frozen into any round yet. LLaVA-1.5, sampling, three seeds. The
    # paper's rows are Sampling, VCD and Fox on MMBench and Sampling and Fox
    # on MathVista; no `fox off` arm here, because Table 11 does not have one
    # and the first question is whether the table reproduces at all. If it
    # does not, or if it does, `off` is the cheap follow-up that separates
    # the fusion from the intervention, as it did on POPE and MME.
    for method in ("sampling", "vcd", "fox"):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "table11_mmbench", method, "mmbench", "dev", seed=seed,
                note=f"V20: MMBench dev, {method}",
            ))
    for method in ("sampling", "fox"):
        for seed in SEEDS_BREADTH:
            jobs.append(Job(
                "table11_mathvista", method, "mathvista", "testmini_mc500",
                seed=seed, note=f"V20: MathVista MC500, {method}",
            ))

    # ---- Table 1, compared methods at the paper's ten seeds -------------- #
    # The paper's Tables 1 and 2 are "the best results averaged over 10
    # independent runs". Sampling and Fox have ten seeds on adversarial;
    # VCD, ICD, SID and CausalMM have three, so their intervals were wider than
    # the two arms they are compared with. Seven more seeds each, adversarial
    # only (where the gaps live), at the shared protocol. SID stays at the
    # released cd_alpha=0.5 and CausalMM at the shared protocol, because V18 and
    # V19 test the alternatives separately and must not be mixed into these.
    for method in ("vcd", "icd", "sid", "causalmm"):
        for seed in SEEDS_FULL[3:]:
            jobs.append(Job(
                "table1_methods_10seeds", method, "pope", "adversarial",
                seed=seed,
                note=f"{method}: seeds 45-51, to match the ten of Sampling and Fox"))

    # ---- Table 11 follow-up: `fox off` ------------------------------------ #
    # The same split V17 made on MME and V8/V15 made on POPE: Fox minus
    # baseline mixes the dual-pass fusion with the intervention, and `off` runs
    # the fusion alone. Table 11 has no such arm, so it is ours, and cheap
    # (MMBench is one pass of a short answer; MathVista MC500 is a few minutes).
    for seed in SEEDS_BREADTH:
        jobs.append(Job(
            "table11_mmbench_off", "fox", "mmbench", "dev", seed=seed,
            mode="off", note="MMBench: fusion only, no intervention"))
        jobs.append(Job(
            "table11_mathvista_off", "fox", "mathvista", "testmini_mc500",
            seed=seed, mode="off",
            note="MathVista MC500: fusion only, no intervention"))

    # ---- Shikra-7B: the paper's Shikra columns (Tables 1, 2, 8) ---------- #
    # Not frozen into any round; DEVIATIONS 3.20. Three seeds, a breadth tier,
    # last in plan order so no existing round's `plan plan` changes. Costs are
    # ESTIMATES (SHIKRA_COST_FACTOR) and exclude the per-session ~26.7 GiB
    # fetch and merge.
    #
    # k, tau_js and the window are None ON PURPOSE, as for InstructBLIP:
    # pair_key includes k and tau_js, so setting them on the fox arm alone
    # would split it from its own baseline. The method resolves the paper's
    # values (3-10, k=0.4, tau_js=0.2) and records them in every record.
    # system_prompt_id stays llava_v1: Shikra's system message is that string.
    for seed in SEEDS_BREADTH:
        for method in ("sampling_shikra", "fox_shikra"):
            for split in _pope_splits():
                jobs.append(Job(
                    "table1_shikra", method, "pope", split, seed=seed,
                    model_id=SHIKRA_MODEL_ID,
                    note="Shikra POPE accuracy (T1) and F1 (T8)"))
            jobs.append(Job(
                "table2_shikra", method, "chair", "val2014_500", seed=seed,
                model_id=SHIKRA_MODEL_ID, note="Shikra CHAIR (T2)"))

    # ---- Table 11, CircularEval: does the MMBench LEVEL move to ~63? ------ #
    # NOT frozen into any round. V20 prediction 1 failed (Sampling 71.96
    # against the paper's 63.1) and the leading explanation is that the
    # paper's number is CircularEval, which this tests on one arm per method.
    # Seed 42 ONLY: the question is whether the level moves about nine
    # points, which one seed answers; the seed-to-seed spread of the single
    # pass was a few tenths. Each question is asked once per cyclic rotation
    # of its options, so the run is about 3-4x a single pass (ESTIMATE: at
    # most 4 x 4377 rows; the real row count is the sum of the questions'
    # option counts). Last in plan order so no existing round changes.
    for method in ("sampling", "fox", "vcd"):
        jobs.append(Job(
            "table11_mmbench_circular", method, "mmbench_circular", "dev",
            seed=42,
            note=f"V20 CircularEval: MMBench dev, {method}, all rotations"))

    # r44: three experiments that answer a question a result left open.
    #
    # 1. CircularEval at seeds 43 and 44. V20b prediction 4 said Fox - Sampling
    #    lies in [-2.0, +2.5]; the one seed (42) gave +3.29 (VALIDATION V20b).
    #    One seed cannot say whether that is the effect or draw noise, and the
    #    Fox file there is a union of two sessions.
    for seed in (43, 44):
        for method in ("sampling", "fox", "vcd"):
            jobs.append(Job(
                "table11_mmbench_circular", method, "mmbench_circular", "dev",
                seed=seed,
                note=f"V20b follow-up: CircularEval, {method}, seed {seed}"))
    # 2. InternVL3 POPE with the one-word suffix. Qwen3-VL's 18-point gap was
    #    the prompt and Fox - Sampling went from +2.05 to -0.43 once it was
    #    fixed (V22). InternVL3 has the same truncation at ~6% under the bare
    #    question and Fox - Sampling is +3.2 there, four times the paper's.
    for seed in SEEDS_BREADTH:
        for method in ("sampling_internvl3", "fox_internvl3"):
            jobs.append(Job(
                "table10_internvl3_oneword", method, "pope", "adversarial",
                seed=seed, model_id=INTERNVL3_MODEL_ID, system_prompt_id="none",
                prompt_template_id="pope_causalmm",
                note="Table 10 InternVL3 POPE-Adversarial, one-word suffix"))
    # 3. Table 15, LLaVA-1.5's automatic window L3-15 (the paper's 81.27), the
    #    one cell of the table with a paper value and no run of ours.
    for seed in SEEDS_BREADTH:
        jobs.append(Job("table15", "fox", "pope", "adversarial", seed=seed,
                        intervention_layers="3-15",
                        note="Table 15: the paper's automatic window for LLaVA-1.5"))

    # r45: the VCD and SID rows of Table 10, on the ports of DEVIATIONS 3.27.
    # POPE-Adversarial and CHAIR, seeds 42-44, bare question (the rows of the
    # Sampling and Fox arms they sit beside); Qwen3-VL also with the one-word
    # suffix, where Sampling and Fox already have rows (V22) and POPE is cheap.
    # InternVL3 with the suffix waits on that backbone's Sampling/Fox result.
    for tag, model_id in (("qwen3vl", QWEN3VL_MODEL_ID), ("internvl3", INTERNVL3_MODEL_ID)):
        for seed in SEEDS_BREADTH:
            for m in ("vcd", "sid"):
                jobs.append(Job(
                    "table10_contrastive", f"{m}_{tag}", "pope", "adversarial",
                    seed=seed, model_id=model_id, system_prompt_id="none",
                    note=f"Table 10 {tag} {m.upper()} POPE-Adversarial"))
                jobs.append(Job(
                    "table10_contrastive", f"{m}_{tag}", "chair", "val2014_500",
                    seed=seed, model_id=model_id, system_prompt_id="none",
                    note=f"Table 10 {tag} {m.upper()} CHAIR"))
    for seed in SEEDS_BREADTH:
        for m in ("vcd", "sid"):
            jobs.append(Job(
                "table10_qwen3vl_oneword", f"{m}_qwen3vl", "pope", "adversarial",
                seed=seed, model_id=QWEN3VL_MODEL_ID, system_prompt_id="none",
                prompt_template_id="pope_causalmm",
                note="Table 10 Qwen3-VL POPE-Adversarial, one-word suffix"))

    # ---- Figures 16 and 17: k, tau_JS, beta on InstructBLIP and Shikra ----- #
    # "Parameter sensitivity ... on captioning performance (CHAIR_S, CHAIR_I
    # and F1), evaluated on 500 COCO samples." The paper's grids are not
    # printed, so these are ours: four values of k and of tau_JS and three of
    # beta around the defaults (k 0.4, tau_JS 0.2, beta 0.1). One seed, because
    # CHAIR's variance is dominated by the 500-image draw that more seeds do not
    # touch (DEVIATIONS 3.8), so a sweep is read as a curve, not as intervals.
    # InstructBLIP pins tau_JS=0.2 (the paper's value; the method's own default
    # is the release's 0.15) in the k and beta sweeps so every point shares the
    # base that the tau_JS=0.2 arm already measured.
    sweeps = (
        ("k", (0.2, 0.3, 0.5, 0.6)),
        ("tau_js", (0.1, 0.15, 0.25, 0.3)),
        ("beta", (0.05, 0.2, 0.3)),
    )
    for backbone, method, model_id, extra, target in (
        ("InstructBLIP", "fox_instructblip", INSTRUCTBLIP_MODEL_ID,
         {"system_prompt_id": "none"}, "fig16_instructblip"),
        ("Shikra", "fox_shikra", SHIKRA_MODEL_ID, {}, "fig17_shikra"),
    ):
        for name, values in sweeps:
            for v in values:
                kw = dict(extra)
                if backbone == "InstructBLIP" and name != "tau_js":
                    kw["tau_js"] = 0.2
                kw[name] = v
                jobs.append(Job(
                    target, method, "chair", "val2014_500", seed=42,
                    model_id=model_id,
                    note=f"{backbone}: {name}={v} (Figure {16 if backbone == 'InstructBLIP' else 17})",
                    **kw))

    # ---- Table 15 on the other backbones: manual vs automatic window ------- #
    # The paper lists a manual and an automatic layer window per backbone. They
    # coincide for InstructBLIP (4-10 / 4-10) and Qwen3-VL (3-10 / 3-10), so only
    # Shikra (3-10 vs 3-11) and InternVL3 (3-11 vs 3-12) have a second window to
    # run; the first is each method's default and is already in Tables 1 and 10.
    # POPE-adversarial, sampling, three seeds, as for LLaVA.
    for seed in SEEDS_BREADTH:
        jobs.append(Job(
            "table15_other", "fox_shikra", "pope", "adversarial", seed=seed,
            model_id=SHIKRA_MODEL_ID, intervention_layers="3-11",
            note="Table 15: Shikra automatic window 3-11"))
        jobs.append(Job(
            "table15_other", "fox_internvl3", "pope", "adversarial", seed=seed,
            model_id=INTERNVL3_MODEL_ID, intervention_layers="3-12",
            system_prompt_id="none",
            note="Table 15: InternVL3 automatic window 3-12"))

    # ---- MathVista MC500 at ten seeds -------------------------------------- #
    # r27: Fox - Sampling was -1.33 (-1.0, -2.4, -0.6), the opposite sign to the
    # paper's +0.63, not resolved at three seeds (90% t-interval [-2.93, +0.26]).
    # Seven more seeds for Sampling, Fox and `fox off`, as V17 did for MME.
    for method, mode in (("sampling", "as_implemented"),
                         ("fox", "as_implemented"), ("fox", "off")):
        for seed in SEEDS_FULL[3:]:
            jobs.append(Job(
                "table11_mathvista_10seeds", method, "mathvista",
                "testmini_mc500", seed=seed,
                mode=mode if method == "fox" else "as_implemented",
                note=f"MathVista MC500 seeds 45-51: {method} {mode}"))

    # ---- OPERA on CHAIR (Table 2's OPERA row, Table 9's OPERA CHAIR cell) -- #
    # Needs the retrospection-rollback, which fox/opera.py now implements.
    # Beam search is deterministic, so ONE run on val2014_500 is the whole arm
    # (the paper prints identical numbers in Tables 2 and 9). Paper, LLaVA-1.5:
    # CHAIR_S 49.00, CHAIR_I 13.52.
    #
    # COST, the part that decides how it is scheduled. Priced from BEAM_COST_S
    # at the full 512 tokens: 500 x (0.547 + 512 x 6 x 0.0948) = 145 900 s =
    # 40.5 GPU-hours, which is the figure docs/PAPER_AUDIT.md records. That is
    # an UPPER bound -- beams finish at EOS, and a caption is typically ~100
    # tokens, which would be ~8 h -- but it is also a bound that ignores two
    # things that push the other way: the speculative forwards read a KV cache
    # that grows with the response, and every rewind re-runs up to ~500 tokens
    # of prefill. Nothing here has been measured on a GPU. Plan for 40 h until
    # the first chunk's `_job_times.tsv` says otherwise.
    #
    # ONE JOB CANNOT BE ONE JOB. run_session DEFERs any job whose estimate is
    # above the session's remaining budget, so a 40.5 h job in a 10 h session
    # is deferred forever and the session runs empty. It is therefore written
    # as chunks of OPERA_CHAIR_CHUNK samples on the SAME run file: `--limit` is
    # cumulative and resume is keyed on the file, so chunk k asks for
    # k * 100 records and generates only the ones not there yet. A chunk is
    # scheduled only once the file holds its predecessors' records
    # (`pending_jobs`), i.e. one chunk per round, after the previous round's
    # zip has been ingested and archived. Five chunks, ~8.1 h each at the
    # upper bound.
    n_chair = N_SAMPLES[("chair", "val2014_500")]
    for lo in range(0, n_chair, OPERA_CHAIR_CHUNK):
        hi = min(lo + OPERA_CHAIR_CHUNK, n_chair)
        jobs.append(Job(
            "table2_opera", "opera", "chair", "val2014_500",
            decoding="greedy",
            limit=None if hi == n_chair else hi,
            resume_from=lo,
            note=(f"OPERA with rollback on CHAIR, samples {lo}-{hi - 1} of "
                  f"{n_chair}; ~{OPERA_CHAIR_UPPER_BOUND_H:.0f} h in all"),
        ))

    return jobs


#: The full plan, ordered by priority: main tables, then the mechanism audit,
#: then the sensitivity sweeps.
PLAN: List[Job] = _build_plan()



# --------------------------------------------------------------------------- #
# sharding across independent sessions
# --------------------------------------------------------------------------- #
#: Session 1 when ``--pilot`` is set, pinned rather than cost-balanced.
#:
#: It answers exactly one question: **do the paper's numbers reproduce?**
#: Nothing about mechanism, because that only becomes worth asking once there
#: is a result to explain. If Fox does not beat the baseline here, every
#: control downstream is measuring a difference that does not exist.
#:
#: Cost-balancing optimises the wrong thing for this. It would give session 1 a
#: baseline on one split and the method on another, and ten GPU hours later
#: nothing could be compared.
#:
#: Six jobs, baseline and method on each of the paper's three main tables:
#:
#:   Table 1  POPE-adversarial   the hardest split, largest claimed POPE gain
#:                               (76.77 -> 81.93); the random and popular gaps
#:                               are inside sampling noise anyway
#:   Table 2  CHAIR              where the headline lives: 57.60 -> 46.40, and
#:                               the abstract's "29.1% over SID" is a CHAIR
#:                               number. 500 captions also cost less than 3000
#:                               POPE questions
#:   Table 9  CHAIR greedy       the paper's own de-randomisation. Greedy is
#:                               deterministic, so with one seed it is a
#:                               SHARPER reproducibility signal than sampling,
#:                               which carries its own variance
#:
#: VCD is deliberately absent. What this repo can run is VCD's noised branch
#: inside Fox's fusion (see docs/DEVIATIONS.md), not VCD proper, so its row
#: says nothing about whether the paper reproduces.
PILOT_SESSIONS: Tuple[Tuple[Dict[str, object], ...], ...] = (
    (
        {"target": "table1", "method": "sampling", "split": "adversarial"},
        {"target": "table1", "method": "fox", "split": "adversarial"},
        {"target": "table2", "method": "sampling", "benchmark": "chair"},
        {"target": "table2", "method": "fox", "benchmark": "chair"},
        {"target": "table9", "method": "sampling", "benchmark": "chair"},
        {"target": "table9", "method": "fox", "benchmark": "chair"},
    ),
)

#: Defaults applied under each session's selectors, so they stay readable.
_PILOT_DEFAULTS = (
    {"benchmark": "pope", "split": "adversarial", "decoding": "sampling",
     "mode": "as_implemented", "logit_dtype": "native"},
)


def _pilot_defaults_for(spec: Dict[str, object], base: Dict[str, object]
                        ) -> Dict[str, object]:
    """Merge a selector over the session defaults, letting it override them.

    A CHAIR selector has to drop the POPE split, and a Table 9 selector has to
    set greedy decoding, so the defaults cannot simply be unioned.
    """
    full = dict(base)
    full.update(spec)
    if full.get("benchmark") == "chair":
        full["split"] = "val2014_500"
    if spec.get("target") == "table9":
        full["decoding"] = "greedy"
    return full


def _matches(job: Job, spec: Dict[str, object]) -> bool:
    return all(getattr(job, k) == v for k, v in spec.items())


def pilot_jobs(jobs: Iterable[Job] = ()) -> List[List[Job]]:
    """The pinned opening sessions, as a list of job lists."""
    jobs = list(jobs) or PLAN
    out: List[List[Job]] = []
    for specs, defaults in zip(PILOT_SESSIONS, _PILOT_DEFAULTS):
        picked: List[Job] = []
        for spec in specs:
            full = _pilot_defaults_for(spec, defaults)
            for j in jobs:
                if _matches(j, full) and j not in picked:
                    picked.append(j)
                    break
            else:
                raise LookupError(f"pilot job not in the plan: {full}")
        out.append(picked)
    return out


def pending_jobs(
    jobs: Sequence[Job], runs_root: Optional[Path] = None,
) -> Tuple[List[Job], List[Job]]:
    """Split ``jobs`` into (to schedule, chunks waiting on an earlier chunk).

    A job is dropped when it is complete. It is HELD BACK, not dropped, when
    it is a chunk (``resume_from > 0``) whose run file does not yet hold the
    ``resume_from`` records its predecessors are expected to have written:
    ``limit`` is cumulative, so running it now would redo that work and
    overrun its own estimate. Which is why two chunks of one file are never
    scheduled in the same round -- the second only becomes ready once the
    first's session has been ingested and archived.

    Completeness is per JOB, not per run file: chunks share a file, so
    "this file is complete" would have dropped chunks 2..N the moment chunk 1
    finished.
    """
    jobs = list(jobs)
    rows = scan_progress(jobs, runs_root=runs_root)["rows"]
    keep: List[Job] = []
    waiting: List[Job] = []
    for job, row in zip(jobs, rows):  # type: ignore[arg-type]
        if row["complete"]:
            continue
        if int(row["done"]) < job.resume_from:
            waiting.append(job)
            continue
        keep.append(job)
    return keep, waiting


def partition_jobs(n_sessions: int, jobs: Iterable[Job] = (),
                   pilot: bool = False, *,
                   runs_root: Optional[Path] = None,
                   skip_done: bool = False) -> List[List[Job]]:
    """Split the plan into ``n_sessions`` cost-balanced, disjoint groups.

    Longest-processing-time-first: sort by estimated cost descending and give
    each job to whichever session is currently lightest. That is the standard
    greedy makespan heuristic and it matters here because a naive round-robin
    over 53 jobs whose costs range from 0.2 h to 2.3 h can leave one session
    with twice the work of another.

    ``skip_done`` drops already-finished jobs, as
    :func:`partition_by_priority` does. It is off by default here so this
    stays a pure function of the plan -- :func:`freeze_plan` turns it on,
    which is the only caller that should care about the disk. Without it the
    balanced order partitions the plan as first WRITTEN rather than as it
    REMAINS: freezing six sessions
    over a plan that is 241/277 done produced six sessions of 47 h each
    against a 10 h budget, every one of them flagged over budget, because 241
    jobs that resume in seconds were costed at their full price. The sessions
    would still have run the right work -- resume is keyed on the run file --
    but every number in the manifest, and so the session count the CI
    launches, would have been meaningless.

    **Reassignment is safe.** Editing the plan can move a job between
    sessions, but every job resumes from its own run file, whose name is
    derived from the configuration and not from the session. So a job half-done
    by session 2 and later reassigned to session 3 is continued by session 3
    rather than restarted, and nothing is lost or duplicated. This is why
    balance was preferred over a stable hash-based assignment.
    """
    if n_sessions < 1:
        raise ValueError("n_sessions must be >= 1")
    jobs = list(jobs) or PLAN

    if skip_done:
        jobs, _ = pending_jobs(jobs, runs_root)

    pinned: List[List[Job]] = []
    if pilot:
        pinned = pilot_jobs(jobs)
        if n_sessions <= len(pinned):
            raise ValueError(
                f"--pilot pins {len(pinned)} sessions; need more than that"
            )
        chosen = {id(j) for g in pinned for j in g}
        jobs = [j for j in jobs if id(j) not in chosen]
        n_sessions -= len(pinned)

    buckets: List[List[Job]] = [[] for _ in range(n_sessions)]
    loads = [0.0] * n_sessions
    for job in sorted(jobs, key=lambda j: -j.est_seconds()):
        i = min(range(n_sessions), key=lambda x: loads[x])
        buckets[i].append(job)
        loads[i] += job.est_seconds()
    # Within a session, run the cheap jobs first: a session that dies early
    # then leaves more completed jobs behind than one that began with a 2.3 h
    # job and got cut at 90%.
    rest = [sorted(b, key=lambda j: j.est_seconds()) for b in buckets]
    return [sorted(g, key=lambda j: j.est_seconds()) for g in pinned] + rest


def pair_key(job: Job) -> Tuple:
    """Jobs that must land in the same session: everything but the method.

    A session that holds a baseline without its method, or the reverse, has
    produced nothing comparable. Cost-balancing does not know that, so the
    units it balances are these groups rather than individual jobs.

    Seed is part of the key. Comparing seed 43's fox against seed 42's
    baseline would mix the generation draw into the gap, which is exactly the
    thing the seed replication exists to measure.
    """
    key = (job.target, job.benchmark, job.split, job.decoding, job.seed,
           job.mode, job.logit_dtype, job.system_prompt_id, job.wrapper_id,
           job.prompt_template_id, job.gamma, job.k, job.tau_js, job.alpha,
           job.limit)
    if job.target in ("table11_mmbench_circular", "table10_contrastive"):
        # Sampling, Fox and VCD at four rotations apiece total ~15 GPU-h, more
        # than a 12-hour Kaggle session holds, and a group is placed whole. The
        # arms are paired by seed and image anyway, so they may land apart.
        # The same for the VCD and SID rows of Table 10: two InternVL3 arms of
        # 5.6 h (POPE) or CHAIR's pair came to 11-19 h as one group.
        return key + (job.method,)
    return key


def partition_by_priority(
    budget_hours: float, jobs: Iterable[Job] = (),
    runs_root: Optional[Path] = None, skip_done: bool = True,
) -> List[List[Job]]:
    """Fill sessions in **plan order** until each reaches ``budget_hours``.

    The alternative, :func:`partition_jobs`, minimises makespan and so is the
    right choice when every job will be run. It is the wrong choice for a plan
    whose first tier is the decisive experiment and whose last is a sweep:
    longest-processing-time-first scatters the tiers across every session, so
    no prefix of the sessions answers anything. Here session 1 is the highest
    priority work that fits, session 2 the next, and stopping after any
    session leaves a coherent result.

    Already-finished jobs are dropped by default, so the sessions returned are
    the work that remains rather than the work the plan ever described.

    Args:
        budget_hours: per-session wall budget.
        jobs: defaults to :data:`PLAN`.
        runs_root: where to look for completed runs.
        skip_done: drop jobs whose run file is already complete.

    Returns:
        A list of sessions, each a list of jobs, in priority order.
    """
    if budget_hours <= 0:
        raise ValueError("budget_hours must be > 0")
    jobs = list(jobs) or PLAN

    if skip_done:
        jobs, _ = pending_jobs(jobs, runs_root)

    # Group while preserving first-appearance order.
    groups: Dict[Tuple, List[Job]] = {}
    for job in jobs:
        groups.setdefault(pair_key(job), []).append(job)

    # First-fit, in plan order: each group goes into the earliest session it
    # fits in. Closing a session as soon as the next group overflows it, which
    # is the obvious alternative, left three hours idle whenever a 2.65 h CHAIR
    # pair followed a nearly full session -- first-fit backfills those with
    # later groups that do fit, while early groups still take early sessions,
    # so priority survives.
    budget_s = budget_hours * 3600
    sessions: List[List[Job]] = []
    loads: List[float] = []
    for group in groups.values():
        cost = sum(j.est_seconds() for j in group)
        for i, load in enumerate(loads):
            if load + cost <= budget_s:
                sessions[i].extend(group)
                loads[i] = load + cost
                break
        else:
            # A single group over budget cannot be split without splitting a
            # comparison, so it gets a session of its own and the printed
            # estimate says so rather than the overrun being silent.
            sessions.append(list(group))
            loads.append(cost)
    return sessions


#: Provenance fields that must agree before two sets of records may share a
#: run file. Not the full :data:`PROVENANCE_FIELDS`: a session legitimately
#: runs at a newer commit, so ``commit_hash`` is allowed to differ. What may
#: not differ is the machine the numbers came off.
#:
#: Round 4 is why this exists. Two CHAIR jobs ran on a Kaggle notebook with no
#: accelerator attached and produced ~50 samples each on CPU before the wall.
#: Deleting those records from the live runs directory did not help, because
#: the session zips still held them: the next ingest merged them straight back
#: in beside the GPU records that replaced them, by sample_id union, and
#: produced two 500-record files that were 10% CPU. Greedy decoding is
#: deterministic on one device; it is NOT device-independent, since fp16
#: matmul on CPU and on CUDA accumulate differently. Those files were a
#: corrupted run wearing the shape of a finished one.
MERGE_COMPATIBLE_FIELDS = (
    "n_gpus", "gpu_name", "torch_version", "compute_capability",
    "transformers_version", "dtype", "decoding", "seed", "split",
    "prompt_template_id", "system_prompt_id", "wrapper_id",
    "mode", "logit_dtype", "softmax_dtype",
)


def method_from_filename(name: str) -> Optional[str]:
    """The method a run file's NAME claims, or None if it is not one of ours.

    ``m-<method>__b-<benchmark>__...``; see ``storage.RunKey.filename``.
    """
    if not name.startswith("m-"):
        return None
    head, sep, _ = name[2:].partition("__b-")
    return head if sep else None


def _mislabelled(src: Path, records) -> Optional[str]:
    """Why this file must not be ingested, or None if it may be.

    A run file's name encodes its method, and resume is keyed on the name.
    So a file whose records say a DIFFERENT method is not merely untidy: the
    next run of the method the name claims will find it, consider itself
    finished, and report that method's row carrying another method's numbers.

    This is not hypothetical. `vcd` meant the Fox-fusion hybrid in rounds 1-5
    and now means VCD; the archive was relabelled, but session zips taken
    before that still carry six files named `m-vcd__*` whose records say
    `vcd_fox_fusion`. Re-ingesting one put the hybrid back under VCD's name
    and silently cost three VCD jobs in round 6 -- they ran, found 3000
    records, and wrote nothing. Rejecting on arrival is the only place that
    catches it, because by the time anything else looks the file is
    indistinguishable from a finished run.
    """
    if not records:
        return "it has no records (a run that died before writing one)"
    claimed = method_from_filename(src.name)
    if claimed is None:
        return None
    recorded = {str(r.get("method")) for r in records if r.get("method")}
    if recorded and claimed not in recorded:
        return (f"its name says method={claimed!r} but its records say "
                f"{sorted(recorded)} -- resume is keyed on the name, so this "
                f"would make the next {claimed!r} run report another "
                f"method's numbers")
    return None


def _compatible_records(existing, incoming):
    """Split ``incoming`` into records that may join ``existing``, and those
    that may not.

    Returns ``(accepted, reasons)``. ``reasons`` lists the distinct FIELDS
    that disagreed, so the report can name what was wrong; the count of
    refused records is ``len(incoming) - len(accepted)``, which is not the
    same number and was reported as such once.
    """
    if not existing or not incoming:
        return incoming, []
    ref = existing[0]
    accepted, reasons = [], set()
    for rec in incoming:
        bad = [f for f in MERGE_COMPATIBLE_FIELDS
               if f in ref and f in rec and ref[f] != rec[f]]
        if bad:
            for f in bad:
                reasons.add(f"{f}: {ref.get(f)!r} vs {rec.get(f)!r}")
        else:
            accepted.append(rec)
    return accepted, sorted(reasons)


def ingest_runs(
    sources: Sequence[Path] = (), dest: Optional[Path] = None,
    dry_run: bool = False, inbox: Optional[Path] = None,
    skip: Sequence[str] = (),
) -> Dict[str, object]:
    """Merge run files produced by independent sessions into one directory.

    Each session writes to its own ``/kaggle/working``, so the files have to be
    collected before ``evaluate``/``report`` can see them all. Filenames encode
    the full configuration, so files from different sessions never collide by
    accident -- but a plan edit can move a job between sessions, and then two
    sessions may hold partial files for the SAME job. Those are merged by
    sample_id union rather than one overwriting the other, since both halves
    are real work.

    ``skip`` names files to leave alone entirely, by basename. Used by
    :func:`archive_runs` to keep a file too large for git out of the archive
    without pretending it does not exist.
    """
    from foxrepro.bench.generate import scan_run_file

    def _records(path: Path) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    # A trailing partial line from a hard kill; scan_run_file
                    # repairs those in place, so skipping here is safe.
                    continue
        return out

    dest = dest or paths().runs_root
    dest.mkdir(parents=True, exist_ok=True)

    # With no sources, read the inbox: the conventional place to drop the zips
    # downloaded from each Kaggle session, so collecting five sessions is one
    # command rather than five unzips.
    # A parameter, not a constant: otherwise every test of this function
    # depends on whatever happens to be sitting in the repo's inbox.
    inbox = inbox or (paths().repo_root / "runs_inbox")
    sources = [Path(x) for x in sources] or ([inbox] if inbox.is_dir() else [])
    if not sources:
        return {
            "dest": str(dest), "copied": 0, "merged": 0, "skipped": 0,
            "files": [],
            "note": f"nothing to ingest: pass directories or zips, or drop the "
                    f"session zips in {inbox}",
        }

    # Expand any .zip in place so the directory walk below sees plain files.
    # pack_runs.sh zips with -j (flat), so every member is at the archive root.
    staged: List[Path] = []
    tmpdirs: List[tempfile.TemporaryDirectory] = []
    for src in sources:
        if src.is_file() and src.suffix == ".zip":
            td = tempfile.TemporaryDirectory()
            tmpdirs.append(td)
            with zipfile.ZipFile(src) as z:
                for member in z.namelist():
                    if member.endswith(".jsonl") and "/" not in member.strip("/"):
                        z.extract(member, td.name)
            staged.append(Path(td.name))
        elif src.is_dir():
            # A folder of zips, a folder of jsonl, or both. rglob rather than
            # glob because /kaggle/input holds one SUBDIRECTORY per attached
            # dataset, and that is how previous sessions' results come back
            # into a fresh one.
            zips = sorted(src.rglob("*.zip"))
            for zp in zips:
                td = tempfile.TemporaryDirectory()
                tmpdirs.append(td)
                with zipfile.ZipFile(zp) as z:
                    for member in z.namelist():
                        if member.endswith(".jsonl"):
                            z.extract(member, td.name)
                staged.append(Path(td.name))
            if any(src.glob("*.jsonl")):
                staged.append(src)
        else:
            staged.append(src)
    sources = staged
    report: Dict[str, object] = {
        "dest": str(dest), "copied": 0, "merged": 0, "skipped": 0,
        "rejected": 0, "files": []
    }
    for src_dir in sources:
        # rglob: a zip may have nested members even though pack_runs.sh is flat.
        for src in sorted(Path(src_dir).rglob("*.jsonl")):
            if src.name in set(skip):
                report["skipped"] = int(report["skipped"]) + 1
                continue
            target = dest / src.name
            # Byte-identical to what is already here: nothing to merge, and
            # nothing to validate that the earlier ingest did not. Every
            # session zip carries the whole seeded archive (~620 files, ~2 GB
            # unpacked), so without this each ingest re-parsed every record of
            # every file and took 30-60 min to add a handful of lines.
            if target.exists() and filecmp.cmp(src, target, shallow=False):
                report["skipped"] = int(report["skipped"]) + 1  # type: ignore[arg-type]
                continue
            why = _mislabelled(src, _records(src))
            if why is not None:
                report["rejected"] = int(report.get("rejected", 0)) + 1
                report["files"].append(  # type: ignore[union-attr]
                    f"REFUSED {src.name}: {why}")
                continue
            if not target.exists():
                if not dry_run:
                    target.write_bytes(src.read_bytes())
                report["copied"] = int(report["copied"]) + 1  # type: ignore[arg-type]
                report["files"].append(f"copied {src.name}")  # type: ignore[union-attr]
                continue
            scan_run_file(target, repair=True)   # repair a partial tail first
            existing = _records(target)
            all_incoming = _records(src)
            have = {r.get("sample_id") for r in existing}
            incoming = [r for r in all_incoming
                        if r.get("sample_id") not in have]

            # The blind spot, closed. When every incoming id is already
            # present, `incoming` is empty and the per-record check below is
            # handed nothing to object to -- so two DIFFERENT runs at one
            # name silently resolve to whichever arrived first. That is how
            # the Fox-fusion hybrid displaced 1.8 GPU-hours of finished VCD
            # work: same name, same 3000 sample ids, different run.
            #
            # Deliberately narrow. A file that overlaps only in PART is the
            # round-4 case -- a job that ran half on CPU and half on GPU --
            # where refusing the incompatible records and keeping the rest
            # is right, and that path is untouched below.
            if all_incoming and not incoming:
                _, clash = _compatible_records(existing, all_incoming)
                # The variant too. Two records can agree on every provenance
                # field -- same host, same seed, same split -- and still be
                # different METHODS: the Fox-fusion hybrid and real VCD both
                # recorded method="vcd" when they ran, and only
                # method_extra.variant tells them apart. Without this the
                # hybrid displaced the real VCD a third time.
                va = {(r.get("method_extra") or {}).get("variant")
                      for r in existing}
                vb = {(r.get("method_extra") or {}).get("variant")
                      for r in all_incoming}
                if va != vb:
                    clash = list(clash) + [
                        f"method_extra.variant ({sorted(map(str, va))} vs "
                        f"{sorted(map(str, vb))})"]
                if clash:
                    report["rejected"] = int(report.get("rejected", 0)) + 1
                    report["files"].append(  # type: ignore[union-attr]
                        f"REFUSED {src.name}: it covers exactly the samples "
                        f"already here but disagrees on "
                        f"{', '.join(clash[:3])}. These are two different "
                        f"runs under one name; neither is merged, so nothing "
                        f"is lost -- compare them and keep the right one."
                    )
                    continue

            before = len(incoming)
            incoming, reasons = _compatible_records(existing, incoming)
            n_refused = before - len(incoming)
            if n_refused:
                report["rejected"] = int(report.get("rejected", 0)) + n_refused
                report["files"].append(  # type: ignore[union-attr]
                    f"REFUSED {n_refused} record(s) from {src.name}, "
                    f"incompatible with what is already there: "
                    + "; ".join(reasons[:3])
                )
            if not incoming:
                report["skipped"] = int(report["skipped"]) + 1  # type: ignore[arg-type]
                continue
            if not dry_run:
                # Append raw lines rather than going through JsonlWriter.
                # These records were validated when generate.py wrote them;
                # re-validating here would refuse files produced by a session
                # running an older schema, which is precisely the case this
                # function exists to handle.
                import os as _os

                with target.open("a") as fh:
                    for rec in incoming:
                        fh.write(json.dumps(rec, sort_keys=True) + "\n")
                    fh.flush()
                    _os.fsync(fh.fileno())
            report["merged"] = int(report["merged"]) + 1  # type: ignore[arg-type]
            report["files"].append(  # type: ignore[union-attr]
                f"merged {len(incoming)} records into {src.name}"
            )

    for td in tmpdirs:
        td.cleanup()

    if not (
        int(report["copied"]) + int(report["merged"])  # type: ignore[arg-type]
        + int(report["skipped"])  # type: ignore[arg-type]
    ):
        # "I ran ingest and nothing happened" is the obvious next question, so
        # answer it in the result rather than returning a silent row of zeros.
        report["note"] = (
            f"no run files found. Looked in: "
            f"{', '.join(str(x) for x in sources) or '(nothing)'}. "
            f"Drop the session zips in {inbox} and re-run, or pass paths "
            f"explicitly."
        )
    return report


def measured_cost(runs_root: Optional[Path] = None) -> Dict[str, float]:
    """Re-derive seconds-per-sample from the run files that exist.

    The constants in :data:`COST_S` are scaled from one measurement and will
    drift. This reports what the completed runs actually cost, per
    (benchmark, branches), so the estimates can be corrected.
    """
    runs_root = runs_root or paths().runs_root
    buckets: Dict[Tuple[str, str], List[float]] = {}
    if not runs_root.is_dir():
        return {}
    # Per-file (sum, count) per bucket, cached on (size, mtime). Averaging a
    # whole archive line by line on every `plan list` was six seconds at 415
    # files and grows with the archive; the aggregates combine exactly.
    cache_path, cache_all = _progress_cache(runs_root)
    cost_cache = cache_all["cost"]
    totals: Dict[str, List[float]] = {}
    dirty = False
    for f in sorted(runs_root.glob("*.jsonl")):
        st = f.stat()
        stamp = [st.st_size, st.st_mtime_ns]
        hit = cost_cache.get(f.name)
        if hit is not None and hit[:2] == stamp:
            for k, (sm, n) in hit[2].items():
                t = totals.setdefault(k, [0.0, 0])
                t[0] += sm
                t[1] += n
            continue
        agg: Dict[str, List[float]] = {}
        with f.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                lat = rec.get("latency_ms")
                if not isinstance(lat, (int, float)):
                    continue
                bench = rec.get("benchmark", "?")
                m = rec.get("method")
                branches = (
                    "beam" if m in BEAM_SEARCH
                    else "split" if m in SPLIT_BRANCH
                    else "dual" if m in DUAL_BRANCH
                    else "single"
                )
                if m in INSTRUCTBLIP_METHODS:
                    # Its own bucket: pooling it with LLaVA's would corrupt
                    # the calibration of both.
                    branches += "-instructblip"
                elif m in RECENT_BACKBONE_METHODS:
                    branches += "-recent"
                elif m in SHIKRA_METHODS:
                    branches += "-shikra"
                a = agg.setdefault(f"{bench}/{branches}", [0.0, 0])
                a[0] += lat / 1000.0
                a[1] += 1
        cost_cache[f.name] = [st.st_size, st.st_mtime_ns, agg]
        dirty = True
        for k, (sm, n) in agg.items():
            t = totals.setdefault(k, [0.0, 0])
            t[0] += sm
            t[1] += n
    if dirty:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache_all, sort_keys=True))
        except OSError:
            pass
    return {k: round(sm / n, 3) for k, (sm, n) in sorted(totals.items()) if n}


#: Record counts cached by ``(size, mtime_ns)``, so a run file is parsed once
#: and not on every ``plan list``, ``plan plan`` and ``plan run``.
#:
#: Counting meant reparsing every record of every run file on every call --
#: about 0.17 s per job, which at 415 jobs put a ten-minute floor under every
#: planning command and was the bottleneck the whole workflow hit after r18.
#: Keyed on size AND mtime, so an appended-to file misses and is rescanned;
#: a corrupt cache is discarded rather than trusted.
PROGRESS_CACHE_NAME = "scan_counts.json"


def _progress_cache(runs_root: Path) -> Tuple[Path, Dict[str, dict]]:
    """``{"counts": {file: [size, mtime, n]}, "cost": {file: [size, mtime, agg]}}``."""
    path = runs_root.parent / PROGRESS_CACHE_NAME
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError
    except (OSError, ValueError):
        data = {}
    data.setdefault("counts", {})
    data.setdefault("cost", {})
    return path, data


def scan_progress(
    jobs: Iterable[Job] = (), runs_root: Optional[Path] = None,
    use_cache: bool = True,
) -> Dict[str, object]:
    """How far each job got, by counting records in its own run file.

    A job is complete when its file holds as many records as the benchmark has
    samples. Partial files are reported with their remaining count, since
    re-running the identical command resumes rather than restarting.

    ``use_cache=False`` forces a reparse of every file, which is what a
    changed PARSER needs -- the cache keys on the file, not on the code that
    reads it.
    """
    from foxrepro.bench.generate import scan_run_file

    runs_root = runs_root or paths().runs_root
    jobs = list(jobs) or PLAN
    cache_path, cache_all = (_progress_cache(runs_root) if use_cache
                             else (None, {"counts": {}, "cost": {}}))
    cache = cache_all["counts"]
    dirty = False
    rows: List[Dict[str, object]] = []
    for job in jobs:
        key = job.run_key()
        path = runs_root / key.filename()
        done = 0
        if path.is_file():
            try:
                st = path.stat()
                stamp = [st.st_size, st.st_mtime_ns]
                hit = cache.get(key.filename())
                if use_cache and hit is not None and hit[:2] == stamp:
                    done = int(hit[2])
                else:
                    scan = scan_run_file(path, key=key)
                    done = len(scan.done_ids)
                    if use_cache and not scan.truncated_bytes:
                        # Re-stat: the scan repairs in place, so the stamp
                        # taken before it can already be stale.
                        st = path.stat()
                        cache[key.filename()] = [st.st_size,
                                                 st.st_mtime_ns, done]
                        dirty = True
            except (OSError, ValueError, json.JSONDecodeError):
                # A corrupt or mismatched file counts as no progress. Caught
                # narrowly on purpose: a broad `except Exception` here once hid
                # an AttributeError and made every job report 0 done, which is
                # the exact "plan loses track of itself" failure this module
                # is supposed to prevent.
                done = 0
        total = job.n_samples
        rows.append({
            "target": job.target, "method": job.method,
            "benchmark": job.benchmark, "split": job.split,
            "note": job.note, "done": done, "total": total,
            "complete": total > 0 and done >= total,
            "resume_from": job.resume_from,
            # Per-sample cost, not est / total: a chunk's estimate covers
            # only ``chunk_samples`` of its ``total``.
            "remaining_s": max(total - done, 0) * (
                job.est_seconds() / job.chunk_samples if total else 0
            ),
            "file": key.filename(),
        })
    if dirty and cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache_all, sort_keys=True))
        except OSError:
            pass          # a cache that cannot be written is not an error
    return {
        "rows": rows,
        "n_jobs": len(rows),
        "n_complete": sum(1 for r in rows if r["complete"]),
        "remaining_hours": round(
            sum(float(r["remaining_s"]) for r in rows) / 3600, 1
        ),
        "measured_cost_s_per_sample": measured_cost(runs_root),
    }


def next_jobs(
    budget_hours: float, jobs: Iterable[Job] = (),
    runs_root: Optional[Path] = None,
) -> List[Dict[str, object]]:
    """The next incomplete jobs that fit ``budget_hours``, in plan order.

    Plan order is priority order, so this fills a session from the top. A job
    larger than the whole budget is still emitted alone with a warning: it
    resumes, so a partial session is progress rather than waste.
    """
    prog = scan_progress(jobs, runs_root)
    chosen: List[Dict[str, object]] = []
    spent = 0.0
    all_jobs = list(jobs) or PLAN
    for row, job in zip(prog["rows"], all_jobs):  # type: ignore[arg-type]
        if row["complete"]:
            continue
        if int(row["done"]) < job.resume_from:
            continue          # a chunk whose predecessors have not landed
        hours = float(row["remaining_s"]) / 3600
        if chosen and spent + hours > budget_hours:
            continue
        chosen.append({
            "command": job.command(), "target": job.target,
            "note": job.note, "est_hours": round(hours, 2),
            "resumes_from": row["done"],
            "exceeds_budget": hours > budget_hours,
        })
        spent += hours
    return chosen


def render_plan(budget_hours: float = 9.0, runs_root: Optional[Path] = None) -> str:
    """A session brief: progress, measured cost, and the commands to paste."""
    prog = scan_progress(runs_root=runs_root)
    lines: List[str] = []
    lines.append("# Fox reproduction -- session plan\n")
    lines.append(
        f"{prog['n_complete']}/{prog['n_jobs']} jobs complete, "
        f"~{prog['remaining_hours']} GPU-hours remaining "
        f"(Kaggle quota is 30/week).\n"
    )

    measured = prog["measured_cost_s_per_sample"]
    if measured:
        lines.append("## Measured cost, seconds per sample\n")
        for k, v in measured.items():  # type: ignore[union-attr]
            est = COST_S.get(tuple(k.split("/")), None)  # type: ignore[arg-type]
            drift = f" (estimate {est})" if est else ""
            lines.append(f"- `{k}`: {v}{drift}")
        lines.append("")

    lines.append("## By target\n")
    lines.append("| target | done | total | remaining h |")
    lines.append("|---|---|---|---|")
    agg: Dict[str, List[float]] = {}
    for r in prog["rows"]:  # type: ignore[union-attr]
        a = agg.setdefault(str(r["target"]), [0, 0, 0.0])
        a[0] += 1 if r["complete"] else 0
        a[1] += 1
        a[2] += float(r["remaining_s"]) / 3600
    for target, (done, total, hours) in agg.items():
        lines.append(f"| {target} | {int(done)} | {int(total)} | {hours:.1f} |")

    lines.append(f"\n## Next, within {budget_hours} GPU-hours\n")
    nxt = next_jobs(budget_hours, runs_root=runs_root)
    if not nxt:
        lines.append("Nothing left in the plan. ")
        lines.append("Run `fox-report` and read the confidence intervals.")
    for i, j in enumerate(nxt, 1):
        warn = "  **exceeds the whole budget; it resumes, so run it anyway**" if j["exceeds_budget"] else ""
        resume = f", resuming from {j['resumes_from']}" if j["resumes_from"] else ""
        lines.append(
            f"{i}. `{j['target']}` -- {j['note']} "
            f"(~{j['est_hours']}h{resume}){warn}\n"
            f"   ```bash\n   !{j['command']}\n   ```"
        )
    return "\n".join(lines)


#: GitHub's hard per-file ceiling on a push. Not a warning threshold -- the
#: push is rejected, so a file over this cannot live in the archive at all.
GITHUB_FILE_LIMIT_BYTES = 100_000_000


def archive_runs(
    runs_root: Optional[Path] = None, dest: Optional[Path] = None,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Copy the live run files into the committed archive.

    The inverse of the ingest the bootstrap does. Merging is by ``sample_id``
    union, so archiving a job that was half done in one session and finished
    in the next adds the new records rather than replacing the file -- both
    halves are real GPU time.
    """
    runs_root = runs_root or paths().runs_root
    dest = dest or (paths().repo_root / "results" / "runs")
    if not runs_root.is_dir():
        return {"dest": str(dest), "copied": 0, "merged": 0, "skipped": 0,
                "files": [], "note": f"no live run directory at {runs_root}"}

    # GitHub rejects any single file over 100 MB outright, so archiving one
    # would stage a commit that cannot be pushed -- and the failure surfaces at
    # `git push`, long after `archive` reported success. The archive's whole
    # argument for living in git (results/runs/README.md) is that these files
    # compress ~23x because most of each record is repeated provenance; a
    # diagnostic run breaks that, because its payload is 1024 distinct floats
    # per sample per statistic. r13's is 234 MB against a 4.8 MB largest
    # generation run. Such a file is named here and left to a deliberate
    # decision rather than copied.
    oversize = sorted(
        (f.name, f.stat().st_size) for f in runs_root.glob("*.jsonl")
        if f.stat().st_size > GITHUB_FILE_LIMIT_BYTES
    )
    out = ingest_runs([runs_root], dest, dry_run=dry_run, inbox=dest,
                      skip=[n for n, _ in oversize])
    if oversize:
        out["refused_oversize"] = [
            f"{n} ({sz / 1e6:.0f} MB, over the {GITHUB_FILE_LIMIT_BYTES / 1e6:.0f} "
            f"MB GitHub limit; back it up outside the repo)"
            for n, sz in oversize
        ]
    return out


def freeze_plan(
    n_sessions: Optional[int], budget_hours: float, plan_path: Path,
    calibrate: Optional[Path] = None, round_tag: str = "r1",
    pilot: bool = False, order: str = "priority",
    runs_root: Optional[Path] = None, skip_done: bool = True,
    in_flight: Sequence[str] = (),
) -> Dict[str, object]:
    """Partition the plan and write it to disk.

    The partition is **frozen to a file** rather than recomputed per session.
    That is the difference between sessions that agree on who does what and
    sessions that silently overlap or skip work after the plan source is
    edited. Run this once, locally, commit the file, and every session reads
    the same assignment.

    ``calibrate`` is a TSV of ``job_id<TAB>minutes<TAB>returncode`` appended by
    :func:`run_session`. Feeding it back replaces the estimates, which are
    scaled from a single measurement and will drift.

    Rows with a non-zero return code are discarded: a job that died in 6
    seconds on a missing file measures the failure, not the work. Rows for the
    same job are **summed**, because a job cut by the session wall and resumed
    appears once per invocation and the cost of running it from scratch is the
    total. Taking the last row instead -- which is what a plain dict
    assignment does -- would let one failed retry after a good run convince
    the planner that a 93-minute job takes 6 seconds, and the session that
    believed it would overcommit by hours.
    """
    measured: Dict[str, float] = {}
    if calibrate and Path(calibrate).is_file():
        for line in Path(calibrate).read_text().splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            try:
                minutes = float(parts[1])
            except ValueError:
                continue
            if len(parts) >= 3:
                try:
                    if int(parts[2]) != 0:
                        continue
                except ValueError:
                    continue
            measured[parts[0]] = measured.get(parts[0], 0.0) + minutes * 60.0

    jobs = PLAN
    if in_flight:
        # Jobs running RIGHT NOW in another session. The planner reads the
        # disk, and a job in flight on Kaggle is still zero records locally,
        # so without this it is scheduled again -- which has now happened
        # twice and is worth 8.5 GPU-h each time. They are excluded rather
        # than marked done: if that session dies, the next freeze picks them
        # straight back up, because nothing about the archive changed.
        known = {j.job_id() for j in PLAN}
        unknown = sorted(set(in_flight) - known)
        if unknown:
            raise ValueError(
                f"not job ids in this plan: {unknown}. Check them against "
                f"`plan list` -- a typo here silently schedules the work twice."
            )
        jobs = [j for j in jobs if j.job_id() not in set(in_flight)]
    if order == "priority":
        groups = partition_by_priority(
            budget_hours, jobs, runs_root=runs_root, skip_done=skip_done)
    elif order == "balanced":
        if n_sessions is None:
            raise ValueError("--sessions is required with --order balanced")
        groups = partition_jobs(n_sessions, jobs, pilot=pilot,
                                runs_root=runs_root, skip_done=skip_done)
    else:
        raise ValueError("order must be 'priority' or 'balanced'")
    payload: Dict[str, object] = {
        "round": round_tag,
        "order": order,
        "n_sessions": len(groups),
        "budget_hours": budget_hours,
        "n_calibrated": len(measured),
        # Recorded so a later reader can tell "not scheduled" from "done".
        "in_flight_excluded": sorted(in_flight),
        # Chunks of a job too long for one session whose predecessors have
        # not landed in the archive yet: NOT scheduled this round, and
        # listed so their absence is a recorded decision rather than a gap.
        "chunks_waiting": (
            sorted(j.job_id() for j in pending_jobs(jobs, runs_root)[1])
            if skip_done else []),
        "jobs": {},
        "sessions": [],
    }
    for gi, group in enumerate(groups, 1):
        ids = []
        for job in group:
            jid = job.job_id()
            est = measured.get(jid, job.est_seconds())
            payload["jobs"][jid] = {  # type: ignore[index]
                "id": jid, "target": job.target, "note": job.note,
                "command": job.command(), "est_s": round(est, 1),
                "run_file": job.run_key().filename(),
                "n_samples": job.n_samples,
                "resume_from": job.resume_from,
                "measured": jid in measured,
            }
            ids.append(jid)
        payload["sessions"].append({  # type: ignore[union-attr]
            "session": gi, "jobs": ids,
            "est_hours": round(
                sum(float(payload["jobs"][i]["est_s"]) for i in ids) / 3600, 2  # type: ignore[index]
            ),
        })
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(payload, indent=2))
    return payload


def run_session(
    session: int, plan_path: Path, *, budget_hours: Optional[float] = None,
    dry_run: bool = False, runs_root: Optional[Path] = None,
    pack: bool = True, hard_deadline_hours: Optional[float] = None,
) -> int:
    """Execute one session's jobs, in budget, resumably.

    Four behaviours borrowed from the ACSA queue, each earned the hard way:

    * **A job whose estimate no longer fits the remaining budget is skipped,
      not started.** Beginning a 2.3 h job with 40 minutes left burns the GPU
      for nothing, because the next session resumes it from the same place
      either way.
    * **Results are packed after every finished job**, so a cut session loses
      at most the job in flight.
    * **Per-job logs** go to a logs directory; the console keeps only the
      timeline.
    * **A watchdog stops cleanly before the session wall.** A notebook killed
      by the platform may lose its output entirely, throwing away every
      completed job. It defaults to 15 minutes inside ``budget_hours``,
      which is enough to finish the last pack and exit -- a fixed deadline
      would either overshoot a short session or waste a long one.
    """
    import subprocess
    import threading

    p = paths()
    plan = json.loads(Path(plan_path).read_text())
    try:
        ids = plan["sessions"][session - 1]["jobs"]
    except (IndexError, KeyError):
        print(f"[plan] session {session} is not in {plan_path}", file=sys.stderr)
        return 2

    tag = f"fox_{plan.get('round', 'r1')}_s{session}"
    if dry_run:
        for jid in ids:
            j = plan["jobs"][jid]
            print(f"# {jid}  est {j['est_s'] / 60:.0f} min"
                  f"{'  (measured)' if j.get('measured') else ''}")
            print(j["command"])
        return 0

    runs_root = runs_root or p.runs_root
    logs = p.logs_dir
    logs.mkdir(parents=True, exist_ok=True)
    times = p.logs_dir / "_job_times.tsv"
    budget_h = budget_hours or plan.get("budget_hours", 10.0)
    budget = budget_h * 3600
    if hard_deadline_hours is None:
        # Leave room for the final pack; never less than half the budget.
        hard_deadline_hours = max(budget_h - 0.25, budget_h * 0.5)
    t0 = time.time()
    stop = threading.Event()
    procs: set = set()

    def watchdog() -> None:
        hard = hard_deadline_hours * 3600
        while not stop.wait(10):
            if time.time() - t0 > hard:
                print(f"[{time.strftime('%H:%M:%S')}] HARD DEADLINE "
                      f"({hard_deadline_hours:.1f} h): stopping so the notebook "
                      f"can finish and keep its output", flush=True)
                stop.set()
                for pr in list(procs):
                    try:
                        pr.terminate()
                    except Exception:  # noqa: BLE001
                        pass
                return

    threading.Thread(target=watchdog, daemon=True).start()
    ran = skipped = failed = 0
    try:
        for jid in ids:
            if stop.is_set():
                print("[plan] deadline reached; remaining jobs left for the "
                      "next session")
                break
            job = plan["jobs"][jid]
            run_file = runs_root / job["run_file"]
            done = 0
            if run_file.is_file():
                from foxrepro.bench.generate import scan_run_file
                try:
                    done = len(scan_run_file(run_file).done_ids)
                except Exception:  # noqa: BLE001
                    done = 0
                if done >= job["n_samples"] > 0:
                    print(f"[{time.strftime('%H:%M:%S')}] SKIP {jid} (complete)")
                    skipped += 1
                    continue
            need = int(job.get("resume_from", 0))
            if done < need:
                # `--limit` is cumulative: starting this chunk now would redo
                # the first `need` samples and run past its own estimate.
                # Almost always a session that skipped `plan ingest
                # results/runs`, so say so rather than burn the quota.
                print(f"[{time.strftime('%H:%M:%S')}] SKIP {jid} (chunk not "
                      f"ready: run file holds {done} of the {need} records "
                      f"earlier chunks should have written -- was "
                      f"`plan ingest results/runs` run?)", flush=True)
                skipped += 1
                continue

            left = budget - (time.time() - t0)
            if job["est_s"] > left:
                print(f"[{time.strftime('%H:%M:%S')}] DEFER {jid} "
                      f"(needs {job['est_s'] / 60:.0f} min, "
                      f"{left / 60:.0f} min left in budget)")
                skipped += 1
                continue

            print(f"[{time.strftime('%H:%M:%S')}] START {jid} "
                  f"(~{job['est_s'] / 60:.0f} min)", flush=True)
            start = time.time()
            log_path = logs / (jid.replace("/", "_").replace(":", "_") + ".log")
            with log_path.open("w") as log:
                pr = subprocess.Popen(
                    job["command"], shell=True, cwd=str(p.repo_root),
                    stdout=log, stderr=subprocess.STDOUT,
                )
                procs.add(pr)
                rc = pr.wait()
                procs.discard(pr)
            minutes = (time.time() - start) / 60
            with times.open("a") as fh:
                fh.write(f"{jid}\t{minutes:.1f}\t{rc}\n")
            if rc == 0:
                print(f"[{time.strftime('%H:%M:%S')}] DONE  {jid} "
                      f"({minutes:.1f} min)", flush=True)
                ran += 1
            else:
                # Exit code 7 is generate.py's "stopped early, resume me".
                kind = "STOPPED" if rc == 7 else "FAIL"
                print(f"[{time.strftime('%H:%M:%S')}] {kind} {jid} "
                      f"(rc={rc}, {minutes:.1f} min) -- tail of {log_path}:",
                      flush=True)
                tail = log_path.read_text().splitlines()[-8:]
                print("\n".join("    " + x for x in tail), flush=True)
                failed += 0 if rc == 7 else 1
            if pack:
                subprocess.run(["bash", "scripts/pack_runs.sh", tag],
                               cwd=str(p.repo_root),
                               stdout=subprocess.DEVNULL)
    finally:
        stop.set()

    print(f"\n[plan] session {session}: {ran} ran, {skipped} skipped/deferred, "
          f"{failed} failed, {(time.time() - t0) / 3600:.2f} h elapsed")
    print(f"[plan] pack tag: {tag}")
    return 1 if failed else 0


def _main(argv: Optional[Sequence[str]] = None) -> int:
    p = paths()
    default_plan = p.repo_root / "scripts" / "run_plan.json"
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd")

    a = sub.add_parser("list", help="inventory: done / remaining per target")
    a.add_argument("--runs-dir", type=Path, default=None)
    a.add_argument("--budget-hours", type=float, default=9.0)
    a.add_argument("--json", action="store_true")

    a = sub.add_parser("plan", help="freeze the session split to a JSON file")
    a.add_argument(
        "--order", choices=("priority", "balanced"), default="priority",
        help="priority (default): fill sessions in plan order until each "
             "reaches --budget-hours, so session 1 is the decisive work and "
             "stopping after any session still leaves a coherent result. "
             "balanced: minimise makespan over --sessions, which is the right "
             "choice only when every job will be run.")
    a.add_argument("--sessions", type=int, default=None,
                   help="required with --order balanced; ignored otherwise")
    a.add_argument(
        "--in-flight", action="append", default=None, metavar="IDS|FILE",
        help="job ids already running in ANOTHER session, comma-separated or "
             "a file with one per line. They are left out of this freeze. "
             "The planner reads the disk, and a job in flight elsewhere is "
             "still zero records here, so without this it gets scheduled "
             "twice. Excluded, not marked done: if that session dies the "
             "next freeze picks them back up.",
    )
    a.add_argument("--include-done", action="store_true",
                   help="keep finished jobs in the session list")
    a.add_argument("--budget-hours", type=float, default=10.0,
                   help="per session; Kaggle caps a session at 12 h")
    a.add_argument("--calibrate", type=Path, default=None,
                   help="ONE round's _job_times.tsv, written by `run`, to "
                        "replace the estimates. Rows for the same job are "
                        "summed (a job cut by the wall and resumed appears "
                        "once per invocation), so do not concatenate rounds: "
                        "keep logs/_job_times_r1.tsv, _r2.tsv and pass the "
                        "latest one.")
    a.add_argument("--round", default="r1", help="tag for the pack filenames")
    a.add_argument("--pilot", action="store_true",
                   help="pin session 1 to the jobs that make it conclusive "
                        "on its own: baseline and fox on POPE-adversarial, "
                        "and on CHAIR under both sampling and greedy. "
                        "Cost-balancing alone would spread those across "
                        "sessions -- a baseline in one and the method in "
                        "another -- leaving nothing comparable after ten "
                        "GPU hours.")
    a.add_argument("--out", type=Path, default=default_plan)

    a = sub.add_parser("run", help="execute one session (on Kaggle)")
    a.add_argument("--session", type=int, required=True)
    a.add_argument("--plan", type=Path, default=default_plan)
    a.add_argument("--budget-hours", type=float, default=None)
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--no-pack", action="store_true")
    a.add_argument("--runs-dir", type=Path, default=None)
    a.add_argument("--tag", action="store_true",
                   help="print the pack tag for this session and exit")

    a = sub.add_parser("ingest", help="merge run files from several sessions")
    a.add_argument("dirs", type=Path, nargs="*",
               help="directories or .zip files; with none, reads "
                    "./runs_inbox (where the downloaded session "
                    "zips belong)")
    a.add_argument("--runs-dir", type=Path, default=None)
    a.add_argument("--dry-run", action="store_true")

    a = sub.add_parser(
        "archive", help="copy the live runs into results/runs for committing")
    a.add_argument("--runs-dir", type=Path, default=None)
    a.add_argument("--dest", type=Path, default=None)
    a.add_argument("--dry-run", action="store_true")

    a = sub.add_parser("calibrate", help="measured seconds per sample")
    a.add_argument("--runs-dir", type=Path, default=None)

    args = ap.parse_args(argv)
    cmd = args.cmd or "list"

    if cmd == "archive":
        print(json.dumps(
            archive_runs(args.runs_dir, args.dest, args.dry_run), indent=2))
        return 0
    if cmd == "calibrate":
        print(json.dumps(measured_cost(args.runs_dir), indent=2))
        return 0
    if cmd == "ingest":
        print(json.dumps(ingest_runs(args.dirs, args.runs_dir, args.dry_run),
                         indent=2))
        return 0
    if cmd == "plan":
        in_flight: List[str] = []
        for spec in (args.in_flight or []):
            pth = Path(spec)
            if pth.is_file():
                in_flight += [ln.strip() for ln in pth.read_text().splitlines()
                              if ln.strip() and not ln.startswith("#")]
            else:
                in_flight += [x for x in spec.split(",") if x]
        payload = freeze_plan(args.sessions, args.budget_hours, args.out,
                              args.calibrate, args.round, pilot=args.pilot,
                              order=args.order,
                              skip_done=not args.include_done,
                              in_flight=in_flight)
        print(f"# Wrote {args.out}  (round {payload['round']}, "
              f"{payload['n_calibrated']} calibrated estimates)")
        if in_flight:
            print(f"# {len(in_flight)} job(s) left out as in flight elsewhere; "
                  f"they return on the next freeze if that session dies.")
        print()
        print("| session | jobs | est GPU-h |")
        print("|---|---|---|")
        over = []
        for sess in payload["sessions"]:  # type: ignore[union-attr]
            flag = ""
            if float(sess["est_hours"]) > args.budget_hours:
                flag = " **over budget**"
                over.append(int(sess["session"]))
            print(f"| {sess['session']} | {len(sess['jobs'])} | "
                  f"{sess['est_hours']}{flag} |")
        total = sum(float(x["est_hours"]) for x in payload["sessions"])  # type: ignore[union-attr]
        n = payload["n_sessions"]
        print(f"\nTotal ~{total:.0f} GPU-h over {n} sessions "
              f"at {args.budget_hours} h each.")
        if over:
            need = -(-int(total) // int(args.budget_hours)) + 1
            print(
                f"\n[warn] session(s) {over} exceed the {args.budget_hours} h "
                f"budget. Their last job will be DEFERRED rather than started, "
                f"which is safe but leaves work over. Use --sessions {need} to "
                f"fit, or run the leftovers as an extra pass: a second "
                f"`bash run_kaggle_fox.sh <N>` on the same session picks up "
                f"exactly what was deferred."
            )
        print(f"\nOn Kaggle:  bash run_kaggle_fox.sh <N>   "
              f"(N = 1..{payload['n_sessions']})")
        return 0
    if cmd == "run":
        if args.tag:
            plan = json.loads(Path(args.plan).read_text())
            print(f"fox_{plan.get('round', 'r1')}_s{args.session}")
            return 0
        return run_session(
            args.session, args.plan, budget_hours=args.budget_hours,
            dry_run=args.dry_run, runs_root=args.runs_dir,
            pack=not args.no_pack,
        )
    if getattr(args, "json", False):
        print(json.dumps(scan_progress(runs_root=args.runs_dir), indent=2,
                         default=str))
        return 0
    print(render_plan(args.budget_hours, args.runs_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
