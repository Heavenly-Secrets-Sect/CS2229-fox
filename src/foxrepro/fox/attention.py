"""Wire the Fox kernel into a live LLaVA-1.5, and drive both branches at once.

This is the only file that touches transformers. Everything numerically
load-bearing lives in :mod:`foxrepro.fox.kernel`, which is asserted
bit-identical to the released code by ``tests/test_kernel_equivalence.py``
without needing a GPU. So a bug here is a *plumbing* bug -- it cannot silently
change the mechanism, only fail to deliver it.

How the intervention reaches the pre-softmax logits
---------------------------------------------------
A forward hook cannot do it: ``LlamaAttention.forward`` returns
``(attn_output, attn_weights)`` where the weights are already post-softmax, and
the pre-softmax tensor is a local inside the attention function, never a module
boundary. Monkeypatching ``forward`` would work but means re-owning RoPE, the
KV-cache update and mask handling on every transformers bump.

The supported route is transformers' pluggable attention interface. We register
one function and select it with ``attn_implementation="fox"``. That function
receives ``(module, query, key, value, attention_mask, ...)`` *after* RoPE and
*after* the cache update, and owns everything from ``Q @ K.T`` onward -- so the
pre-softmax logit tensor is an ordinary local variable we can index and write
to at any ``(batch, head, query, key)`` slice.

``attn_implementation`` is per-sub-config, not per-layer, and all 32 attention
modules share one config object. So per-layer behaviour comes from the function
itself: it dispatches on ``module.layer_idx`` and hands every untouched layer
straight to ``sdpa_attention_forward``. Eager is confined to the intervention
window, which halves the peak attention transient and costs nothing in speed
(attention is ~2.4% of prefill FLOPs).

Three traps this file is built around
-------------------------------------
1. **Never use ``output_attentions=True``.** From transformers ~4.52 onward
   there is no eager fallback: ``sdpa_attention_forward`` returns
   ``(output, None)``, the recorder appends only non-None entries, and you get
   ``outputs.attentions == ()`` -- an empty tuple, with a single
   ``warning_once``. Code that indexes it raises far from the cause; code that
   iterates it computes statistics over nothing. We compute the per-head
   statistics inside the attention function and return ``None`` for the
   weights, which also avoids retaining 32 x 22 MiB per branch.
2. **Registering the mask function is not optional.** If the name is absent
   from ``AttentionMaskInterface``, transformers skips mask creation and passes
   ``attention_mask=None``. Causality is then silently dropped: the model
   attends to the future and still produces fluent text, while POPE accuracy
   looks suspiciously good.
3. **Pin the reduced-precision flags before loading.** On the T4 the TF32 flags
   are inert (TF32 is Ampere+), but
   ``allow_fp16_reduced_precision_reduction`` defaults to True and governs
   accumulation *inside* the fp16 ``Q @ K.T`` matmul -- the exact tensor under
   study. See ``bench.generate.pin_precision_flags``.

Both branches in one forward pass
---------------------------------
The released code runs the observational and interventional passes
sequentially, reading all 13.16 GiB of weights twice per token. Decode is
weight-bandwidth bound, so running them as batch rows 0 and 1 of a single pass
roughly halves wall-clock for the cost of one extra KV cache (~0.54 GiB).
``FoxState.branch_rows`` restricts the write to row 1, and the fusion in
``kernel.fuse`` is per-row, unlike the released version which computes the JSD
from row 0 and applies that scalar everywhere.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

from foxrepro.fox.kernel import (
    AnchorState as _AnchorState,
    diagnostic_stats, intervene, resolve_logit_dtype,
)

__all__ = [
    "FoxState",
    "FOX",
    "register",
    "describe_environment",
    "load_llava",
    "load_backbone",
    "expected_span_width",
    "resolve_image_token_id",
    "locate_image_span",
    "fox_generate",
    "fox_diagnose",
    "fox_diagnose_paired",
    "causalmm_vision",
    "ATTN_NAME",
]

#: The name we register under and pass as ``attn_implementation``.
ATTN_NAME = "fox"

#: Released intervention window for LLaVA-1.5, inclusive. The paper says 2-13;
#: the code says 2-15 and so does a leftover author log path. See
#: ``foxrepro.fox.reference`` for the full disagreement table.
RELEASED_LAYERS = tuple(range(2, 16))


# --------------------------------------------------------------------------- #
# shared control block
# --------------------------------------------------------------------------- #
@dataclass
class FoxState:
    """One module-level instance, read by all 32 attention modules.

    State goes here rather than through ``forward`` kwargs on purpose: extra
    kwargs do reach the attention function, but ``generate()``'s
    ``_validate_model_kwargs`` is a moving target across transformers versions,
    and this project spans 4.57.x through 5.x.
    """

    # ---- what is active ----
    enabled: bool = False
    eager_layers: frozenset = field(default_factory=lambda: frozenset(RELEASED_LAYERS))
    mode: str = "as_implemented"

    # ---- intervention parameters (forwarded to kernel.intervene) ----
    gamma: float = 10000.0
    ratio: float = 0.35
    logit_dtype: str = "native"
    softmax_dtype: str = "fp32"
    use_m_sys: bool = True
    grid_step: Optional[float] = None
    noise_halfwidth: Optional[float] = None
    generator: Optional[torch.Generator] = None

    # ---- Tables 4 and 12: which query position scores the heads ----
    #: ``"y_prev"`` is the released behaviour and the default. The state
    #: object is created per generation by ``fox_generate``; leaving it None
    #: forces the released path, which is what every non-Fox arm wants.
    anchor: str = "y_prev"
    anchor_state: Optional[Any] = None

    # ---- where the image tokens are (absolute key positions) ----
    img_start: int = -1
    img_end: int = -1

    # ---- which batch rows get the intervention ----
    #: Plain ints, for the same sharding reason as ``sid_rows``. Fox's
    #: window happens to sit entirely on the first shard today, so a device
    #: tensor has never failed here -- which is exactly why it should not be
    #: one.
    branch_rows: Optional[Tuple[int, ...]] = None

    # ---- SID / CT2S: vision-key masking on the negative branch ----
    # A different intervention on a different tensor: Fox edits pre-softmax
    # logits per head, CT2S makes whole vision keys unattendable for every
    # head. They are never on together -- SID is a compared baseline, and it
    # runs with Fox's mode="off".
    sid_enabled: bool = False
    sid_agg_layer: int = 2
    sid_rank: int = 100
    #: Rows the mask applies to, as plain ints. None would mean "all rows",
    #: which for the batched dual pass would prune the clean branch too.
    #:
    #: NOT a tensor, and that is the point. With device_map="auto" the model
    #: is sharded, so layer 2's mask is on cuda:0 and layer 16's on cuda:1,
    #: while an index tensor can only live on one of them -- "indices should
    #: be either on cpu or on the same device as the indexed tensor". A tuple
    #: of ints indexes correctly on every shard. Fox never hit this because
    #: its window is layers 2-15, which all land on the first shard; SID
    #: masks from layer 2 to the last and hits it on the first forward.
    sid_rows: Optional[Tuple[int, ...]] = None
    #: Which vision tokens CT2S keeps. ``"lowest"`` is SID; the others are
    #: validation arms. ``"highest"`` is the line commented out one above it
    #: in the released source -- that is FastV, and it is the alternative the
    #: author abandoned. ``"random"`` asks whether the selection does any
    #: work at all, the way Figure 8's random-head control does for Fox.
    sid_select: str = "lowest"
    #: Seeded, for ``sid_select="random"``. Without it the one component
    #: whose purpose is randomness would be the part of a seeded run that
    #: does not repeat.
    sid_generator: Optional[torch.Generator] = None
    #: Refilled at layer ``sid_agg_layer - 1`` of every forward, and cleared
    #: by the decode loop before each one. ``None`` at a layer that needs it
    #: is an error, not a reason to skip the mask -- see _sid_dropped.
    sid_keep: Optional[torch.Tensor] = None

    # ---- OPERA: the last layer's attention, for the over-trust penalty ----
    # Captured here rather than via output_attentions=True, which on this
    # stack returns an empty tuple under SDPA (see the module docstring) and
    # would otherwise retain all 32 layers -- 3.9 GB at 5 beams on a 620-token
    # prefill. Only the last query row is needed, and only at one layer.
    opera_capture: bool = False
    opera_layer: int = -1
    #: ``[B, n_keys]``, max-pooled over heads, in the model dtype. Refilled by
    #: every forward that reaches ``opera_layer``; cleared by the loop first,
    #: so a miss raises instead of reusing the previous candidate's row.
    opera_attn: Optional[torch.Tensor] = None

    # ---- readouts, refilled every forward ----
    collect: bool = True
    diagnostics: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)

    #: Measure every layer and edit nothing. Independent of ``enabled`` and of
    #: ``eager_layers``, because the questions differ: the intervention runs on
    #: the window it was configured for, while Figure 7 needs |AUC - 0.5| for
    #: H_vis at EVERY layer in order to say which window the rule would pick.
    #: ``intervene`` is never called on this path, so the oracle-verified edit
    #: is untouched by anything the diagnostic pass does.
    diagnose: bool = False
    #: Tail windows for Equation 11. The paper reports 1 (instantaneous) and
    #: 32 (smoothed) and finds the shorter window separates better.
    diagnose_tails: Tuple[int, ...] = (1, 32)

    #: Figure 15 capture: layers whose POST-softmax attention is recorded for
    #: the last query, whatever pass is running (untouched, or intervened).
    #: Empty means off, which is the default and the only state any scored run
    #: ever sees. ``captured[layer]`` = ``{"m_sys", "m_vis", "m_txt", "h_vis":
    #: [H], "vis_map": [H, n_img]}`` from the probabilities that were actually
    #: multiplied into V -- i.e. after the edit, rounding included.
    capture_layers: frozenset = field(default_factory=frozenset)
    captured: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)

    def reset_diagnostics(self) -> None:
        self.diagnostics.clear()
        self.captured.clear()

    def sid_read_row(self) -> int:
        """Which row's layer-(agg-1) attention the ranking is read from.

        The released code reads batch element 0 of its own negative forward,
        which is the negative branch. Here the two branches are rows of one
        pass, so it is the first pruned row. Up to ``sid_agg_layer`` the two
        rows are identical anyway -- nothing has happened to either yet -- so
        this only matters if the rows ever stop sharing a prompt.
        """
        if not self.sid_rows:
            return 0
        return int(self.sid_rows[0])

    def span_is_set(self) -> bool:
        return self.img_start >= 0 and self.img_end >= self.img_start

    @contextlib.contextmanager
    def configured(self, **kw: Any) -> Iterator["FoxState"]:
        """Temporarily override fields, restoring them afterwards."""
        saved = {k: getattr(self, k) for k in kw}
        for k, v in kw.items():
            setattr(self, k, v)
        try:
            yield self
        finally:
            for k, v in saved.items():
                setattr(self, k, v)


FOX = FoxState()


# --------------------------------------------------------------------------- #
# the attention function
# --------------------------------------------------------------------------- #
def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA key/value expansion. A no-op for LLaVA-1.5, which is MHA.

    Inlined rather than imported: its module path has moved between
    transformers versions, and this project must run on both 4.57.x and 5.x.
    """
    if n_rep == 1:
        return x
    b, n_kv, s, d = x.shape
    return x[:, :, None].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)


def _opera_capture_attn(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
) -> None:
    """Stash the last query's attention row, max-pooled over heads.

    OPERA reads ``outputs.attentions[-1].max(1, keepdim=True).values`` and
    keeps only the last query row, so that is all this computes: ``q[-1] @
    K.T`` rather than the full matrix. Softmax is row-independent, so the
    values are identical, and it avoids materialising
    ``[5 beams, 32, q, kv]`` per layer.

    Max over heads, not mean -- SID's CT2S averages, OPERA max-pools, and
    the two are different statistics of the same tensor. The pooling runs in
    the model dtype because eager LLaMA casts its fp32 softmax back to the
    query dtype before returning the weights, and OPERA pools that.

    Normalisation is deliberately NOT done here: OPERA divides ``attn_last``
    by its own row sum *after* assembling the square, and a max over heads
    does not sum to 1, so where the division happens is observable.
    """
    n_rep = getattr(module, "num_key_value_groups", 1)
    k_states = _repeat_kv(key, n_rep)
    q_last = query[:, :, -1:, :]
    logits = torch.matmul(q_last, k_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        logits = logits + attention_mask[..., -1:, : k_states.shape[-2]].to(
            logits.dtype)
    probs = F.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
    FOX.opera_attn = probs.max(dim=1).values[:, 0, :]


def _sid_dropped(n_keys: int, device: Any) -> torch.Tensor:
    """Which keys CT2S makes unattendable, for a forward whose ranking is in.

    Raises rather than returning an empty mask when the ranking is missing:
    a silently unpruned negative branch makes SID identical to the baseline
    with twice the compute, and the run would look finished and be wrong.
    """
    from foxrepro.fox.kernel import ct2s_dropped_keys

    if FOX.sid_keep is None:
        raise RuntimeError(
            f"CT2S reached layer >= {FOX.sid_agg_layer} with no keep-set. "
            f"Layer {FOX.sid_agg_layer - 1} must run through this attention "
            "function to read the ranking. Every layer goes through it when "
            "the model is loaded with attn_implementation='fox', so seeing "
            "this means the image span was not set at that layer."
        )
    return ct2s_dropped_keys(
        FOX.sid_keep, FOX.img_start, FOX.img_end, n_keys, device)


def _sid_read_ranking(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
) -> None:
    """Record CT2S's keep-set from this layer's attention, changing nothing.

    Only the last query row is needed, and softmax is row-independent, so
    this computes ``q[-1] @ K.T`` rather than the full ``[B, H, Q, K]``
    matrix: identical values, and it does not have to materialise 93 MB per
    branch at prefill. The caller then hands the layer to SDPA untouched, so
    every one of the 32 layers stays bit-for-bit the stock path and the only
    thing this arm changes is which keys are visible.
    """
    from foxrepro.fox.kernel import ct2s_keep

    n_rep = getattr(module, "num_key_value_groups", 1)
    k_states = _repeat_kv(key, n_rep)
    q_last = query[:, :, -1:, :]
    logits = torch.matmul(q_last, k_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        logits = logits + attention_mask[..., -1:, : k_states.shape[-2]].to(
            logits.dtype)
    # fp32 accumulation then back to the model dtype: what eager LlamaAttention
    # does, and the released mean-over-heads runs on the fp16 result.
    probs = F.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
    FOX.sid_keep = ct2s_keep(
        probs, FOX.img_start, FOX.img_end,
        rank=FOX.sid_rank, row=FOX.sid_read_row(),
        select=FOX.sid_select, generator=FOX.sid_generator,
    )


@contextlib.contextmanager
def causalmm_vision(
    model: Any,
    *,
    rows: Tuple[int, ...] = (1,),
    edit: str = "shuffle",
    generator: Optional[torch.Generator] = None,
    stats: Optional[Dict[str, float]] = None,
) -> Iterator[None]:
    """Make ``rows`` see CausalMM's vision counterfactual, for one generate call.

    ``LlavaModel.get_image_features`` is the right seam: its list is
    ``torch.cat``-ed and ``masked_scatter``-ed into ``inputs_embeds``
    positionally, so replacing element *i* makes batch row *i* -- and only
    that row -- read a different image, with every other tensor and the whole
    language model untouched.

    The body re-does what the stock method does because the stock one returns
    only the projected features, and the counterfactual needs the
    *pre-projector* ones plus the attention. The duplication is covered by a
    test that asserts this reconstruction is bit-identical to
    ``get_image_features`` with attentions off, so a transformers change
    cannot make the clean branch drift silently.

    One deviation that cannot be avoided and must be read with the result:
    ``output_attentions=True`` puts CLIP on its eager path, and that changes
    the hidden states -- measured at max|diff| 3.9e-3 in fp16 on a small
    stand-in. So this arm's CLEAN branch is not bit-identical to the clean
    branch of every other arm in this repo. That is faithful to CausalMM,
    which always passes the flag and derives both branches from the one
    forward; it is recorded because this project's own finding is that a
    last-bits fp16 difference in attention moved POPE by 2.8 points, so
    "the last bits do not matter" is exactly the assumption not to make here.
    """
    from foxrepro.fox.kernel import cf_shuffle_attention, cf_weight_features

    inner = model.model
    orig = inner.get_image_features
    cfg = model.config

    def wrapped(pixel_values, vision_feature_layer=None,
                vision_feature_select_strategy=None, **kw):  # noqa: ANN001
        layer = (vision_feature_layer if vision_feature_layer is not None
                 else cfg.vision_feature_layer)
        strategy = (vision_feature_select_strategy
                    if vision_feature_select_strategy is not None
                    else cfg.vision_feature_select_strategy)
        if not isinstance(layer, int):
            raise ValueError(
                f"CausalMM reads one vision layer ({layer!r} is a pool); the "
                "released code indexes hidden_states and attentions with the "
                "same scalar mm_vision_select_layer"
            )
        if strategy != "default":
            raise ValueError(
                f"CausalMM drops the CLS token (features[:, 1:]), which is "
                f"vision_feature_select_strategy='default', not {strategy!r}"
            )
        if kw.get("image_sizes") is not None:
            raise ValueError(
                "CausalMM is a LLaVA-1.5 method: fixed 336x336, one tile. "
                "image_sizes means an anyres backbone, where the 24x24 "
                "feature grid this assumes does not hold"
            )
        n = int(pixel_values.shape[0])
        if n > 1 and not all(
            torch.equal(pixel_values[0], pixel_values[i]) for i in range(1, n)
        ):
            raise ValueError(
                "the batch rows do not share one image, so running the vision "
                "tower once and reusing it would be wrong. CausalMM's "
                "counterfactual is built from the SAME image as the clean "
                "branch; a differing row means some other perturbation is "
                "also active"
            )
        # One row, not n: the rows are identical, and the attentions are
        # [1, 24, 577, 577] per layer x 24 layers ~ 384 MB in fp16 -- doubling
        # that on a T4 that already holds 13 GB of weights is not free.
        with _eager_vision_tower(inner.vision_tower):
            outs = inner.vision_tower(
                pixel_values[:1], output_hidden_states=True,
                output_attentions=True)
        selected = outs.hidden_states[layer][:, 1:]
        attn = outs.attentions[layer] if outs.attentions is not None else None
        if attn is None:
            raise RuntimeError(
                "the vision tower returned no attentions, so the "
                "counterfactual cannot be built. On transformers >= ~4.52 "
                "output_attentions=True no longer falls back to eager -- it "
                "warns and returns None -- so the eager switch above is "
                "mandatory and did not take effect."
            )
        edited = (cf_shuffle_attention(attn, generator=generator)
                  if edit == "shuffle" else _cf_edit_other(attn, edit))
        weighted = cf_weight_features(selected, edited).to(selected.dtype)
        if stats is not None:
            gain = cf_weight_features(
                torch.ones_like(selected[..., :1]), edited).float()
            stats["cf_gain_mean"] = float(gain.mean())
            stats["cf_gain_std"] = float(gain.std())
        clean = inner.multi_modal_projector(selected)[0]
        cf = inner.multi_modal_projector(weighted)[0]
        out = [clean] * n
        for r in rows:
            if r >= n:
                raise ValueError(
                    f"counterfactual row {r} but the batch has {n} rows")
            out[r] = cf
        if _forward_reads_pooler_output(inner):
            # transformers >= 5.x: `forward` does
            #     self.get_image_features(..., return_dict=True).pooler_output
            # so the per-image list is carried on the vision outputs object
            # rather than being the return value. On 4.57.x the list IS the
            # return value and `forward` cats it directly. The payload is the
            # same list either way; only the wrapper differs.
            outs.pooler_output = out
            return outs
        return out

    # Patch the INSTANCE, and on the way out remove the instance attribute
    # rather than assigning the old bound method back: leaving an attribute
    # that shadows the class method would survive this context for the rest
    # of the process, so a later arm would still be running through it.
    had_own = "get_image_features" in vars(inner)
    inner.get_image_features = wrapped
    try:
        yield
    finally:
        if had_own:  # pragma: no cover - nothing else patches this today
            inner.get_image_features = orig
        else:
            del inner.get_image_features


def _forward_reads_pooler_output(inner: Any) -> bool:
    """Does this transformers version's ``forward`` unwrap ``.pooler_output``?

    ``LlavaModel.get_image_features`` changed contract between the version
    this was written against and the one that runs on Kaggle:

    * 4.57.x returns the per-image list, and ``forward`` does
      ``torch.cat(image_features, dim=0)``;
    * 5.16.x returns the vision outputs object with the list assigned to
      ``.pooler_output``, and ``forward`` does
      ``self.get_image_features(..., return_dict=True).pooler_output``.

    A wrapper that returns the wrong shape fails with
    ``'list' object has no attribute 'pooler_output'`` -- inside
    transformers, pointing nowhere near this file.

    The caller's own source is the only honest discriminator: a version
    number would have to be mapped by hand and would be wrong the first time
    the contract moves again, and both versions' ``get_image_features``
    return something with a ``pooler_output`` attribute, so duck-typing the
    return value cannot tell them apart.
    """
    import inspect

    try:
        src = inspect.getsource(type(inner).forward)
    except (OSError, TypeError) as exc:  # pragma: no cover - packaged source
        raise RuntimeError(
            "cannot read LlavaModel.forward's source, so the shape "
            "get_image_features must return is unknown. CausalMM's wrapper "
            "has to match it exactly; see _forward_reads_pooler_output."
        ) from exc
    return ".pooler_output" in src


@contextlib.contextmanager
def _eager_vision_tower(tower: Any) -> Iterator[None]:
    """Put the vision tower on eager attention, then put it back.

    Required, not an optimisation. CausalMM was written against transformers
    4.31.0, where ``output_attentions=True`` silently fell back to eager. From
    ~4.52 onward it does not: ``sdpa_attention_forward`` warns once and
    returns ``None`` for the weights, so a direct port gets ``attentions=None``
    and builds a counterfactual out of nothing.

    This is also why CausalMM's clean branch cannot be bit-identical to the
    other arms': eager is what the method requires, and eager CLIP does not
    agree with SDPA CLIP in the last bits.
    """
    setter = getattr(tower, "set_attn_implementation", None)
    cfg = getattr(tower, "config", None)
    previous = getattr(cfg, "_attn_implementation", None) if cfg else None
    if setter is not None:
        setter("eager")
    elif cfg is not None:  # pragma: no cover - older transformers
        cfg._attn_implementation = "eager"
    else:  # pragma: no cover - not a transformers module
        raise RuntimeError(
            "cannot switch the vision tower to eager attention, so "
            "output_attentions would come back None"
        )
    try:
        yield
    finally:
        if previous is not None:
            if setter is not None:
                setter(previous)
            elif cfg is not None:  # pragma: no cover
                cfg._attn_implementation = previous


#: Edits that are OURS, not CausalMM's: validation arms rather than ablations.
CF_CONTROL_EDITS = ("constant", "blind")


def _cf_edit_other(attn: torch.Tensor, edit: str) -> torch.Tensor:
    """The three non-default released edits, plus two controls of our own.

    ``random`` / ``uniform`` / ``reversed`` are the paper's ablation and are
    unreachable from the released code -- ``edit_attention``'s default is
    ``shuffle`` and the call site passes nothing -- so they come straight
    from the reference rather than getting their own kernel.

    ``constant`` and ``blind`` are not CausalMM's. They exist because the
    gain ``cf_weight_features`` applies has mean ``1/n_keys`` by construction
    (each attention row is a softmax, so the matrix sums to n_rows and a
    permutation cannot change a mean), which makes the negative branch close
    to image-blind:

    * ``constant`` replaces the shuffled attention with exactly ``1/n_keys``.
      If it produces the same answers as ``shuffle``, then the shuffle is
      decoration and only the magnitude does any work.
    * ``blind`` zeroes the branch's visual features outright. If ``shuffle``
      matches it too, CausalMM is a language-prior contrast and the vision
      counterfactual is a description of something the code does not do.
    """
    from foxrepro.fox.reference import reference_edit_attention

    if edit == "constant":
        return torch.full_like(attn, 1.0 / attn.shape[-1])
    if edit == "blind":
        return torch.zeros_like(attn)
    return reference_edit_attention(attn, edit)


def _capture_post_softmax(layer_idx: int, probs: torch.Tensor) -> None:
    """Record last-query statistics and the visual map of ``probs`` (Fig. 15).

    Read-only: ``probs`` is neither modified nor kept (everything stored is a
    detached CPU copy), so the forward is unchanged by capturing.
    """
    with torch.no_grad():
        last = probs[0:1, :, -1:, :].float()                  # [1, H, 1, K]
        st = diagnostic_stats(last, FOX.img_start, FOX.img_end, tail=1)
        if st is None:
            return
        v_s, v_e = FOX.img_start, FOX.img_end + 1
        row = {k: v[0].detach().cpu() for k, v in st.items()}
        row["vis_map"] = last[0, :, 0, v_s:v_e].detach().cpu()
        FOX.captured[layer_idx] = row


def fox_attention_forward(
    module: Any,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: Optional[float] = None,
    dropout: float = 0.0,
    **kwargs: Any,
) -> Tuple[torch.Tensor, None]:
    """Eager attention with a Fox intervention, on the intervention layers only.

    Every other layer is forwarded to SDPA unchanged, so the model's numerics
    outside the window are byte-for-byte the stock path.

    Returns ``(attn_output, None)``. The ``None`` is deliberate: returning the
    weights would make ``output_attentions=True`` retain 32 x 22 MiB per branch
    for the whole prefill, and nothing needs them -- the per-head statistics are
    computed here and stashed in :data:`FOX`.
    """
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    layer_idx = getattr(module, "layer_idx", None)

    if FOX.opera_capture and layer_idx is not None and layer_idx == FOX.opera_layer:
        _opera_capture_attn(
            module, query, key, attention_mask,
            scaling if scaling is not None
            else float(module.head_dim) ** -0.5,
        )

    if FOX.sid_enabled and layer_idx is not None and FOX.span_is_set():
        agg = FOX.sid_agg_layer
        if layer_idx == agg - 1:
            _sid_read_ranking(module, query, key, attention_mask, scaling
                              if scaling is not None
                              else float(module.head_dim) ** -0.5)
        elif layer_idx >= agg:
            n_keys = key.shape[-2]
            drop = _sid_dropped(n_keys, key.device)
            rows = FOX.sid_rows
            if attention_mask is None:
                raise RuntimeError(
                    "CT2S needs an explicit additive attention mask to write "
                    "into; register() installs eager_mask so that this is "
                    "never None. Seeing None here means the mask builder was "
                    "not registered, which also means causality is gone."
                )
            m = attention_mask[..., :n_keys]
            m = m.expand(query.shape[0], -1, -1, -1).clone()
            fill = torch.finfo(m.dtype).min
            if rows is None:
                m = m.masked_fill(drop.view(1, 1, 1, -1), fill)
            else:
                # list(rows), not a tensor: see FoxState.sid_rows.
                idx = list(rows)
                m[idx] = m[idx].masked_fill(drop.view(1, 1, 1, -1), fill)
            attention_mask = m
        # The layer itself is never altered: fall through to the untouched
        # path below with (possibly) a narrower mask.

    # Two independent reasons to take the eager path: an intervention to apply,
    # or a diagnostic to measure. Keeping them separate is what lets the
    # diagnostic pass run over all 32 layers with mode="off".
    diagnosing = (
        FOX.diagnose and layer_idx is not None and FOX.span_is_set()
    )
    intervening = (
        FOX.enabled
        and FOX.mode != "off"
        and layer_idx is not None
        and layer_idx in FOX.eager_layers
        and FOX.span_is_set()
    )
    if not diagnosing and not intervening:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask,
            scaling=scaling, dropout=dropout, **kwargs,
        )

    # An autocast context would silently re-cast the logit tensor and invalidate
    # the dtype experiment, so refuse rather than produce a quiet wrong number.
    if torch.is_autocast_enabled():
        raise RuntimeError(
            "autocast is enabled inside the Fox attention path. The experiment "
            "varies the pre-softmax logit dtype explicitly; autocast would "
            "override it. Wrap the decode loop in "
            "torch.autocast(device_type='cuda', enabled=False)."
        )

    n_rep = getattr(module, "num_key_value_groups", 1)
    k_states = _repeat_kv(key, n_rep)
    v_states = _repeat_kv(value, n_rep)

    if scaling is None:  # pragma: no cover - transformers always passes it
        scaling = float(module.head_dim) ** -0.5

    # [B, H, Q, K] pre-softmax, in the model dtype. This is the tensor under
    # study: the released intervention writes to it and casts it back, and the
    # cast's rounding is the entire surviving mechanism.
    logits = torch.matmul(query, k_states.transpose(2, 3)) * scaling

    store = resolve_logit_dtype(FOX.logit_dtype, logits)
    if logits.dtype != store:
        logits = logits.to(store)

    # The kernel computes its head statistics from a separate masked fp32 copy,
    # then writes to `logits` raw -- matching the released order, where the
    # causal mask is added only after the intervention.
    if diagnosing:
        # The same separate fp32 mask-applied copy the intervention builds its
        # metrics from, for the same reason: never measure the tensor being
        # mutated. Here nothing is mutated, but the dtype still matters -- a
        # softmax in fp16 would quantise the very masses being compared.
        base = logits.to(torch.float32)
        if attention_mask is not None:
            base = base + attention_mask[..., : k_states.shape[-2]].to(torch.float32)
            base = torch.max(
                base,
                torch.tensor(torch.finfo(torch.float32).min, device=base.device),
            )
        with torch.no_grad():
            dprobs = torch.softmax(base, dim=-1)
            row: Dict[str, torch.Tensor] = {}
            for t in FOX.diagnose_tails:
                st = diagnostic_stats(dprobs, FOX.img_start, FOX.img_end, tail=t)
                if st is None:
                    continue
                for k, v in st.items():
                    row[f"{k}_t{t}"] = v.detach().float().cpu()
        if row:
            FOX.diagnostics[layer_idx] = row
        del base, dprobs

    if not intervening:
        # Diagnostic-only: hand the unaltered logits to the same softmax the
        # untouched path would have used. This is eager where the untouched
        # path is SDPA, so the result agrees to kernel tolerance rather than
        # bit for bit (~3e-7 in fp32); tests/test_diagnose.py pins both that
        # and the exact property -- measuring must not perturb an
        # intervention running beside it.
        if attention_mask is not None:
            logits = logits + attention_mask[..., : k_states.shape[-2]].to(logits.dtype)
            logits = torch.max(
                logits,
                torch.tensor(torch.finfo(logits.dtype).min, device=logits.device,
                             dtype=logits.dtype),
            )
        acc = torch.float32 if FOX.softmax_dtype == "fp32" else logits.dtype
        probs = F.softmax(logits, dim=-1, dtype=acc).to(query.dtype)
        if layer_idx in FOX.capture_layers:
            _capture_post_softmax(layer_idx, probs)
        out = torch.matmul(probs, v_states).transpose(1, 2).contiguous()
        return out, None

    logits, diag = intervene(
        logits,
        FOX.img_start,
        FOX.img_end,
        mode=FOX.mode,
        gamma=FOX.gamma,
        ratio=FOX.ratio,
        logit_dtype=FOX.logit_dtype,
        attention_mask=attention_mask,
        rows=FOX.branch_rows,
        use_m_sys=FOX.use_m_sys,
        grid_step=FOX.grid_step,
        noise_halfwidth=FOX.noise_halfwidth,
        generator=FOX.generator,
        anchor=FOX.anchor,
        anchor_state=FOX.anchor_state,
        layer=layer_idx if layer_idx is not None else 0,
    )
    if FOX.collect and diag is not None:
        FOX.diagnostics[layer_idx] = {
            k: v.detach() for k, v in diag.items()
        }

    acc = torch.float32 if FOX.softmax_dtype == "fp32" else logits.dtype
    if logits.numel() > LARGE_TAIL_ELEMS:
        # Same arithmetic, element for element, in head chunks: the mask add,
        # the clamp and the softmax over the key axis are all independent per
        # (batch, head, query) row, so slicing heads changes no value. What it
        # avoids is holding the biased copy, the clamped copy and an fp32
        # softmax of the whole [B,H,Q,K] tensor at once (3.5x its size for fp16).
        # InternVL3 prompts reach 3.3k tokens; LLaVA never gets here.
        probs = _masked_softmax_in_head_chunks(
            logits, attention_mask, k_states.shape[-2], acc, query.dtype)
    else:
        if attention_mask is not None:
            logits = logits + attention_mask[..., : k_states.shape[-2]].to(logits.dtype)
            logits = torch.max(
                logits,
                torch.tensor(torch.finfo(logits.dtype).min, device=logits.device,
                             dtype=logits.dtype),
            )
        probs = F.softmax(logits, dim=-1, dtype=acc).to(query.dtype)

    if layer_idx in FOX.capture_layers:
        _capture_post_softmax(layer_idx, probs)
    out = torch.matmul(probs, v_states).transpose(1, 2).contiguous()
    return out, None


#: Above this many elements the post-intervention mask/softmax runs in head
#: chunks (2**26 = 64M; LLaVA's largest layer tensor is about 31M).
LARGE_TAIL_ELEMS = 1 << 26
#: fp32 elements one chunk may hold (32M = 128 MiB).
_TAIL_CHUNK_ELEMS = 1 << 25


def _masked_softmax_in_head_chunks(
    logits: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    n_keys: int,
    acc: torch.dtype,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """``softmax(max(logits + mask, finfo.min))`` over head slices.

    Bit-identical to the unchunked expression: every op is elementwise or a
    reduction along the key axis, which no head slice crosses.
    """
    B, H, Q, K = logits.shape
    probs = torch.empty((B, H, Q, K), dtype=out_dtype, device=logits.device)
    step = max(1, _TAIL_CHUNK_ELEMS // max(1, B * Q * K))
    floor = torch.tensor(torch.finfo(logits.dtype).min, device=logits.device,
                         dtype=logits.dtype)
    for h0 in range(0, H, step):
        part = logits[:, h0:h0 + step]
        if attention_mask is not None:
            m = attention_mask[..., :n_keys]
            if m.shape[1] == H and H > 1:      # a per-head mask, not [B,1,Q,K]
                m = m[:, h0:h0 + step]
            part = part + m.to(logits.dtype)
            part = torch.max(part, floor)
        probs[:, h0:h0 + step] = F.softmax(part, dim=-1, dtype=acc).to(out_dtype)
    return probs


# --------------------------------------------------------------------------- #
# registration
# --------------------------------------------------------------------------- #
def register() -> Dict[str, Any]:
    """Register ``"fox"`` as an attention implementation and a mask builder.

    Must be called before ``from_pretrained``. Idempotent.

    Returns a small dict describing what was registered, for the record.
    """
    try:
        from transformers import AttentionInterface, AttentionMaskInterface
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "This transformers release has no AttentionInterface, so there is "
            "no supported way to write to the pre-softmax attention logits. "
            "Run scripts/probe_host.py: it checks the capability rather than "
            "the version number."
        ) from exc

    from transformers.masking_utils import eager_mask

    AttentionInterface.register(ATTN_NAME, fox_attention_forward)
    # Not optional. Without a registered mask builder, transformers passes
    # attention_mask=None and causality is silently dropped. `eager_mask`
    # always materialises an explicit additive float mask, which the eager body
    # needs and which sdpa_attention_forward also accepts. The cost is that the
    # SDPA layers cannot take the flash kernel; attention is ~2.4% of prefill
    # FLOPs, so that is a sub-2% price for correctness.
    AttentionMaskInterface.register(ATTN_NAME, eager_mask)
    return describe_environment()


def describe_environment() -> Dict[str, Any]:
    """Versions and capabilities, to be recorded alongside every run."""
    info: Dict[str, Any] = {"attn_name": ATTN_NAME}
    try:
        import transformers

        info["transformers_version"] = getattr(transformers, "__version__", "unknown")
        info["has_attention_interface"] = hasattr(transformers, "AttentionInterface")
        info["has_mask_interface"] = hasattr(transformers, "AttentionMaskInterface")
    except ImportError:  # pragma: no cover
        info["transformers_version"] = None
    info["torch_version"] = torch.__version__
    if torch.cuda.is_available():
        info["n_gpus"] = torch.cuda.device_count()
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["compute_capability"] = f"{p.major}.{p.minor}"
    return info


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_llava(
    model_id: str = "llava-hf/llava-1.5-7b-hf",
    *,
    dtype: str = "fp16",
    device_map: str = "auto",
    eager_layers: Optional[frozenset] = None,
    allow_cpu: bool = False,
) -> Tuple[Any, Any]:
    """Load LLaVA-1.5 with the Fox attention active on the chosen layers.

    ``device_map="auto"`` shards the layers across every visible GPU, which is
    what makes a 2x T4 16 GB host viable: 13.16 GiB of fp16 weights do not fit
    one card with headroom, but ~6.6 GiB per card plus ~0.55 GiB of KV does.
    Quantization is deliberately unavailable -- it would change the numerical
    precision of the very tensor under study.

    Returns ``(model, processor)``.
    """
    return load_backbone(model_id, dtype=dtype, device_map=device_map,
                         eager_layers=eager_layers, allow_cpu=allow_cpu)


#: Which sub-config carries the decoder, by ``config.model_type``.
#:
#: ``attn_implementation`` is a dict keyed on sub-config name, and the Fox
#: patch must land on the TEXT tower only -- the vision tower stays on sdpa,
#: because the intervention is defined over image KEYS in the decoder and
#: patching the encoder would change the features themselves. Every backbone
#: here happens to use ``text_config``/``vision_config``, which is the
#: transformers convention; a model that does not is a refusal, not a guess.
_DECODER_SUBCONFIG = {"llava": ("text_config", "vision_config"),
                      "qwen3_vl": ("text_config", "vision_config"),
                      "internvl": ("text_config", "vision_config"),
                      "instructblip": ("text_config", "vision_config")}

#: Sub-configs a backbone has BEYOND the decoder and the vision tower, and the
#: implementation to pin them to. InstructBLIP has a third tower: the Q-Former
#: sits between the ViT and the decoder, and a dict ``attn_implementation``
#: that omits it leaves that sub-config unset. It is pinned to ``eager`` (the
#: one implementation every attention class supports), never to ``fox``: the
#: Q-Former produces the 32 query features the intervention then reads as KEYS,
#: so patching it would change the thing being measured, exactly as patching
#: the ViT would.
_EXTRA_ATTN_PINS: Dict[str, Dict[str, str]] = {
    "instructblip": {"qformer_config": "eager"},
}


def load_backbone(
    model_id: str = "llava-hf/llava-1.5-7b-hf",
    *,
    dtype: str = "fp16",
    device_map: str = "auto",
    eager_layers: Optional[frozenset] = None,
    allow_cpu: bool = False,
) -> Tuple[Any, Any]:
    """Load any image-text backbone with the Fox attention on its decoder.

    Generalises :func:`load_llava`, which remains as the LLaVA-1.5 name.
    ``scripts/probe_backbone.py`` answers whether a candidate will work here
    from its config alone -- it reported Qwen3-VL-8B and InternVL3-8B as
    runnable with the patch reaching the decoder, which is what made this
    worth writing.

    Quantization stays unavailable for every backbone: it would change the
    precision of the tensor under study, and r2 established that the
    precision IS the effect.
    """
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    torch_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16,
                   "fp32": torch.float32}[dtype]
    if dtype == "bf16" and torch.cuda.is_available():
        if torch.cuda.get_device_properties(0).major < 8:
            raise ValueError(
                "bf16 weights on a pre-Ampere GPU are emulated and will be "
                "extremely slow. bf16 is for --logit-dtype, not --dtype."
            )

    _refuse_cpu_only_host(dtype, allow_cpu=allow_cpu)
    _refuse_unconverted_checkpoint(model_id)

    from foxrepro.fox import shikra as _shikra

    if _shikra.is_shikra_id(model_id):
        # BEFORE AutoConfig: the delta's config.json says model_type "shikra",
        # which transformers has never heard of. See fox/shikra.py.
        return _shikra.load_shikra(
            model_id, dtype=dtype, device_map=device_map,
            eager_layers=eager_layers, allow_cpu=allow_cpu)

    cfg = AutoConfig.from_pretrained(model_id)
    mt = getattr(cfg, "model_type", "")
    if mt not in _DECODER_SUBCONFIG:
        raise ValueError(
            f"model_type {mt!r} has no known decoder sub-config. Fox patches "
            f"the TEXT tower only, so guessing the key would silently patch "
            f"nothing or patch the vision tower. Run "
            f"scripts/probe_backbone.py --model-id {model_id} and add it to "
            f"_DECODER_SUBCONFIG once the layout is known. "
            f"Known: {sorted(_DECODER_SUBCONFIG)}"
        )
    text_key, vision_key = _DECODER_SUBCONFIG[mt]

    register()
    if eager_layers is not None:
        FOX.eager_layers = eager_layers

    model, info = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch_dtype,            # `torch_dtype` is deprecated from 4.56
        attn_implementation={text_key: ATTN_NAME, vision_key: "sdpa",
                             **_EXTRA_ATTN_PINS.get(mt, {})},
        device_map=device_map,
        output_loading_info=True,
    )
    _assert_fully_loaded(model_id, info)
    model = model.eval()
    _ensure_decoder_is_patched(
        model, {text_key: ATTN_NAME, vision_key: "sdpa",
                **_EXTRA_ATTN_PINS.get(mt, {})}, text_key)
    if mt == "instructblip":
        # NOT AutoProcessor. Salesforce/instructblip-vicuna-7b's
        # processor_config.json names "processor_class":
        # "InstructBlipVideoProcessor", so AutoProcessor builds the video
        # path, which needs torchvision and inserts no image tokens: smoke-r28
        # died on "no image token (id=32001) in input_ids". The explicit class
        # reads num_query_tokens=32 from the same file and prepends exactly 32.
        from transformers import InstructBlipProcessor

        processor = InstructBlipProcessor.from_pretrained(model_id)
        nq = getattr(processor, "num_query_tokens", None)
        if nq is None:
            processor.num_query_tokens = int(model.config.num_query_tokens)
    else:
        processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def _ensure_decoder_is_patched(model: Any, impl: Dict[str, str],
                               text_key: str) -> None:
    """Make the decoder run the Fox attention, or refuse.

    ``from_pretrained(attn_implementation={...})`` is enough for LLaVA,
    Qwen3-VL and InternVL3, but MEASURED on transformers 4.57.1 it is NOT for
    InstructBLIP: the wrapper builds its decoder with
    ``AutoModelForCausalLM.from_config(config.text_config)`` and the dict has
    been lost by then, so the inner LLaMA comes up on ``sdpa`` while every
    check that only reads the dict says ``fox``. A whole benchmark would then
    run the unpatched model and report a plausible number. So the outcome is
    read off the decoder's own config, re-applied with the post-construction
    API if it is wrong, and read again.
    """
    sub = getattr(model.config, text_key)
    if sub._attn_implementation == ATTN_NAME:
        return
    model.set_attn_implementation(impl)
    got = getattr(model.config, text_key)._attn_implementation
    if got != ATTN_NAME:
        raise RuntimeError(
            f"the decoder reports attn_implementation={got!r} after "
            f"set_attn_implementation({impl}); Fox's attention is not running "
            f"on this checkpoint and every number from it would be the "
            f"unpatched model's"
        )


#: Checkpoints known to use the original LLaVA key layout rather than the
#: HuggingFace-converted one. Weight-identical, but not loadable as a
#: ``LlavaForConditionalGeneration``.
_UNCONVERTED_PREFIXES = ("liuhaotian/",)


def _refuse_cpu_only_host(dtype: str, allow_cpu: bool = False) -> None:
    """Stop before loading 14 GB when there is no GPU to load it onto.

    Round 4 sessions 1 and 2 ran to the ten-hour wall on a Kaggle notebook
    whose accelerator was never attached. ``torch`` was the CPU build, fp16
    matmuls fell back to software, and a caption that costs 7.8 s on two T4s
    took 724 s -- 93x slower. Each session produced about fifty usable
    captions out of five hundred and then died on SIGTERM, and because the
    plan's other jobs never started, twenty GPU-hours of quota bought nothing.

    Nothing stopped it. ``probe_host.py`` runs first and reports the problem,
    but the runner only echoes a warning, and ``device_map="auto"`` places the
    model on CPU without complaint -- which is the right default for a laptop
    and exactly wrong for an unattended ten-hour session.

    Args:
        dtype: the weight dtype requested.
        allow_cpu: set by ``--allow-cpu`` for a deliberate CPU run.

    Raises:
        RuntimeError: when no CUDA device is visible and ``allow_cpu`` is not
            set.
    """
    if allow_cpu or torch.cuda.is_available():
        return
    raise RuntimeError(
        "no CUDA device is visible, so this run would execute on CPU.\n"
        f"  torch {torch.__version__} "
        f"({'CPU build' if '+cpu' in torch.__version__ else 'CUDA build'}), "
        f"torch.cuda.is_available() = False\n"
        "On Kaggle this means the notebook's accelerator is not attached: "
        "set Sidebar -> Accelerator = GPU T4 x2 and restart the session.\n"
        f"A {dtype} LLaVA-1.5-7B caption costs about 7.8 s on two T4s and "
        "about 724 s on CPU, so a ten-hour session would finish roughly one "
        "job in ten.\n"
        "Pass --allow-cpu if you really intend a CPU run."
    )


def _refuse_unconverted_checkpoint(model_id: str) -> None:
    """Fail before downloading 13.5 GB that cannot be used.

    ``liuhaotian/llava-v1.5-7b`` stores the language model under
    ``model.layers.*`` while transformers expects
    ``model.language_model.layers.*``, and it ships no
    ``preprocessor_config.json``. ``from_pretrained`` does not treat that as an
    error: it reports the vision tower and the projector as MISSING and
    **initialises them randomly**, then carries on. A model in that state
    produces fluent captions that have nothing to do with the image, and no
    metric downstream can tell.
    """
    if model_id.startswith(_UNCONVERTED_PREFIXES):
        raise ValueError(
            f"{model_id!r} is the original LLaVA checkpoint, not the "
            f"HuggingFace-converted one. transformers would load it with a "
            f"RANDOMLY INITIALISED vision tower and projector -- producing "
            f"fluent output unrelated to the image, which no metric would "
            f"catch.\n"
            f"Use 'llava-hf/llava-1.5-7b-hf' (weight-identical, correct key "
            f"layout, ships an image processor).\n"
            f"The original repo belongs to Track A, which runs the paper's own "
            f"vendored transformers 4.29.2 and expects that layout."
        )


def _assert_fully_loaded(model_id: str, info: Dict[str, Any]) -> None:
    """Refuse a checkpoint that did not populate every parameter.

    The general form of the guard above: any key transformers reports as
    missing was newly initialised, i.e. random. Silence here is how a whole
    benchmark run ends up measuring noise, so this is a hard error rather than
    a warning -- the one thing worse than a crash is a plausible number.
    """
    missing = list(info.get("missing_keys") or ())
    if not missing:
        return
    # InstructBLIP-specific: the Q-Former and ``query_tokens`` are the tower
    # that turns ViT features into the 32 image keys. Left random they produce
    # fluent text that ignores the picture, so say so by name.
    qformer_missing = [k for k in missing
                       if "qformer" in k or "query_tokens" in k]
    if qformer_missing:
        raise RuntimeError(
            f"{model_id!r} left {len(qformer_missing)} Q-Former / query_tokens "
            f"parameters uninitialised (e.g. {qformer_missing[0]}), so the 32 "
            f"image tokens are computed by a RANDOM Q-Former. The decoder "
            f"would still answer fluently and ignore the image. Check "
            f"--model-id and the fp16 copy's conversion "
            f"(scripts/cast_checkpoint_fp16.py must keep every tensor)."
        )
    shown = ", ".join(missing[:8])
    more = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
    raise RuntimeError(
        f"{model_id!r} left {len(missing)} parameters uninitialised, so they "
        f"are RANDOM: {shown}{more}.\n"
        f"This is not recoverable by retrying -- the checkpoint's key layout "
        f"does not match LlavaForConditionalGeneration. Check --model-id; it "
        f"must be the HuggingFace-converted repo ('llava-hf/llava-1.5-7b-hf')."
    )


#: Backbones whose image-token count is FIXED, by ``config.model_type``.
#:
#: LLaVA-1.5 with CLIP ViT-L/336 always expands ``<image>`` into 336/14 =
#: 24x24 = 576 ids, so a different width there means the processor took the
#: pre-4.44 "legacy" path that spliced embeddings inside the model and the
#: key indices are not what they appear to be. That check is worth keeping.
#:
#: A model ABSENT from this map has a dynamic count and the width carries no
#: information: Qwen3-VL merges patches 2x2 at dynamic resolution, InternVL3
#: tiles dynamically. For those the span is derived per sample and only its
#: contiguity is asserted. The 576 was never logic -- it was always a guard.
#:
#: InstructBLIP: the Q-Former emits ``num_query_tokens`` = 32 features whatever
#: the image, and HF's processor writes exactly that many ``<image>`` ids,
#: PREPENDED before BOS (the release does the same: ``torch.cat([inputs_llm,
#: inputs_embeds])``). So the span is ``[0, 31]`` and there are no system
#: keys before it.
#:
#: Shikra: 256 ``<im_patch>`` ids, the CLIP ViT-L/14 patch grid at 224 px
#: (16 x 16) with the CLS token dropped. The ``<im_start>`` / ``<im_end>``
#: markers around them are NOT in the span (fox/shikra.py explains why that is
#: also what the release's ``[img_s + 1, img_e)`` selects).
FIXED_SPAN_WIDTH: Dict[str, int] = {"llava": 576, "instructblip": 32,
                                    "shikra": 256}


def expected_span_width(model: Any) -> Optional[int]:
    """The fixed image-token count for this backbone, or None if dynamic."""
    cfg = getattr(model, "config", model)
    return FIXED_SPAN_WIDTH.get(getattr(cfg, "model_type", ""), None)


def resolve_image_token_id(model: Any) -> int:
    """The image placeholder id, under whichever name the config uses.

    LLaVA calls it ``image_token_index``; Qwen3-VL and InternVL3 call it
    ``image_token_id``. Reading only the first is how a backbone port turns
    into an AttributeError three layers down instead of a clear refusal.
    """
    cfg = getattr(model, "config", model)
    for name in ("image_token_index", "image_token_id"):
        got = getattr(cfg, name, None)
        if got is not None:
            return int(got)
    raise ValueError(
        f"{getattr(cfg, 'model_type', type(model).__name__)} declares neither "
        f"image_token_index nor image_token_id; pass image_token_id explicitly"
    )


def locate_image_span(input_ids: torch.Tensor, image_token_id: int,
                      expected_width: Optional[int] = 576) -> Tuple[int, int]:
    """Half-open-exclusive ``(img_start, img_end)`` with ``img_end`` inclusive.

    ``expected_width`` is asserted when given and ignored when ``None``. It
    defaults to LLaVA-1.5's 576 so that every existing caller keeps the check
    it had; :func:`expected_span_width` supplies the right value per model.

    System keys are everything before ``img_start``, which is what the paper's
    ``m_sys`` measures.
    """
    pos = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
    if pos.numel() == 0:
        raise ValueError(
            f"no image token (id={image_token_id}) in input_ids. This "
            "checkpoint may use the legacy embedding-splice path, in which "
            "case the image keys are not addressable from input_ids."
        )
    start, end = int(pos[0].item()), int(pos[-1].item())
    width = end - start + 1
    if width != int(pos.numel()):
        # Taking first and last would otherwise swallow whatever sits
        # between two images, and m_sys would be measured over a span that
        # is partly text. Cheap to check and impossible to see downstream.
        raise ValueError(
            f"image tokens are not contiguous: {pos.numel()} tokens spread "
            f"over {width} positions ({start}..{end}). Fox scores one "
            f"contiguous visual span; multi-image inputs are not supported."
        )
    if expected_width is not None and width != expected_width:
        raise ValueError(
            f"expected {expected_width} image tokens, found {width}. For "
            "LLaVA-1.5/CLIP-336 check the processor config (patch_size=14, "
            "num_additional_image_tokens=1) before trusting any key index; "
            "for a dynamic-resolution backbone pass expected_width=None."
        )
    return start, end


# --------------------------------------------------------------------------- #
# dual-branch decode
# --------------------------------------------------------------------------- #
def _sample_from(
    logits: torch.Tensor, *, top_p: float, temperature: float, greedy: bool,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Nucleus sampling or argmax over a single ``[V]`` logit row.

    Top-p goes through HuggingFace's own ``TemperatureLogitsWarper`` and
    ``TopPLogitsWarper``, in that order, because that is exactly what the
    released code does: ``vcd_sample.py`` applies ``logits_warper`` to the
    fused logits before ``softmax`` + ``multinomial``.

    This was originally hand-rolled, and the hand-rolled version kept one
    token fewer than HuggingFace in about 5% of rows. HF sorts ascending and
    drops the tail whose cumulative mass is ``<= 1 - top_p``; the hand-rolled
    version sorted descending and kept while the exclusive cumulative mass was
    ``<= top_p``. Those boundaries differ in strictness, and the two cumulative
    sums accumulate in opposite order so they also differ in the last bits. The
    affected token is always the least probable one in the support and would
    almost never be drawn -- but "almost never" is not "never", and a
    reproduction should not carry an avoidable difference in its sampler.

    ``torch.multinomial`` requires its generator on the same device as the
    probabilities. With ``device_map="auto"`` the logits come back on whichever
    device accelerate put the head on, which is not something this function
    should have to know -- so if the devices disagree, the single 32k-wide
    vector is moved to the generator's device. That costs nothing measurable
    and makes a seeded run reproduce the same tokens regardless of how the
    model happened to be sharded.
    """
    if greedy:
        return logits.argmax(dim=-1)

    from transformers import TemperatureLogitsWarper, TopPLogitsWarper

    out_device = logits.device
    if generator is not None and generator.device != logits.device:
        logits = logits.to(generator.device)

    x = logits.float().unsqueeze(0)
    if temperature != 1.0:
        x = TemperatureLogitsWarper(max(temperature, 1e-6))(None, x)
    if top_p < 1.0:
        x = TopPLogitsWarper(top_p)(None, x)
    probs = F.softmax(x[0], dim=-1)
    tok = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
    return tok.to(out_device)


@torch.inference_mode()
def fox_diagnose(
    model: Any,
    inputs: Dict[str, torch.Tensor],
    *,
    tails: Tuple[int, ...] = (1, 32),
    image_token_id: Optional[int] = None,
    softmax_dtype: str = "fp32",
) -> Dict[str, Any]:
    """One forward pass, no generation: the attention statistics per head.

    This is the measurement behind Table 13 and Figures 3 and 7. It generates
    nothing, so it costs one prefill per sample instead of a decode loop --
    the whole diagnostic sweep is about an hour where the table rows are tens.

    It reads EVERY layer, not the intervention window, because Figure 7 plots
    |AUC - 0.5| for H_vis per layer and the paper's automatic window rule is
    "retain the contiguous early-to-mid window above the threshold". A sweep
    restricted to the window that the rule is supposed to choose could not
    check the rule.

    Nothing is edited: ``intervene`` is never reached. The output is NOT
    bit-identical to an untouched forward, though -- measuring forces the
    eager path, and eager and SDPA reduce in different orders, which is worth
    about 3e-7 in fp32 on the tiny model. That costs nothing here because this
    pass generates nothing and no number is read from its logits; the labels
    that turn these statistics into an AUC come from an archived generation
    run, joined on ``sample_id``. It would matter if diagnosis were ever
    switched on during a scored run, so the test asserts the property that
    protects that case: measuring alongside an intervention leaves the
    intervened output bit-identical.

    Returns ``{"layers": {layer_idx: {stat_name: [H] floats}}, "n_layers":
    int, "n_heads": int, "img_start": int, "img_end": int,
    "n_prompt_tokens": int}``.
    """
    if image_token_id is None:
        image_token_id = resolve_image_token_id(model)

    input_ids = inputs["input_ids"]
    img_start, img_end = locate_image_span(
        input_ids, int(image_token_id), expected_span_width(model))
    n_layers = int(getattr(
        getattr(model.config, "text_config", model.config),
        "num_hidden_layers",
    ))

    FOX.reset_diagnostics()
    with FOX.configured(
        enabled=False,
        mode="off",
        diagnose=True,
        diagnose_tails=tuple(int(t) for t in tails),
        img_start=img_start,
        img_end=img_end,
        eager_layers=frozenset(range(n_layers)),
        softmax_dtype=softmax_dtype,
        collect=True,
        branch_rows=None,
    ):
        model(**inputs, use_cache=False)
        layers = {
            int(idx): {k: v[0].tolist() for k, v in row.items()}
            for idx, row in FOX.diagnostics.items()
        }
    if not layers:
        raise RuntimeError(
            "no layer produced statistics. Either the visual span is empty -- "
            "check that the processor expanded <image> rather than taking the "
            "pre-4.44 legacy path -- or the model was not loaded with "
            "attn_implementation='fox'."
        )
    any_row = next(iter(layers.values()))
    n_heads = len(next(iter(any_row.values())))
    return {
        "layers": layers,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "img_start": int(img_start),
        "img_end": int(img_end),
        "n_prompt_tokens": int(input_ids.shape[-1]),
    }


def fox_diagnose_paired(
    model: Any,
    inputs: Dict[str, torch.Tensor],
    *,
    capture_layers: Tuple[int, ...] = RELEASED_LAYERS,
    mode: str = "as_implemented",
    gamma: float = 10000.0,
    ratio: float = 0.35,
    logit_dtype: str = "native",
    softmax_dtype: str = "fp32",
    image_token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Paper Figure 15: the same decision step, before and after the edit.

    NOT RUN ANYWHERE YET (it needs a model and a GPU for real samples); the
    tiny-model tests pin its mechanics. Two forward passes over one prompt, no
    generation:

    * pass A, untouched: nothing is edited, the post-softmax attention of the
      last query is captured on ``capture_layers``;
    * pass B, intervened: the same capture, with the Fox edit on
      ``capture_layers`` (and ``collect`` on, so the head mask and the joint
      score ``S = m_sys * H_vis`` the edit selected on are returned).

    For a POPE question the model answers with ONE token and ``max_new_tokens``
    is 1, so the decision-critical step IS the last prefill query; no KV-cache
    decode loop is needed, and "a fixed decision-critical step" is exactly
    reproducible. For free-form captions the step would have to be chosen (and
    the cache replayed), which this function does not do.

    The values compared are statistics of the probabilities that were actually
    multiplied into V, so rounding in the edited logits is included -- under
    ``mode="as_implemented"`` the edit is a softmax-shift no-op in exact
    arithmetic, and whatever differs between A and B is that rounding.

    Returns ``{"layers": {layer: {"head_mask": [H] bool, "score": [H],
    "before": {m_sys, m_vis, m_txt, h_vis: [H], vis_map: [H][n_img]},
    "after": {same}}}, "img_start", "img_end", "n_prompt_tokens"}``. Only the
    heads in ``head_mask`` were edited; the rest are controls.
    """
    if image_token_id is None:
        image_token_id = resolve_image_token_id(model)
    input_ids = inputs["input_ids"]
    img_start, img_end = locate_image_span(
        input_ids, int(image_token_id), expected_span_width(model))
    n_layers = int(getattr(
        getattr(model.config, "text_config", model.config), "num_hidden_layers"))
    layers = frozenset(int(l) for l in capture_layers)
    common = dict(
        diagnose=False, img_start=img_start, img_end=img_end,
        eager_layers=layers, softmax_dtype=softmax_dtype,
        capture_layers=layers, branch_rows=None,
    )

    def to_lists(row: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        return {k: v.tolist() for k, v in row.items()
                if k in ("m_sys", "m_vis", "m_txt", "h_vis", "vis_map")}

    with torch.inference_mode():
        FOX.reset_diagnostics()
        # Pass A. diagnose=True is what routes the capture layers through the
        # eager path with nothing edited; it only has to be on for them.
        with FOX.configured(enabled=False, mode="off", collect=False,
                            **{**common, "diagnose": True,
                               "diagnose_tails": (1,),
                               "eager_layers": frozenset(range(n_layers))}):
            model(**inputs, use_cache=False)
            before = {l: to_lists(r) for l, r in FOX.captured.items()}
        FOX.reset_diagnostics()
        with FOX.configured(enabled=True, mode=mode, gamma=gamma, ratio=ratio,
                            logit_dtype=logit_dtype, collect=True, **common):
            model(**inputs, use_cache=False)
            after = {l: to_lists(r) for l, r in FOX.captured.items()}
            picked = {l: {"head_mask": d["head_mask"][0].tolist(),
                          "score": d["score"][0].float().tolist()}
                      for l, d in FOX.diagnostics.items() if "head_mask" in d}
        FOX.reset_diagnostics()
    out = {}
    for l in sorted(layers):
        if l in before and l in after and l in picked:
            out[l] = {**picked[l], "before": before[l], "after": after[l]}
    if not out:
        raise RuntimeError("no layer was captured in both passes; check the "
                           "visual span and attn_implementation='fox'")
    return {"layers": out, "img_start": int(img_start), "img_end": int(img_end),
            "n_prompt_tokens": int(input_ids.shape[-1])}


def _is_instructblip(model: Any) -> bool:
    return getattr(getattr(model, "config", None), "model_type", "") \
        == "instructblip"


def _instructblip_step(model: Any, step: int, ids: torch.Tensor,
                       mask: torch.Tensor, pixel_values: torch.Tensor,
                       qf_ids: torch.Tensor, qf_mask: torch.Tensor,
                       cache: Any) -> Tuple[Any, Any]:
    """One decoder forward for InstructBLIP, with a KV cache.

    The wrapper's own ``forward`` cannot be used after the prefill: it takes
    ``pixel_values`` and ``qformer_input_ids`` unconditionally, re-runs the ViT
    and the Q-Former, and scatters their 32 features into the placeholder
    positions of ``input_ids`` -- which with a single new token would raise a
    shape error at best. LLaVA's wrapper tolerates ``pixel_values=None``;
    this one does not. So the prefill goes through the wrapper (it is the only
    place the image is encoded) and every later step calls the inner
    ``language_model`` on the new token with the cache, which is exactly what
    ``generate()`` does for this class. The returned object exposes
    ``.logits`` either way.
    """
    if step == 0:
        out = model(
            pixel_values=pixel_values, qformer_input_ids=qf_ids,
            qformer_attention_mask=qf_mask, input_ids=ids,
            attention_mask=mask, use_cache=True,
        )
        return out, out.language_model_outputs.past_key_values
    out = model.language_model(
        input_ids=ids[:, -1:], attention_mask=mask,
        past_key_values=cache, use_cache=True,
    )
    return out, out.past_key_values


#: Input keys ``fox_generate`` handles itself. Every other tensor the processor
#: returns is a visual side-input (Qwen3-VL's ``image_grid_thw``, a newer
#: processor's ``mm_token_type_ids``) and is forwarded on the prefill step.
_HANDLED_INPUT_KEYS = frozenset({
    "input_ids", "attention_mask", "pixel_values",
    "qformer_input_ids", "qformer_attention_mask",
})


def _uses_mrope(model: Any) -> bool:
    """True for models whose inner model keeps ``rope_deltas`` (Qwen2/3-VL),
    i.e. whose positions are 3D and derived inside the forward pass."""
    return hasattr(getattr(model, "model", None), "rope_deltas")


def _eos_ids(model: Any) -> frozenset:
    """Every id that ends generation: the decoder config's, plus the model's
    generation config's. Qwen-family checkpoints list ``<|im_end|>`` in one and
    sometimes only there, and a loop that watches the wrong one never stops
    before ``max_new_tokens`` -- a plausible, slow, wrong CHAIR caption."""
    ids = set()
    sources = (getattr(getattr(model, "config", None), "text_config", None),
               getattr(model, "generation_config", None))
    for src in sources:
        got = getattr(src, "eos_token_id", None)
        if got is None:
            continue
        for g in (got if isinstance(got, (list, tuple)) else [got]):
            ids.add(int(g))
    return frozenset(ids)


# Directly above fox_generate, and nothing may be inserted between this line and
# the def. The InstructBLIP port once added two helpers between a decorator and
# its function: the decorator moved onto the first helper, fox_generate ran with
# autograd ON, every forward kept its graph, and GPU memory grew ~1.26 GiB per
# CausalMM sample until it OOMed (r24, r25, r26). Values were unaffected, which
# is why nothing but memory showed it.
@torch.inference_mode()
def fox_generate(
    model: Any,
    inputs: Dict[str, torch.Tensor],
    *,
    max_new_tokens: int = 512,
    mode: str = "as_implemented",
    gamma: float = 10000.0,
    ratio: float = 0.35,
    tau_js: float = 0.15,
    alpha: float = 2.0,
    beta: float = 0.1,
    fuse_strategy: str = "hybrid",
    anchor: str = "y_prev",
    logit_dtype: str = "native",
    softmax_dtype: str = "fp32",
    greedy: bool = False,
    mask_greedy: bool = False,
    top_p: float = 0.9,
    temperature: float = 1.0,
    eager_layers: Optional[frozenset] = None,
    seed: Optional[int] = None,
    collect_trace: bool = False,
    single_branch: bool = False,
    pixel_values_do: Optional[torch.Tensor] = None,
    fusion: str = "fox_additive",
    cd_alpha: float = 1.0,
    cd_beta: float = 0.1,
    input_ids_do: Optional[torch.Tensor] = None,
    attn_mask_do: Optional[torch.Tensor] = None,
    sid: bool = False,
    sid_agg_layer: int = 2,
    sid_rank: int = 100,
    sid_select: str = "lowest",
    cf_vision: bool = False,
    cf_edit: str = "shuffle",
    negative_only: bool = False,
    use_m_sys: bool = True,
    qformer_input_ids_do: Optional[torch.Tensor] = None,
    qformer_attn_mask_do: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Generate with Fox: both branches batched, fused per token.

    ``single_branch=True`` runs one branch with no fusion at all, sampling
    straight from ``z_obs``. That is the plain-nucleus-sampling baseline, and
    routing it through *this* function rather than ``model.generate()`` is
    deliberate: it guarantees the baseline and every Fox arm share one sampling
    implementation, so the only difference between them is the intervention.
    Unfair baselines are the most common silent error in this literature, and
    two different top-p implementations would be exactly that.

    Note that ``single_branch=True`` is NOT the same as ``mode="off"``. The
    latter keeps the dual pass and the fusion while disabling the intervention,
    which is the control that isolates the additive fusion ``z_obs + alpha *
    z_do`` -- and which the paper never ran. Both are needed and they answer
    different questions.

    ``fusion`` selects how the two branches combine, and the two options are
    not variants of one another:

    * ``"fox_additive"`` -- ``z_obs + lambda * z_do``, conflict-gated. Fox.
      Amplifies where the branches AGREE.
    * ``"contrastive"`` -- ``(1 + cd_alpha) * z_obs - cd_alpha * z_do``, the
      rule VCD, ICD and SID share. Amplifies where they DISAGREE.

    How the negative branch is built is then a separate axis, and the three
    compared baselines differ only along it:

    * ``pixel_values_do`` -- a different image. VCD noises it.
    * ``input_ids_do`` / ``attn_mask_do`` -- a different token sequence. ICD
      inserts a negative role description after the image marker.
    * ``sid`` -- the same image and the same prompt, read through CT2S: the
      100 vision keys the model attends to least are the only ones left
      visible from layer ``sid_agg_layer`` onward. SID perturbs nothing
      outside the model, which is why its negative branch costs one forward
      and no preprocessing.
    * ``cf_vision`` -- the same image, re-weighted per visual token by a
      shuffled CLIP attention map before the projector. CausalMM. The
      language model is untouched; only what row 1 reads as the image
      changes. See :func:`causalmm_vision`.

    When ``input_ids_do`` is given the two branches cannot be batched: their
    sequences differ in length and content, so position ids and the cache
    would have to be reconciled by padding. They are run as two passes with
    two caches instead, which is also what the released code does. Fox and
    VCD keep the batched path, where both rows share one token sequence.

    ``generate()`` cannot express this -- it would sample the two rows
    independently rather than fusing their logits -- so the loop is explicit.

    Args:
        mask_greedy: the released greedy path argmaxes the **unmasked** fused
            logits while its sampling path uses the beta-masked ones, so its
            Table 9 changes the decision rule as well as removing randomness.
            ``False`` reproduces that; ``True`` applies the mask under greedy
            too, which is the clean de-randomisation the paper should have run.
            Report both.
        collect_trace: record per-token ``d_t`` and ``lambda_t``, for the
            demo's conflict-trace panel.

        use_m_sys: ``True`` scores heads by ``m_sys * H_vis`` (Eq. 4, LLaVA).
            ``False`` scores by ``H_vis`` alone, which is what the release's
            InstructBLIP copy does. It is a different METHOD, not a switch:
            see docs/DEVIATIONS.md 3.16. Required for InstructBLIP, where the
            image precedes BOS so there are no system keys and ``m_sys`` is
            identically 0.

        qformer_input_ids_do, qformer_attn_mask_do: InstructBLIP only, and
            required there with ``input_ids_do`` (ICD): the negative branch's
            Q-Former reads the negative prompt too, as the release's
            ``blip2_vicuna_instruct.generate`` does with ``prompt_cd``.

    Returns ``{"token_ids", "text"?, "n_prompt_tokens", "n_gen_tokens",
    "trace"?}``.
    """
    from foxrepro.fox.kernel import contrastive_fuse, fuse, jsd

    if fusion not in ("fox_additive", "contrastive"):
        raise ValueError(
            f"fusion must be 'fox_additive' or 'contrastive', got {fusion!r}"
        )
    n_perturbations = sum((
        input_ids_do is not None, pixel_values_do is not None, bool(sid),
        bool(cf_vision),
    ))
    if n_perturbations > 1:
        # SID's own harness DOES stack two of these: `--use-vcd` leaves
        # --fast-v-attention-rank at 100, so its VCD row is VCD+CT2S
        # (vcd_sample.py:141, reached for any images_cd). That is a defect in
        # the harness, not a method, and a number from it would be
        # misattributed to whichever paper it was filed under.
        raise ValueError(
            f"{n_perturbations} negative-branch perturbations are active at "
            "once (of input_ids_do, pixel_values_do, sid/CT2S, cf_vision). "
            "Each compared method is exactly one of them; stacking any two "
            "is not a published method and the result belongs to neither"
        )
    if negative_only and not single_branch:
        raise ValueError(
            "negative_only runs the negative branch INSTEAD of the pair, so "
            "it needs single_branch=True"
        )
    if cf_vision and single_branch and not negative_only:
        raise ValueError(
            "cf_vision=True needs the negative branch; not single_branch. For "
            "the validation arm that runs the counterfactual alone, pass "
            "negative_only=True")
    if sid and single_branch and not negative_only:
        raise ValueError(
            "sid=True needs the negative branch; not single_branch. For the "
            "validation arm that runs CT2S alone, pass negative_only=True")
    if sid and sid_agg_layer < 1:
        raise ValueError(
            f"sid_agg_layer must be >= 1 (the ranking is read from the layer "
            f"below it), got {sid_agg_layer}"
        )
    #: ICD's branch has its own token sequence, so it needs its own pass.
    split_pass = input_ids_do is not None and not single_branch

    device = next(model.parameters()).device
    image_token_id = resolve_image_token_id(model)
    input_ids = inputs["input_ids"].to(device)
    attn_mask = inputs["attention_mask"].to(device)
    pixel_values = inputs["pixel_values"].to(device)
    side_inputs = {k: v.to(device) for k, v in inputs.items()
                   if k not in _HANDLED_INPUT_KEYS
                   and isinstance(v, torch.Tensor)}
    eos_ids = _eos_ids(model)

    img_start, img_end = locate_image_span(
        input_ids, image_token_id, expected_span_width(model))
    n_prompt = int(input_ids.shape[1])

    qformer_ids = qformer_mask = None
    if _is_instructblip(model):
        if sid or cf_vision:
            raise ValueError(
                "SID and CausalMM are not ported to InstructBLIP "
                "(docs/DEVIATIONS.md 3.23): SID's rank=100 exceeds the 32 "
                "Q-Former tokens and no InstructBLIP value is stated; "
                "CausalMM has no released InstructBLIP code. Only sampling, "
                "Fox, VCD and ICD run there"
            )
        qformer_ids = inputs["qformer_input_ids"].to(device)
        qformer_mask = inputs["qformer_attention_mask"].to(device)
        if input_ids_do is not None and (
                qformer_input_ids_do is None or qformer_attn_mask_do is None):
            raise ValueError(
                "ICD on InstructBLIP needs qformer_input_ids_do and "
                "qformer_attn_mask_do: the negative prompt must reach the "
                "Q-Former as well, or the negative branch is only half "
                "disturbed"
            )
    elif qformer_input_ids_do is not None or qformer_attn_mask_do is not None:
        raise ValueError("qformer_*_do apply to InstructBLIP only")
    if use_m_sys and img_start == 0 and not single_branch:
        # The image sits at key 0, so [0, img_start) is empty and m_sys is
        # identically 0: every head ties on the score and top-k becomes an
        # arbitrary index order. A run like that is plausible and wrong.
        raise ValueError(
            "use_m_sys=True with the image span starting at key 0: there are "
            "no system keys, m_sys == 0 for every head, and head selection "
            "would be a tie-break. Pass use_m_sys=False (the InstructBLIP "
            "scoring), or fix the span"
        )

    gen = None
    if seed is not None:
        # On the model's device, not CPU. The generator feeds both
        # torch.multinomial here and the uniform_() in the noise_control arm,
        # and both operate on device tensors -- a CPU generator raises
        # "Expected a 'cuda' device type for generator but found 'cpu'".
        gen = torch.Generator(device=device).manual_seed(seed)

    # Row 0 observational, row 1 interventional: identical token sequences, so
    # batching them is exact, and decode reads the weights once instead of
    # twice. The released code runs two sequential passes.
    n_rows = 1 if (single_branch or split_pass) else 2
    ids2 = input_ids.repeat(n_rows, 1)
    mask2 = attn_mask.repeat(n_rows, 1)
    if single_branch or split_pass:
        # split_pass runs one row per forward, so the image must not be
        # doubled here: ids2 has one row and the shapes have to agree.
        px2 = pixel_values
    elif pixel_values_do is not None:
        # VCD: row 0 sees the clean image, row 1 the corrupted one. Same
        # shape is what keeps the two rows on one image grid: Qwen3-VL's
        # flat patches and InternVL3's tile stack are both concatenated on
        # dim 0, and the side inputs (image_grid_thw) are repeated per row,
        # so a different patch/tile count would put row 1's features under
        # row 0's placeholders.
        if pixel_values_do.shape != pixel_values.shape:
            raise ValueError(
                f"pixel_values_do {tuple(pixel_values_do.shape)} must have "
                f"the shape of pixel_values {tuple(pixel_values.shape)}: "
                "both rows share input_ids and the image grid")
        px2= torch.cat([pixel_values, pixel_values_do.to(device)], dim=0)
    else:
        px2 = pixel_values.repeat(2, *([1] * (pixel_values.dim() - 1)))

    # One copy per batch row, in the order pixel_values was repeated, so row r
    # reads image r. For Qwen3-VL pixel_values is [n_patches, D] and
    # image_grid_thw is [n_images, 3]; both are image-major, hence dim 0.
    side2 = {k: v.repeat(n_rows, *([1] * (v.dim() - 1)))
             for k, v in side_inputs.items()}

    qf_ids2 = qf_mask2 = None
    if qformer_ids is not None:
        qf_ids2 = qformer_ids.repeat(n_rows, 1)
        qf_mask2 = qformer_mask.repeat(n_rows, 1)

    if split_pass:
        ids_do = input_ids_do.to(device)
        mask_do = (attn_mask_do if attn_mask_do is not None
                   else torch.ones_like(ids_do)).to(device)
        px_do = pixel_values
        qf_ids_do = qf_mask_do = None
        if qformer_input_ids_do is not None:
            qf_ids_do = qformer_input_ids_do.to(device)
            qf_mask_do = qformer_attn_mask_do.to(device)

    out_ids: List[int] = []
    trace: List[Dict[str, float]] = []
    sid_kept: List[int] = []
    cache = None
    cache_do = None

    # Populated by causalmm_vision; empty otherwise. Recorded so a run whose
    # counterfactual gain collapsed to ~0 (i.e. the negative branch is
    # reading a blanked image rather than a reshuffled one) is visible in the
    # record instead of only in the score.
    cf_stats: Dict[str, float] = {}
    # Which batch row carries the perturbation. Normally row 1, the negative
    # branch of the pair. Under negative_only there is no pair -- the
    # perturbed branch IS the run, so it is row 0 and nothing is subtracted
    # from it. That arm answers the premise all four contrastive methods
    # share and none of their papers reports: is the negative branch actually
    # a WORSE model?
    perturbed_row = 0 if negative_only else 1
    cf_ctx: Any = (
        causalmm_vision(model, rows=(perturbed_row,), edit=cf_edit,
                        generator=gen, stats=cf_stats)
        if cf_vision else contextlib.nullcontext()
    )

    with FOX.configured(
        enabled=not single_branch, mode=mode, gamma=gamma, ratio=ratio,
        logit_dtype=logit_dtype, softmax_dtype=softmax_dtype,
        use_m_sys=use_m_sys,
        img_start=img_start, img_end=img_end,
        branch_rows=(1,),
        eager_layers=eager_layers if eager_layers is not None else FOX.eager_layers,
        generator=gen,
        sid_enabled=sid, sid_agg_layer=sid_agg_layer, sid_rank=sid_rank,
        sid_select=sid_select, sid_generator=gen,
        sid_rows=(perturbed_row,) if sid else None,
        sid_keep=None,
        anchor=anchor,
        # One state per generation. Created even for the default so the
        # field is never stale from a previous sample; the default branch
        # in `intervene` ignores it.
        anchor_state=_AnchorState(generator=gen) if anchor != "y_prev" else None,
    ), cf_ctx:
        for step in range(max_new_tokens):
            FOX.reset_diagnostics()
            # The released code recomputes the keep-set from the current last
            # query at every forward, so it is per-step state, not per-prompt.
            # Clearing it here is what makes a missed read raise instead of
            # silently reusing the previous token's ranking.
            FOX.sid_keep = None
            if qf_ids2 is not None:
                out, cache = _instructblip_step(
                    model, step, ids2, mask2, px2, qf_ids2, qf_mask2, cache)
            elif step == 0:
                out = model(
                    input_ids=ids2, attention_mask=mask2, pixel_values=px2,
                    use_cache=True, **side2,
                )
                cache = out.past_key_values
            else:
                # cache_position is passed explicitly, as generate() does. It
                # is what Qwen3-VL's multimodal RoPE reads to apply the
                # per-sample rope_deltas; without it the model silently falls
                # back to delta 0 and every token after the first sees the
                # wrong position (the first still agrees, which hides it).
                # For LLaVA it equals what the model would derive from the
                # cache length, so nothing changes there.
                #
                # attention_mask is NOT passed to a multimodal-RoPE model on
                # a decode step. Recent transformers (5.16 - 5.24, verified)
                # derive the 3D positions there as
                # `attention_mask.cumsum(-1) - 1`, a tensor as long as the
                # WHOLE sequence, not as long as the one new token; the
                # rotary embedding then broadcasts the single query to P+1
                # rows and the layer fails with keys = P + (P+1) against a
                # mask of P+1 (419 = 209 + 210 in the r29 log). generate()
                # never reaches that branch because it passes position_ids.
                # Every row here is unpadded (all ones), so omitting the mask
                # drops no information: the positions then come from
                # arange(cache_length, ...) + rope_deltas and the causal mask
                # from cache_position. docs/DEVIATIONS.md 3.21.
                dec_kw: Dict[str, Any] = {}
                if not _uses_mrope(model):
                    dec_kw["attention_mask"] = mask2
                out = model(
                    input_ids=ids2[:, -1:],
                    past_key_values=cache, use_cache=True,
                    cache_position=torch.tensor(
                        [ids2.shape[1] - 1], device=device),
                    **dec_kw,
                )
                cache = out.past_key_values
            if sid:
                # Recorded per step because the ranking is recomputed per
                # step: a run whose keep count drifts from sid_rank has hit
                # the n_keys clamp and is not the configured method.
                sid_kept.append(
                    0 if FOX.sid_keep is None else int(FOX.sid_keep.numel()))
            z_obs = out.logits[0, -1].float().unsqueeze(0)

            if split_pass:
                # ICD: the negative branch has its own prompt, so its own
                # pass and its own cache. The intervention is OFF for it --
                # the perturbation IS the instruction, not an attention edit.
                if qf_ids_do is not None:
                    out_do, cache_do = _instructblip_step(
                        model, step, ids_do, mask_do, px_do, qf_ids_do,
                        qf_mask_do, cache_do)
                elif step == 0:
                    out_do = model(
                        input_ids=ids_do, attention_mask=mask_do,
                        pixel_values=px_do, use_cache=True,
                    )
                    cache_do = out_do.past_key_values
                else:
                    out_do = model(
                        input_ids=ids_do[:, -1:], attention_mask=mask_do,
                        past_key_values=cache_do, use_cache=True,
                    )
                    cache_do = out_do.past_key_values
                z_do = out_do.logits[0, -1].float().unsqueeze(0)

            if single_branch:
                # No second branch, no fusion: this IS the baseline. Sampling
                # goes through the same _sample_from as every Fox arm.
                d_t = torch.zeros(1, device=z_obs.device, dtype=torch.float64)
                lam = torch.zeros(1, device=z_obs.device)
                fused = masked = z_obs
                decision = z_obs
            else:
                if not split_pass:
                    z_do = out.logits[1, -1].float().unsqueeze(0)
                if fusion == "contrastive":
                    # VCD / ICD / SID. A fixed subtraction, no JSD gate, so
                    # d_t stays 0 and lambda records -cd_alpha -- the trace
                    # keeps one schema across every arm rather than growing a
                    # second shape that every consumer must branch on.
                    d_t = torch.zeros(1, device=z_obs.device,
                                      dtype=torch.float64)
                    lam = torch.full((1,), -float(cd_alpha),
                                     device=z_obs.device)
                    fused, masked = contrastive_fuse(
                        z_obs, z_do, cd_alpha=cd_alpha, cd_beta=cd_beta
                    )
                    decision = fused if (greedy and not mask_greedy) else masked
                else:
                    if mode == "off":
                        # The fusion still runs. This arm isolates the
                        # additive logit fusion from the intervention -- the
                        # control the paper never ran.
                        d_t = torch.zeros(1, device=z_obs.device,
                                          dtype=torch.float64)
                    else:
                        d_t = jsd(z_obs, z_do)
                    fused, masked, lam = fuse(
                        z_obs, z_do, d_t, alpha=alpha, tau_js=tau_js,
                        beta=beta, strategy=fuse_strategy,
                    )
                    decision = fused if (greedy and not mask_greedy) else masked
            nxt = _sample_from(
                decision[0], top_p=top_p, temperature=temperature,
                greedy=greedy, generator=gen,
            )
            tok = int(nxt.item())
            out_ids.append(tok)
            if collect_trace:
                trace.append({
                    "step": step,
                    "d_t": float(d_t[0].item()),
                    "lambda_t": float(lam[0].item()),
                    "diverged": bool(int(fused[0].argmax()) != int(z_obs[0].argmax())),
                })
            if tok in eos_ids:
                break

            nxt2 = nxt.view(1, 1).repeat(n_rows, 1).to(device)
            ids2 = torch.cat([ids2, nxt2], dim=1)
            mask2 = torch.cat([mask2, mask2.new_ones(n_rows, 1)], dim=1)
            if split_pass:
                # The negative branch generates the SAME token: both branches
                # must condition on the text actually emitted, or the contrast
                # after step 1 is between two different continuations rather
                # than between two readings of one.
                ids_do = torch.cat([ids_do, nxt.view(1, 1).to(device)], dim=1)
                mask_do = torch.cat([mask_do, mask_do.new_ones(1, 1)], dim=1)

    result: Dict[str, Any] = {
        "token_ids": out_ids,
        "n_prompt_tokens": n_prompt,
        "n_gen_tokens": len(out_ids),
        "image_span": (img_start, img_end),
    }
    if collect_trace:
        result["trace"] = trace
    if sid:
        result["sid_n_kept"] = sid_kept
    if cf_stats:
        result.update(cf_stats)
    return result
