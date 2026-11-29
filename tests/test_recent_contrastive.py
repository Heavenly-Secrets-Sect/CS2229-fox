"""VCD and SID on Qwen3-VL and InternVL3 (docs/DEVIATIONS.md 3.27), tiny real models.

Same fixtures as ``test_recent_backbones``: genuine HF model classes built from
config, no download, no GPU. The methods are run through ``generate`` end to
end, and the evidence is read off what the MODEL received, not off what the
method says it sent:

* VCD: the prefill's ``pixel_values`` is ``[clean ; noised]`` on dim 0, the two
  rows have identical ``input_ids`` and image grid, and the second half equals
  an independent ``add_diffusion_noise`` call with the per-sample seed.
* SID: the additive mask the attention kernel is handed from layer
  ``agg_layer`` on hides every image key from the last query on row 1 except
  the ``rank`` this test finds itself, from layer 1's own q/k, as the LEAST
  attended.

CANNOT establish anything about the real checkpoints: their processors' real
tensors, 196 / 256-per-tile image widths, real mrope or tiling behaviour,
memory on 2 x T4, or any benchmark number.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

try:
    import torch
    import transformers.integrations.sdpa_attention as _sdpa
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("torch / transformers are not installed") from None

import foxrepro.fox.attention as A  # noqa: E402
import foxrepro.fox.kernel as K  # noqa: E402
from foxrepro.bench.generate import GenConfig, get_method  # noqa: E402
from foxrepro.data.loaders import Sample  # noqa: E402

try:
    from tests.test_recent_backbones import (  # noqa: E402
        IMG, _FakeProcessor, internvl_inputs, qwen_inputs, tiny_internvl3,
        tiny_qwen3vl,
    )
except unittest.SkipTest:  # pragma: no cover
    raise

AGG = 2
# (method tag, tiny model, inputs builder, args of a big-enough image)
BACKBONES = (
    ("qwen3vl", tiny_qwen3vl, qwen_inputs, (8, 8)),        # 16 image tokens
    ("internvl3", tiny_internvl3, internvl_inputs, (20,)),  # 20 image tokens
)


def _cfg(name: str, **over: Any) -> GenConfig:
    base: Dict[str, Any] = dict(
        method=name, benchmark="pope", split="adversarial", seed=1,
        dtype="fp32", model_id="x", prompt_template_id="pope_v0_raw",
        max_new_tokens=3, system_prompt_id="none")
    base.update(over)
    return GenConfig(**base)


class _Harness(unittest.TestCase):
    def setUp(self) -> None:
        import foxrepro.bench.methods as M
        self.M = M
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        img = Path(td.name) / "COCO_val2014_000000000042.jpg"
        img.write_bytes(b"x")
        self.sample = Sample(
            sample_id="pope/adversarial/q0000001", image_id=42,
            image_path=img, benchmark="pope", split="adversarial",
            question="Is there a dog in the image?", label="no", extra={})
        A.register()
        orig_enc = M._LlavaMethod._encode
        M._LlavaMethod._encode = (  # type: ignore[assignment]
            lambda s, sample, text: s.processor(images=None, text=text))
        self.addCleanup(lambda: setattr(M._LlavaMethod, "_encode", orig_enc))

    def build(self, name: str, model, make_inputs, sizes=None, **over: Any):
        orig = A.load_llava
        A.load_llava = lambda *a, **k: (  # type: ignore[assignment]
            model, _FakeProcessor(make_inputs, sizes=sizes))
        self.addCleanup(lambda: setattr(A, "load_llava", orig))
        base: Dict[str, Any] = dict(
            method=name, benchmark="pope", split="adversarial", seed=42,
            dtype="fp32", model_id="fake/" + name, allow_cpu=True,
            prompt_template_id="pope_v0_raw", max_new_tokens=3,
            system_prompt_id="none")
        base.update(over)
        m = get_method(name)(GenConfig(**base))
        m.load()
        return m


class _ForwardSpy:
    """What the model's forward actually received, and returned."""

    def __init__(self, model) -> None:
        self.prefill: Dict[str, Any] = {}
        self.logits: List[torch.Tensor] = []
        inner, outer = model.model.forward, model.forward

        def inner_spy(*a: Any, **kw: Any):
            if kw.get("pixel_values") is not None:
                self.prefill = {
                    "px": kw["pixel_values"].clone(),
                    "ids": kw["input_ids"].clone(),
                    "grid": (None if kw.get("image_grid_thw") is None
                             else kw["image_grid_thw"].clone())}
            return inner(*a, **kw)

        def outer_spy(*a: Any, **kw: Any):
            out = outer(*a, **kw)
            self.logits.append(out.logits.detach().clone())
            return out
        model.model.forward = inner_spy   # type: ignore[method-assign]
        model.forward = outer_spy         # type: ignore[method-assign]


# --------------------------------------------------------------------------- #
# VCD
# --------------------------------------------------------------------------- #
class TestVCD(_Harness):
    def _vcd(self, tag, mk, inp, spec, **kw):
        model = mk()
        spy = _ForwardSpy(model)
        m = self.build(f"vcd_{tag}", model, lambda *a: inp(*spec), **kw)
        return m, spy, m.generate(self.sample, self.sample.question)

    def test_two_rows_same_ids_same_grid_noised_pixels(self) -> None:
        from foxrepro.bench.methods import sample_seed
        for tag, mk, inp, spec in BACKBONES:
            with self.subTest(backbone=tag):
                m, spy, out = self._vcd(tag, mk, inp, spec)
                clean = inp(*spec)["pixel_values"]
                n = clean.shape[0]
                px = spy.prefill["px"]
                self.assertEqual(px.shape[0], 2 * n)
                self.assertEqual(px.shape[1:], clean.shape[1:])
                self.assertTrue(torch.equal(px[:n], clean))
                self.assertFalse(torch.equal(px[n:], clean),
                                 "the negative branch saw the clean image")
                gen = torch.Generator().manual_seed(
                    sample_seed(42, self.sample.sample_id))
                want = K.add_diffusion_noise(clean, 500, generator=gen)
                self.assertTrue(torch.equal(px[n:], want))
                ids = spy.prefill["ids"]
                self.assertEqual(ids.shape[0], 2)
                self.assertTrue(torch.equal(ids[0], ids[1]))
                grid = spy.prefill["grid"]
                if grid is not None:
                    self.assertEqual(grid.shape[0], 2)
                    self.assertTrue(torch.equal(grid[0], grid[1]))
                self.assertEqual(out.extra["variant"], f"vcd_{tag}")
                self.assertEqual(out.extra["noise_step"], 500)
                self.assertEqual(out.extra["cd_alpha"], 1.0)
                self.assertEqual(out.extra["cd_beta"], 0.1)

    def test_the_rows_really_produce_different_logits(self) -> None:
        for tag, mk, inp, spec in BACKBONES:
            with self.subTest(backbone=tag):
                _, spy, _ = self._vcd(tag, mk, inp, spec)
                pre = spy.logits[0]
                self.assertEqual(pre.shape[0], 2)
                self.assertFalse(torch.allclose(pre[0, -1], pre[1, -1],
                                                atol=1e-5))

    def test_a_negative_branch_equal_to_the_clean_one_is_caught(self) -> None:
        """The mutant: noise replaced by the identity. Both assertions of the
        tests above must then see the difference they look for vanish."""
        orig = K.add_diffusion_noise
        K.add_diffusion_noise = (  # type: ignore[assignment]
            lambda x, step=500, generator=None: x.clone())
        self.addCleanup(lambda: setattr(K, "add_diffusion_noise", orig))
        for tag, mk, inp, spec in BACKBONES:
            with self.subTest(backbone=tag):
                _, spy, _ = self._vcd(tag, mk, inp, spec)
                px = spy.prefill["px"]
                n = px.shape[0] // 2
                self.assertTrue(torch.equal(px[:n], px[n:]))
                pre = spy.logits[0]
                self.assertTrue(torch.allclose(pre[0, -1], pre[1, -1],
                                               atol=1e-5))

    def test_noise_keeps_shape_and_dtype_of_the_patch_tensor(self) -> None:
        # Qwen3-VL: flat [n_patches, 1536]. The patchifier only reshapes the
        # normalised pixels, so noising the patches is noising the image.
        for tag, mk, inp, spec in BACKBONES:
            with self.subTest(backbone=tag):
                model = mk()
                m = self.build(f"vcd_{tag}", model, lambda *a: inp(*spec))
                for dtype in (torch.float32, torch.float16):
                    px = inp(*spec)["pixel_values"].to(dtype)
                    neg = m._negative({"pixel_values": px}, self.sample, "",
                                      torch.Generator().manual_seed(1))
                    got = neg["pixel_values_do"]
                    self.assertEqual(got.shape, px.shape)
                    self.assertEqual(got.dtype, px.dtype)

    def test_shape_mismatch_between_the_two_images_is_refused(self) -> None:
        model = tiny_qwen3vl()
        inputs = qwen_inputs()
        with self.assertRaisesRegex(ValueError, "pixel_values_do"):
            A.fox_generate(model, dict(inputs), single_branch=False,
                           fusion="contrastive", mode="off",
                           pixel_values_do=inputs["pixel_values"][:-1],
                           max_new_tokens=1, seed=1)

    def test_llava_only_arguments_are_refused(self) -> None:
        for tag, mk, inp, spec in BACKBONES:
            name = f"vcd_{tag}"
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    get_method(name)(_cfg(name, system_prompt_id="llava_v1"))
                with self.assertRaises(ValueError):
                    get_method(name)(_cfg(name, extra={"noise_step": 250}))


# --------------------------------------------------------------------------- #
# SID
# --------------------------------------------------------------------------- #
class _MaskSpy:
    """Records, per text layer, what reaches the SDPA kernel on a 2-row forward."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def __enter__(self):
        self._real = _sdpa.sdpa_attention_forward
        spy = self

        def wrapped(module, q, k, v, attention_mask, **kw):  # noqa: ANN001
            if q.shape[0] == 2:
                spy.calls.append({
                    "layer": module.layer_idx, "q_len": q.shape[2],
                    "mask": (None if attention_mask is None
                             else attention_mask.clone()),
                    "q": q.clone(), "k": k.clone(),
                    "groups": module.num_key_value_groups,
                    "scaling": kw.get("scaling")})
            return spy._real(module, q, k, v, attention_mask, **kw)
        _sdpa.sdpa_attention_forward = wrapped
        return self

    def __exit__(self, *exc: Any) -> None:
        _sdpa.sdpa_attention_forward = self._real

    def at(self, layer: int, prefill: bool) -> Dict[str, Any]:
        got = [c for c in self.calls if c["layer"] == layer
               and (c["q_len"] > 1) == prefill]
        assert got, f"layer {layer} never ran ({'prefill' if prefill else 'decode'})"
        return got[0]


def _least_and_most(call: Dict[str, Any], start: int, end: int, rank: int,
                    row: int):
    """The ranking CT2S must produce, recomputed from layer 1's own q and k
    with plain torch and none of the project's helpers."""
    k = call["k"]
    if call["groups"] > 1:
        b, h, s, d = k.shape
        k = k[:, :, None].expand(b, h, call["groups"], s, d).reshape(
            b, h * call["groups"], s, d)
    logits = (call["q"][row, :, -1:, :] @ k[row].transpose(-1, -2)
              ) * call["scaling"]                       # [H, 1, K]; last query sees all
    attn = torch.softmax(logits, dim=-1).mean(dim=0)[0]  # over heads
    img = attn[start:end + 1]
    order = torch.argsort(img)
    least = sorted((order[:rank] + start).tolist())
    most = sorted((order[-rank:] + start).tolist())
    return least, most


class TestSID(_Harness):
    def _sid(self, tag, mk, inp, spec, control=None, sizes=None):
        model = mk()
        m = self.build(f"sid_{tag}", model, lambda *a: inp(*spec),
                       sizes=sizes, control=control)
        with _MaskSpy() as spy:
            out = m.generate(self.sample, self.sample.question)
        return m, spy, out

    @staticmethod
    def _visible_img_keys(mask, row, start, end):
        last = mask[row, 0, -1, :]
        return [i for i in range(start, end + 1) if float(last[i]) == 0.0]

    def _span(self, inp, spec):
        ids = inp(*spec)["input_ids"]
        return A.locate_image_span(ids, IMG, None)

    def test_scaled_rank_values(self) -> None:
        from foxrepro.bench.methods import scaled_sid_rank
        self.assertEqual(scaled_sid_rank(576), 100)
        self.assertEqual(scaled_sid_rank(196), 34)
        self.assertEqual(scaled_sid_rank(256), 44)
        self.assertEqual(scaled_sid_rank(1), 1)
        self.assertEqual(scaled_sid_rank(0), 1)

    def test_branch_two_keeps_exactly_the_least_attended_keys(self) -> None:
        from foxrepro.bench.methods import scaled_sid_rank
        for tag, mk, inp, spec in BACKBONES:
            with self.subTest(backbone=tag):
                start, end = self._span(inp, spec)
                n_img = end - start + 1
                rank = scaled_sid_rank(n_img)
                self.assertTrue(2 <= rank < n_img, "toy must be informative")
                _, spy, out = self._sid(tag, mk, inp, spec)
                least, most = _least_and_most(
                    spy.at(AGG - 1, True), start, end, rank, row=1)
                self.assertTrue(set(least).isdisjoint(most),
                                "precondition: least != most, or the test "
                                "cannot tell the two apart")
                for layer in range(AGG, 4):
                    m = spy.at(layer, True)["mask"]
                    self.assertEqual(
                        self._visible_img_keys(m, 1, start, end), least,
                        f"layer {layer}: branch 2 does not keep the LEAST "
                        "attended keys")
                    # the observational row sees the whole image
                    self.assertEqual(
                        self._visible_img_keys(m, 0, start, end),
                        list(range(start, end + 1)))
                # below agg_layer nothing is hidden on either row
                m1 = spy.at(AGG - 1, True)["mask"]
                for row in (0, 1):
                    self.assertEqual(
                        self._visible_img_keys(m1, row, start, end),
                        list(range(start, end + 1)))
                # decode steps recompute and keep the same count
                d = spy.at(AGG, False)["mask"]
                self.assertEqual(len(self._visible_img_keys(d, 1, start, end)),
                                 rank)
                self.assertEqual(len(self._visible_img_keys(d, 0, start, end)),
                                 n_img)
                self.assertEqual(out.extra["sid_n_kept_min"], rank)
                self.assertEqual(out.extra["sid_n_kept_max"], rank)

    def test_keeping_the_most_attended_is_distinguishable(self) -> None:
        """The mutant the test above exists to catch: same plumbing, wrong end
        of the ranking (FastV's largest=True). Here it is the declared
        sid_keep_most control, and the least-attended assertion must fail."""
        for tag, mk, inp, spec in BACKBONES:
            with self.subTest(backbone=tag):
                start, end = self._span(inp, spec)
                _, spy, out = self._sid(tag, mk, inp, spec,
                                        control="sid_keep_most")
                rank = out.extra["sid_rank"]
                least, most = _least_and_most(
                    spy.at(AGG - 1, True), start, end, rank, row=1)
                vis = self._visible_img_keys(
                    spy.at(AGG, True)["mask"], 1, start, end)
                self.assertEqual(vis, most)
                self.assertNotEqual(vis, least)

    def test_rank_is_per_sample_and_recorded(self) -> None:
        from foxrepro.bench.methods import scaled_sid_rank
        model = tiny_qwen3vl()
        m = self.build("sid_qwen3vl", model, lambda *a: qwen_inputs(*a),
                       sizes=[(8, 8), (4, 8)])
        d = m.describe()["resolved_hyperparameters"]
        self.assertEqual(d["sid_rank"], "per sample")
        self.assertEqual(d["sid_agg_layer"], 2)
        self.assertEqual(d["cd_alpha"], 0.5)
        self.assertEqual(d["cd_beta"], 0.1)
        o1 = m.generate(self.sample, self.sample.question)
        o2 = m.generate(self.sample, self.sample.question)
        self.assertEqual(o1.extra["sid_n_image_tokens"], 16)
        self.assertEqual(o1.extra["sid_rank"], scaled_sid_rank(16))
        self.assertEqual(o2.extra["sid_n_image_tokens"], 8)
        self.assertEqual(o2.extra["sid_rank"], scaled_sid_rank(8))
        self.assertEqual(o2.extra["sid_n_kept_max"], scaled_sid_rank(8))
        self.assertIn("100/576", o1.extra["sid_rank_rule"])
        self.assertEqual(o1.extra["variant"], "sid_qwen3vl")

    def test_the_second_branch_is_the_same_image_and_prompt(self) -> None:
        for tag, mk, inp, spec in BACKBONES:
            with self.subTest(backbone=tag):
                model = mk()
                fwd = _ForwardSpy(model)
                m = self.build(f"sid_{tag}", model, lambda *a: inp(*spec))
                m.generate(self.sample, self.sample.question)
                clean = inp(*spec)["pixel_values"]
                n = clean.shape[0]
                self.assertTrue(torch.equal(fwd.prefill["px"][:n], clean))
                self.assertTrue(torch.equal(fwd.prefill["px"][n:], clean))
                ids = fwd.prefill["ids"]
                self.assertTrue(torch.equal(ids[0], ids[1]))

    def test_sid_rank_cannot_be_overridden(self) -> None:
        for tag in ("qwen3vl", "internvl3"):
            name = f"sid_{tag}"
            with self.subTest(name=name), self.assertRaises(ValueError):
                get_method(name)(_cfg(name, extra={"sid_rank": 100}))
            with self.subTest(name=name, what="llava prompt"), \
                    self.assertRaises(ValueError):
                get_method(name)(_cfg(name, system_prompt_id="llava_v1"))

    def test_wrong_checkpoint_is_refused_at_load(self) -> None:
        with self.assertRaisesRegex(ValueError, "qwen3_vl"):
            self.build("sid_qwen3vl", tiny_internvl3(), internvl_inputs)
        with self.assertRaisesRegex(ValueError, "internvl"):
            self.build("vcd_internvl3", tiny_qwen3vl(), qwen_inputs)


# --------------------------------------------------------------------------- #
# identity, classification, memory guard
# --------------------------------------------------------------------------- #
class TestNamesAndPlan(unittest.TestCase):
    NAMES = ("vcd_qwen3vl", "sid_qwen3vl", "vcd_internvl3", "sid_internvl3")

    def test_registered_distinct_and_classified(self) -> None:
        from foxrepro.bench import generate as G
        from foxrepro.bench import plan as P
        for n in self.NAMES:
            with self.subTest(name=n):
                self.assertIn(n, G._GPU_METHODS)
                self.assertEqual(get_method(n).name, n)
                self.assertNotIn(n, ("vcd", "sid"))
                self.assertIn(n, P.DUAL_BRANCH)
                self.assertIn(n, P.RECENT_BACKBONE_METHODS)
                self.assertNotIn(n, P.FOX_METHODS)   # no --mode: no head edit
        # Jobs exist since r45 (the VCD and SID rows of Table 10), and only under these targets.
        used = {(j.method, j.target) for j in P.PLAN if j.method in self.NAMES}
        self.assertTrue(used)
        self.assertEqual({t for _, t in used}, {"table10_contrastive", "table10_qwen3vl_oneword"})

    def test_cost_is_the_dual_branch_twins_factor_on_a_dual_branch_job(self) -> None:
        from foxrepro.bench import plan as P
        for n, mid in (("vcd_qwen3vl", P.QWEN3VL_MODEL_ID),
                       ("sid_internvl3", P.INTERNVL3_MODEL_ID)):
            j = P.Job("t", n, "pope", "adversarial", model_id=mid,
                      system_prompt_id="none")
            self.assertEqual(j.branches, "dual")
            llava = P.Job("t", "vcd", "pope", "adversarial")
            # No measurement of these arms exists: they are priced as Fox's two-row twin.
            self.assertAlmostEqual(
                j.est_seconds(),
                llava.est_seconds() * P.RECENT_BACKBONE_METHOD_COST_FACTOR[(n, "pope")])
            fox_twin = P.RECENT_BACKBONE_METHOD_COST_FACTOR[(n.replace(n.split("_")[0], "fox"), "pope")]
            self.assertEqual(P.RECENT_BACKBONE_METHOD_COST_FACTOR[(n, "pope")], fox_twin)
            self.assertNotIn("--mode ", j.command())

    def test_run_files_differ_by_method_and_backbone(self) -> None:
        from foxrepro.bench import plan as P
        keys = set()
        for n, mid in (("vcd_qwen3vl", P.QWEN3VL_MODEL_ID),
                       ("sid_qwen3vl", P.QWEN3VL_MODEL_ID),
                       ("vcd_internvl3", P.INTERNVL3_MODEL_ID),
                       ("sid_internvl3", P.INTERNVL3_MODEL_ID),
                       ("fox_qwen3vl", P.QWEN3VL_MODEL_ID),
                       ("sampling_qwen3vl", P.QWEN3VL_MODEL_ID)):
            keys.add(P.Job("t", n, "pope", "adversarial", model_id=mid,
                           system_prompt_id="none").run_key().filename())
        self.assertEqual(len(keys), 6)

    def test_the_decode_entry_point_keeps_inference_mode(self) -> None:
        # r24-r26 OOMs: a lost decorator keeps autograd buffers for 3.3k-token
        # InternVL3 prompts. Nothing here adds an entry point, but the
        # fox_generate body was touched (the pixel_values_do shape guard).
        import inspect
        self.assertTrue(hasattr(A.fox_generate, "__wrapped__"))
        src = inspect.getsource(A).splitlines()
        i = next(n for n, l in enumerate(src) if l.startswith("def fox_generate("))
        self.assertEqual(src[i - 1].strip(), "@torch.inference_mode()")


if __name__ == "__main__":
    unittest.main()
