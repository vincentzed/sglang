"""Unit tests for Mistral Large 4 DP attention (SSMax head sharding & DSpark draft)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import sglang.srt.layers.linear as linear_mod
import sglang.srt.model_loader.weight_utils as weight_utils_mod
import sglang.srt.models.dspark as dspark_mod
import sglang.srt.models.dspark_mla as dspark_mla_mod
from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models.dflash import DFlashDraftModel
from sglang.srt.models.dspark import RNNHead
from sglang.srt.models.dspark_mla import (
    MLADSparkModel,
    MistralDSparkMLADraftModel,
    MistralLarge4DSparkModel,
)
from sglang.srt.models.mistral_large_4 import MistralLarge4AttentionMLA
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _stub_rmsnorm() -> RMSNorm:
    norm = object.__new__(RMSNorm)
    nn.Module.__init__(norm)
    return norm


class _FakeColParallelLinear(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.args = args
        self.kwargs = kwargs


class TestMistralLarge4DPAttention(CustomTestCase):
    def test_sharded_head_param_uses_attn_tp_group(self):
        full_weights = torch.arange(32, dtype=torch.float32)
        cases = [
            # Full DP attention (TP4, DP4 -> attn_tp_size=1, attn_tp_rank=0)
            (
                SimpleNamespace(
                    attn_tp_group=None,
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    tp_size=4,
                    tp_rank=2,
                ),
                32,
                full_weights,
            ),
            # Hybrid DP+TP (TP4, DP2 -> attn_tp_size=2, attn_tp_rank=1)
            (
                SimpleNamespace(
                    attn_tp_group=None,
                    attn_tp_size=2,
                    attn_tp_rank=1,
                    tp_size=4,
                    tp_rank=3,
                ),
                16,
                full_weights[16:32],
            ),
        ]
        for parallel, num_local_heads, expected in cases:
            for on_cpu in (False, True):
                with (
                    self.subTest(
                        attn_tp_size=parallel.attn_tp_size,
                        attn_tp_rank=parallel.attn_tp_rank,
                        is_cpu=on_cpu,
                    ),
                    patch.object(linear_mod, "get_parallel", return_value=parallel),
                    patch.object(weight_utils_mod, "is_cpu", return_value=on_cpu),
                ):
                    attn = SimpleNamespace(num_local_heads=num_local_heads)
                    param = MistralLarge4AttentionMLA._sharded_head_param(attn)
                    param.weight_loader(param, full_weights)
                    self.assertTrue(torch.equal(param.data, expected))

    def _build_draft_model(
        self,
        *,
        parallel: SimpleNamespace,
        dp_attention_enabled: bool,
        ar_fusion_backend: str | None = "auto",
    ) -> MistralLarge4DSparkModel:
        config = SimpleNamespace(
            hidden_size=64,
            dspark_draft_input="position_specific",
            dspark_block_size=4,
            softmax_tanh_gating=30.0,
        )
        exec_cfg = SimpleNamespace(
            comm=SimpleNamespace(flashinfer_allreduce_fusion_backend=ar_fusion_backend)
        )

        def _fake_parent_init(self_model, cfg, quant_config=None, prefix=""):
            nn.Module.__init__(self_model)
            self_model.config = cfg
            self_model.num_context_features = 2
            self_model.fc = nn.Linear(
                2 * int(cfg.hidden_size), int(cfg.hidden_size), bias=False
            )
            self_model.norm = _stub_rmsnorm()
            layer = SimpleNamespace(
                attention_conv=None,
                mlp_conv=None,
                post_self_attn_layernorm=None,
                post_feedforward_layernorm=None,
                input_layernorm=_stub_rmsnorm(),
                post_attention_layernorm=_stub_rmsnorm(),
                self_attn=SimpleNamespace(
                    rotary_emb=None,
                    o_proj=SimpleNamespace(
                        use_decode_attn_tp=False, reduce_results=True
                    ),
                ),
                mlp=SimpleNamespace(
                    down_proj=SimpleNamespace(
                        use_decode_attn_tp=False, reduce_results=True
                    ),
                ),
            )
            self_model.layers = [layer]

        with (
            patch.object(MLADSparkModel, "__init__", _fake_parent_init),
            patch.object(dspark_mla_mod, "get_parallel", return_value=parallel),
            patch.object(dspark_mla_mod, "get_exec", return_value=exec_cfg),
            patch.object(
                dspark_mla_mod,
                "is_dp_attention_enabled",
                return_value=dp_attention_enabled,
            ),
            patch.object(dspark_mla_mod, "_plain_yarn_rope", return_value=object()),
            patch.object(
                dspark_mla_mod, "ColumnParallelLinear", _FakeColParallelLinear
            ),
            patch.object(
                dspark_mla_mod,
                "MultimemAllGatherer",
                lambda **kwargs: SimpleNamespace(**kwargs),
            ),
            patch.object(
                dspark_mla_mod, "recommended_max_tokens", return_value=512
            ),
        ):
            return MistralLarge4DSparkModel(config)

    def test_dspark_disables_fc_gatherer_and_ar_fusion_under_hybrid_dp_draft_context(
        self,
    ):
        # Inside draft_tp_context for TP4/DP2 (attn_tp=2), patch_tensor_parallel_group
        # sets attn_dp_size=1 (so parallel.attn_dp_enabled is False) and tp_size=2,
        # while is_dp_attention_enabled() remains True.
        draft_ctx_parallel = SimpleNamespace(
            attn_dp_enabled=False,
            attn_cp_size=1,
            tp_size=2,
            attn_tp_size=2,
        )
        model = self._build_draft_model(
            parallel=draft_ctx_parallel,
            dp_attention_enabled=True,
            ar_fusion_backend="auto",
        )
        self.assertIsNone(model._fc_gatherer)
        self.assertIsInstance(model.fc, nn.Linear)
        self.assertFalse(model._use_fused_allreduce_norm)
        self.assertTrue(model.layers[0].self_attn.o_proj.reduce_results)
        self.assertTrue(model.layers[0].mlp.down_proj.reduce_results)

    def test_dspark_keeps_fc_gatherer_and_ar_fusion_without_dp_attention(self):
        plain_tp2_parallel = SimpleNamespace(
            attn_dp_enabled=False,
            attn_cp_size=1,
            tp_size=2,
            attn_tp_size=2,
        )
        model = self._build_draft_model(
            parallel=plain_tp2_parallel,
            dp_attention_enabled=False,
            ar_fusion_backend="auto",
        )
        self.assertIsNotNone(model._fc_gatherer)
        self.assertIsInstance(model.fc, _FakeColParallelLinear)
        self.assertTrue(model._use_fused_allreduce_norm)
        self.assertFalse(model.layers[0].self_attn.o_proj.reduce_results)
        self.assertFalse(model.layers[0].mlp.down_proj.reduce_results)

    def test_mla_dspark_draft_never_splits_plain_fc_by_tp_columns(self):
        self.assertFalse(MistralDSparkMLADraftModel.supports_fc_tp_split)
        self.assertFalse(MistralLarge4DSparkModel.supports_fc_tp_split)
        stub = SimpleNamespace(
            config=SimpleNamespace(hidden_size=64),
            supports_fc_tp_split=MistralDSparkMLADraftModel.supports_fc_tp_split,
            quantizable=False,
        )
        parallel = SimpleNamespace(
            tp_size=2, tp_rank=0, attn_dp_enabled=False, attn_cp_size=1
        )
        with (
            patch.dict(os.environ, {"SGLANG_OPT_DFLASH_TP_AUX_FC": "1"}),
            patch("sglang.srt.models.dflash.get_parallel", return_value=parallel),
        ):
            self.assertIsNone(DFlashDraftModel._resolve_fc_tp_columns(stub))

    def test_dspark_fc_tp_split_disabled_when_dp_cp_tp1_or_indivisible(self):
        cases = [
            (
                "attn_dp_enabled",
                SimpleNamespace(
                    attn_dp_enabled=True, attn_cp_size=1, tp_size=4, attn_tp_size=1
                ),
            ),
            (
                "attn_cp_gt_1",
                SimpleNamespace(
                    attn_dp_enabled=False, attn_cp_size=2, tp_size=4, attn_tp_size=4
                ),
            ),
            (
                "tp_size_1",
                SimpleNamespace(
                    attn_dp_enabled=False, attn_cp_size=1, tp_size=1, attn_tp_size=1
                ),
            ),
            (
                "hidden_not_divisible_by_tp",
                SimpleNamespace(
                    attn_dp_enabled=False, attn_cp_size=1, tp_size=3, attn_tp_size=3
                ),
            ),
        ]
        for label, parallel in cases:
            with self.subTest(case=label):
                model = self._build_draft_model(
                    parallel=parallel,
                    dp_attention_enabled=False,
                    ar_fusion_backend="auto",
                )
                self.assertIsNone(model._fc_gatherer)
                self.assertIsInstance(model.fc, nn.Linear)

    def test_dspark_attach_shared_modules_vocab_sharded_logits_gating(self):
        def _make_model():
            model = self._build_draft_model(
                parallel=SimpleNamespace(
                    attn_dp_enabled=False, attn_cp_size=1, tp_size=1, attn_tp_size=1
                ),
                dp_attention_enabled=False,
                ar_fusion_backend=None,
            )
            model.is_nemotron_35_draft = False
            model.logits_mup_width_multiplier = None
            model._base_logits_gatherer = None
            mh = object.__new__(RNNHead)
            nn.Module.__init__(mh)
            mh.vocab_shard = None
            shard_calls = []
            mh.configure_tp_shard = lambda **kwargs: shard_calls.append(kwargs)
            model.markov_head = mh
            return model, shard_calls

        embed = SimpleNamespace(weight=torch.zeros(4, 64, dtype=torch.bfloat16))

        # 1) TP>1 + W2 TP shard enabled: shards RNNHead on lm_head, no base-logits gatherer.
        model, shard_calls = _make_model()
        lm_head = SimpleNamespace(tp_size=4, use_attn_tp_group=False, org_vocab_size=32)
        with (
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
            envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.override(False),
            patch.object(
                dspark_mod,
                "MultimemAllGatherer",
                lambda **kwargs: SimpleNamespace(**kwargs),
            ),
            patch.object(dspark_mod, "recommended_max_tokens", return_value=256),
        ):
            model.attach_shared_modules(embed_tokens=embed, lm_head=lm_head)
        self.assertEqual(len(shard_calls), 1)
        self.assertIs(shard_calls[0]["lm_head"], lm_head)
        self.assertIsNone(model._base_logits_gatherer)
        self.assertEqual(model.mask_embedding.dtype, torch.bfloat16)

        # Vocab-sharded compute_base_logits returns local softcapped shard without gather.
        model.markov_head.vocab_shard = (0, 8)
        local_raw = torch.randn(2, 8, dtype=torch.float32) * 10
        with (
            patch.object(
                dspark_mod, "project_through_lm_head", return_value=local_raw
            ),
            patch.object(
                dspark_mod,
                "gather_and_crop_vocab",
                side_effect=AssertionError("must not gather when vocab_shard is set"),
            ),
        ):
            base_logits, conf = model.compute_base_logits(torch.zeros(2, 64))
        torch.testing.assert_close(
            base_logits, torch.tanh(local_raw / 30.0) * 30.0, rtol=0, atol=0
        )
        self.assertEqual(conf.shape, (2, 64))

        # 2) TP>1 + W2 TP shard off + regular TP lm_head: allocates _base_logits_gatherer.
        model, shard_calls = _make_model()
        with (
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(False),
            patch.object(
                dspark_mod,
                "MultimemAllGatherer",
                lambda **kwargs: SimpleNamespace(**kwargs),
            ),
            patch.object(dspark_mod, "recommended_max_tokens", return_value=256),
        ):
            model.attach_shared_modules(embed_tokens=embed, lm_head=lm_head)
        self.assertEqual(shard_calls, [])
        self.assertIsNotNone(model._base_logits_gatherer)

        # 3) TP>1 + W2 TP shard off + DP-attn lm_head (use_attn_tp_group=True): no gatherer.
        model, shard_calls = _make_model()
        dp_lm_head = SimpleNamespace(
            tp_size=4, use_attn_tp_group=True, org_vocab_size=32
        )
        with (
            envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(False),
            patch.object(
                dspark_mod,
                "MultimemAllGatherer",
                lambda **kwargs: SimpleNamespace(**kwargs),
            ),
        ):
            model.attach_shared_modules(embed_tokens=embed, lm_head=dp_lm_head)
        self.assertEqual(shard_calls, [])
        self.assertIsNone(model._base_logits_gatherer)

        # 4) Replicated / DP4 draft_tp_context lm_head (tp_size=1): skips both paths.
        model, shard_calls = _make_model()
        tp1_lm_head = SimpleNamespace(
            tp_size=1, use_attn_tp_group=False, org_vocab_size=32
        )
        with envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True):
            model.attach_shared_modules(embed_tokens=embed, lm_head=tp1_lm_head)
        self.assertEqual(shard_calls, [])
        self.assertIsNone(model._base_logits_gatherer)


if __name__ == "__main__":
    unittest.main()
