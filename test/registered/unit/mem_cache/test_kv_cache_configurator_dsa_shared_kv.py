"""CPU unit tests for DSA shared-KV provider/consumer elision in kv_cache_configurator."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sglang.srt.layers.cp.utils as cp_utils_mod
from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ML4_NUM_LAYERS = 72
ML4_PROVIDER_LAYER = 35
ML4_CONSUMER_LAYERS = {39, 43, 47, 51, 55, 59, 63, 67, 71}


def _ml4_hf_config() -> SimpleNamespace:
    sources = [
        str(ML4_PROVIDER_LAYER) if i in ML4_CONSUMER_LAYERS else str(i)
        for i in range(ML4_NUM_LAYERS)
    ]
    return SimpleNamespace(
        architectures=["MistralLarge4ForCausalLM"],
        index_topk=2048,
        kv_sharing_config={"source_layers_str": ",".join(sources)},
    )


def _make_kvc(
    *,
    start_layer: int = 0,
    end_layer: int = ML4_NUM_LAYERS,
    is_draft_worker: bool = False,
    use_mla_backend: bool = True,
    hf_config: SimpleNamespace | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        use_mla_backend=use_mla_backend,
        is_hybrid_swa=False,
        mambaish_config=None,
        is_draft_worker=is_draft_worker,
        model_config=SimpleNamespace(hf_config=hf_config or _ml4_hf_config()),
        layer_info=SimpleNamespace(start_layer=start_layer, end_layer=end_layer),
    )


class TestDSASharedKVElision(CustomTestCase):
    def _eval_flags(
        self,
        kvc: SimpleNamespace,
        *,
        is_npu: bool = False,
        cp_shard: tuple[int | None, int] = (None, 1),
        **server_args_overrides,
    ):
        defaults = dict(
            disaggregation_mode="null",
            disaggregation_transfer_backend="mooncake",
            enable_hierarchical_cache=False,
            enable_hisparse=False,
            enable_unified_cache_external_linker=False,
        )
        defaults.update(server_args_overrides)
        with (
            get_context().override_server_args(**defaults),
            patch.object(kcc, "_is_npu", is_npu),
            patch.object(
                cp_utils_mod, "get_glm_dsa_cp_layer_shard_info", return_value=cp_shard
            ),
        ):
            return kcc.dsa_shared_kv_layer_flags(kvc)

    def test_plain_ml4_marks_only_consumers_for_zero_row_elision(self):
        flags = self._eval_flags(_make_kvc())
        self.assertIsNotNone(flags)
        self.assertEqual(len(flags), ML4_NUM_LAYERS)
        elided = {i for i, flag in enumerate(flags) if flag}
        self.assertEqual(elided, ML4_CONSUMER_LAYERS)
        # Provider layer 35 must keep a real latent KV buffer.
        self.assertFalse(flags[ML4_PROVIDER_LAYER])

    def test_pd_backend_elision_matrix(self):
        kvc = _make_kvc()
        for mode in ("prefill", "decode"):
            for backend in ("mooncake", "nixl", "fake"):
                with self.subTest(mode=mode, backend=backend):
                    flags = self._eval_flags(
                        kvc,
                        disaggregation_mode=mode,
                        disaggregation_transfer_backend=backend,
                    )
                    self.assertIsNotNone(flags)
                    self.assertEqual(
                        {i for i, f in enumerate(flags) if f}, ML4_CONSUMER_LAYERS
                    )

            # MoRI forbids 0-row non-state buffers; NPU PD slices KV positionally.
            with self.subTest(mode=mode, backend="mori"):
                self.assertIsNone(
                    self._eval_flags(
                        kvc,
                        disaggregation_mode=mode,
                        disaggregation_transfer_backend="mori",
                    )
                )
            with self.subTest(mode=mode, backend="mooncake", is_npu=True):
                self.assertIsNone(
                    self._eval_flags(
                        kvc,
                        is_npu=True,
                        disaggregation_mode=mode,
                        disaggregation_transfer_backend="mooncake",
                    )
                )

    def test_hicache_and_opt_out_gates(self):
        kvc = _make_kvc()
        # Non-NPU HiCache elides consumer buffers; NPU HiCache does not.
        flags = self._eval_flags(kvc, enable_hierarchical_cache=True, is_npu=False)
        self.assertIsNotNone(flags)
        self.assertEqual({i for i, f in enumerate(flags) if f}, ML4_CONSUMER_LAYERS)
        self.assertIsNone(
            self._eval_flags(kvc, enable_hierarchical_cache=True, is_npu=True)
        )

        # Draft worker, HiSparse, external linker, non-MLA pool, and CP layer split opt out.
        for label, kvc_case, overrides, cp_shard in [
            ("draft_worker", _make_kvc(is_draft_worker=True), {}, (None, 1)),
            ("hisparse", kvc, dict(enable_hisparse=True), (None, 1)),
            (
                "external_linker",
                kvc,
                dict(enable_unified_cache_external_linker=True),
                (None, 1),
            ),
            ("non_mla_pool", _make_kvc(use_mla_backend=False), {}, (None, 1)),
            ("cp_layer_shard", kvc, {}, (0, 2)),
        ]:
            with self.subTest(case=label):
                self.assertIsNone(
                    self._eval_flags(kvc_case, cp_shard=cp_shard, **overrides)
                )

    def test_pp_stage_slicing(self):
        # Stage 0 (layers 0..34) has no shared-KV consumers -> returns None.
        self.assertIsNone(self._eval_flags(_make_kvc(start_layer=0, end_layer=35)))

        # Stage 1 (layers 35..71) owns provider 35 (local idx 0) and 9 consumers.
        flags = self._eval_flags(_make_kvc(start_layer=35, end_layer=72))
        self.assertIsNotNone(flags)
        self.assertEqual(len(flags), 37)
        self.assertFalse(flags[0])  # layer 35 provider
        expected_local_consumers = {
            layer_id - 35 for layer_id in ML4_CONSUMER_LAYERS
        }
        self.assertEqual(
            {i for i, f in enumerate(flags) if f}, expected_local_consumers
        )


if __name__ == "__main__":
    unittest.main()
