"""Unit tests for KV-sharing-aware pipeline parallelism on Mistral Large 4."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.distributed.utils import get_pp_indices
from sglang.srt.models.mistral_large_4 import MistralLarge4Model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_ML4_NUM_LAYERS = 72
_ML4_KV_SOURCES = list(range(_ML4_NUM_LAYERS))
for _consumer in range(39, _ML4_NUM_LAYERS, 4):
    _ML4_KV_SOURCES[_consumer] = 35


class TestMistralLarge4PipelineParallel(CustomTestCase):
    def test_default_partitions_keep_provider_with_consumers(self):
        expected = {
            1: [(0, 72)],
            2: [(0, 35), (35, 72)],
            3: [(0, 17), (17, 35), (35, 72)],
            4: [(0, 11), (11, 23), (23, 35), (35, 72)],
        }
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
            for pp_size, ranges in expected.items():
                with self.subTest(pp_size=pp_size):
                    got = [
                        get_pp_indices(
                            _ML4_NUM_LAYERS,
                            rank,
                            pp_size,
                            kv_source_layers=_ML4_KV_SOURCES,
                        )
                        for rank in range(pp_size)
                    ]
                    self.assertEqual(got, ranges)

    def test_non_sharing_matches_legacy_even_split(self):
        identity = list(range(10))
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
            for pp_size in (1, 2, 3, 4):
                for rank in range(pp_size):
                    self.assertEqual(
                        get_pp_indices(10, rank, pp_size, kv_source_layers=identity),
                        get_pp_indices(10, rank, pp_size),
                    )

    def test_multiple_disjoint_kv_sharing_groups(self):
        # 16 layers: provider 2 -> {4, 6}, provider 10 -> {12, 14}
        sources = list(range(16))
        sources[4] = sources[6] = 2
        sources[12] = sources[14] = 10
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
            got = [
                get_pp_indices(16, rank, 2, kv_source_layers=sources)
                for rank in range(2)
            ]
        self.assertEqual(got, [(0, 8), (8, 16)])

    def test_custom_valid_partition_accepted(self):
        for part, expected in (
            ("35,37", [(0, 35), (35, 72)]),
            ("34,38", [(0, 34), (34, 72)]),
            ("16,19,37", [(0, 16), (16, 35), (35, 72)]),
        ):
            with (
                self.subTest(partition=part),
                patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": part}),
            ):
                pp_size = len(expected)
                got = [
                    get_pp_indices(
                        _ML4_NUM_LAYERS,
                        rank,
                        pp_size,
                        kv_source_layers=_ML4_KV_SOURCES,
                    )
                    for rank in range(pp_size)
                ]
                self.assertEqual(got, expected)

    def test_custom_invalid_partition_names_provider_and_consumers_on_all_ranks(self):
        for bad_part, pp_size, expected_consumer in (
            ("36,36", 2, 39),
            ("24,24,24", 3, 51),
            ("18,18,18,18", 4, 39),
        ):
            for rank in range(pp_size):
                with (
                    self.subTest(partition=bad_part, rank=rank),
                    patch.dict(os.environ, {"SGLANG_PP_LAYER_PARTITION": bad_part}),
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        rf"SGLANG_PP_LAYER_PARTITION=.*{expected_consumer}.*provider layer 35",
                    ):
                        get_pp_indices(
                            _ML4_NUM_LAYERS,
                            rank,
                            pp_size,
                            kv_source_layers=_ML4_KV_SOURCES,
                        )

    def test_pp_size_exceeding_atomic_spans_raises_clear_error(self):
        # ML4 has 36 indivisible spans ([0]..[34], [35..71]).
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
            with self.assertRaisesRegex(
                ValueError, r"at most 36 stages.*provider layer 35"
            ):
                get_pp_indices(
                    _ML4_NUM_LAYERS, 0, 37, kv_source_layers=_ML4_KV_SOURCES
                )

    def test_share_provider_attention_reports_split_stage_clearly(self):
        # Stage [36, 72) misses provider layer 35 for consumers 39..71.
        layers = [SimpleNamespace() for _ in range(_ML4_NUM_LAYERS)]
        for i in range(36, _ML4_NUM_LAYERS):
            layers[i] = SimpleNamespace(
                self_attn=SimpleNamespace(
                    layer_id=i, kv_source_layer_id=_ML4_KV_SOURCES[i]
                )
            )
        model = SimpleNamespace(
            layers=layers,
            start_layer=36,
            end_layer=_ML4_NUM_LAYERS,
        )
        model.local_attention_layers = lambda: (
            MistralLarge4Model.local_attention_layers(model)
        )
        with self.assertRaisesRegex(
            ValueError,
            r"Pipeline stage \[36, 72\).*39.*provider layer 35.*SGLANG_PP_LAYER_PARTITION",
        ):
            MistralLarge4Model._share_provider_attention(model)


if __name__ == "__main__":
    unittest.main()
