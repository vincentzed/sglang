"""Regression tests for Pixtral multimodal item processing."""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock

import torch
from PIL import Image

from sglang.srt.environ import envs
from sglang.srt.managers.mm_utils import get_new_expanded_mm_items
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
)
from sglang.srt.multimodal.processors.pixtral import PixtralProcessor
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestPixtralProcessor(CustomTestCase):
    def _make_processor(self):
        processor = object.__new__(PixtralProcessor)
        processor._feature_transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
        )
        processor.processor_fingerprint = "sha256:" + "12" * 32
        processor.image_size = 1024
        processor._effective_patch_size = 28
        processor._precompute_hashes_before_cpu_transfer = MagicMock()
        processor.IM_TOKEN_ID = 10
        processor._img_break_id = 12
        processor._img_end_id = 13
        processor._grid_token_ids = {10, 12, 13}
        processor._non_img_grid_token_ids = (12, 13)
        processor.image_token = "[IMG]"
        processor.mm_tokens = MagicMock()
        processor._mistral_common_image_encoder = None
        processor._is_mistral_large_4 = True
        return processor

    def test_multi_image_features_are_split_before_transport(self):
        """CUDA IPC dispatch must receive per-image tensors, not a bundled proxy."""
        processor = self._make_processor()
        proxies = [object(), object()]
        processor._feature_transport._wrap_tensor_for_cuda_ipc = MagicMock(
            side_effect=proxies
        )

        feature = torch.arange(8).reshape(2, 4)
        image_sizes = torch.tensor([[10, 20], [30, 40]])
        bundled_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=feature,
            offsets=[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)],
            format=MultimodalInputFormat.PROCESSOR_OUTPUT,
            model_specific_data={"image_sizes": image_sizes, "extra_key": "keep"},
        )
        images = [Image.new("RGB", (28, 56)), Image.new("RGB", (28, 84))]

        items = processor._finalize_mm_items(
            [bundled_item],
            images=images,
        )

        self.assertEqual(len(items), 2)
        self.assertEqual(
            [item.offsets for item in items],
            [[(0, 0), (1, 1)], [(2, 2), (3, 3), (4, 4)]],
        )
        self.assertTrue(
            all(item.format == MultimodalInputFormat.PROCESSOR_OUTPUT for item in items)
        )
        self.assertTrue(
            all(item.model_specific_data["extra_key"] == "keep" for item in items)
        )
        self.assertTrue(all(item.pad_value is not None for item in items))
        self.assertTrue(
            torch.equal(items[0].model_specific_data["image_sizes"], image_sizes[:1])
        )
        self.assertTrue(
            torch.equal(items[1].model_specific_data["image_sizes"], image_sizes[1:])
        )
        wrapped_features = [
            call.args[0]
            for call in processor._feature_transport._wrap_tensor_for_cuda_ipc.call_args_list
        ]
        self.assertTrue(torch.equal(wrapped_features[0], feature[:1]))
        self.assertTrue(torch.equal(wrapped_features[1], feature[1:]))
        self.assertEqual([item.feature for item in items], proxies)

    def test_already_split_one_row_images_are_preserved(self):
        """Generic per-image splits must not be collapsed and re-sliced by Pixtral."""
        processor = self._make_processor()
        processor._feature_transport._wrap_tensor_for_cuda_ipc = MagicMock(
            side_effect=[object(), object()]
        )
        bundled_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.arange(8).reshape(2, 4),
            offsets=[(0, 0), (2, 2)],
        )
        items = get_new_expanded_mm_items([bundled_item])
        images = [Image.new("RGB", (28, 28)), Image.new("RGB", (56, 28))]

        items = processor._finalize_mm_items(items, images=images)

        self.assertEqual(len(items), 2)
        self.assertEqual([item.offsets for item in items], [[(0, 0)], [(2, 2)]])
        wrapped_features = [
            call.args[0]
            for call in processor._feature_transport._wrap_tensor_for_cuda_ipc.call_args_list
        ]
        self.assertTrue(torch.equal(wrapped_features[0], bundled_item.feature[:1]))
        self.assertTrue(torch.equal(wrapped_features[1], bundled_item.feature[1:]))

    def test_mismatched_patch_rows_fail_loudly(self):
        """Derived row counts cannot silently leave image placeholders unassigned."""
        processor = self._make_processor()
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.arange(8).reshape(2, 4),
            offsets=[(0, 0), (1, 1)],
        )
        images = [Image.new("RGB", (28, 56)), Image.new("RGB", (28, 84))]

        with self.assertRaisesRegex(ValueError, "patch rows"):
            processor._finalize_mm_items([item], images=images)

    def test_pretokenized_hf_placeholder_prompt_avoids_retokenize(self):
        """Pre-tokenized HF prompts expand 2D grids in place without retokenize drift."""
        processor = self._make_processor()
        prompt_ids = [1, 100, 101, 10, 200, 201, 10, 300]
        images = [Image.new("RGB", (28, 56)), Image.new("RGB", (56, 28))]
        processor.load_mm_data = AsyncMock(
            return_value=BaseMultiModalProcessorOutput(
                input_text="[IMG][IMG]",
                input_ids=None,
                images=images,
            )
        )
        grid_ids = torch.tensor([1, 10, 12, 10, 13, 10, 10, 13], dtype=torch.long)
        item0 = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(1, 3, 56, 28),
            offsets=[(1, 1), (3, 3)],
        )
        item1 = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.zeros(1, 3, 28, 56),
            offsets=[(5, 6)],
        )
        processor.process_and_combine_mm_data_async = AsyncMock(
            return_value=([item0, item1], grid_ids, {})
        )

        with envs.SGLANG_MM_AVOID_RETOKENIZE.override(True):
            self.assertTrue(
                processor._is_placeholder_prompt(prompt_ids, ["img0", "img1"])
            )
            self.assertFalse(
                processor._is_placeholder_prompt([1, 10, 12, 10, 13], ["img0"])
            )
            out = asyncio.run(
                processor.process_mm_data_async(["img0", "img1"], prompt_ids, None)
            )

        self.assertEqual(
            processor.load_mm_data.await_args.kwargs["prompt"], "[IMG][IMG]"
        )
        self.assertEqual(
            out.input_ids,
            [1, 100, 101, 10, 12, 10, 13, 200, 201, 10, 10, 13, 300],
        )
        self.assertEqual(item0.offsets, [(3, 3), (5, 5)])
        self.assertEqual(item1.offsets, [(9, 10)])

        with envs.SGLANG_MM_AVOID_RETOKENIZE.override(False):
            self.assertFalse(
                processor._is_placeholder_prompt(prompt_ids, ["img0", "img1"])
            )
        # Other HF Pixtral models keep the retokenizing path.
        processor._is_mistral_large_4 = False
        with envs.SGLANG_MM_AVOID_RETOKENIZE.override(True):
            self.assertFalse(
                processor._is_placeholder_prompt(prompt_ids, ["img0", "img1"])
            )

    def test_already_split_one_row_padded_images_are_cropped(self):
        """One-row multi-image items split by generic expansion must still drop HF padding."""
        processor = self._make_processor()
        processor._feature_transport._wrap_tensor_for_cuda_ipc = MagicMock(
            side_effect=[object(), object()]
        )
        feature = torch.arange(2 * 3 * 28 * 56, dtype=torch.float32).reshape(
            2, 3, 28, 56
        )
        image_sizes = torch.tensor([[28, 28], [28, 56]])
        bundled_item = MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=feature,
            offsets=[(0, 0), (2, 3)],
            model_specific_data={"image_sizes": image_sizes},
        )
        items = get_new_expanded_mm_items([bundled_item])
        images = [Image.new("RGB", (28, 28)), Image.new("RGB", (56, 28))]

        processor._finalize_mm_items(items, images=images)

        wrapped_features = [
            call.args[0]
            for call in processor._feature_transport._wrap_tensor_for_cuda_ipc.call_args_list
        ]
        self.assertEqual(tuple(wrapped_features[0].shape), (1, 3, 28, 28))
        self.assertTrue(torch.equal(wrapped_features[0], feature[:1, :, :28, :28]))
        self.assertEqual(tuple(wrapped_features[1].shape), (1, 3, 28, 56))
        self.assertTrue(torch.equal(wrapped_features[1], feature[1:]))


if __name__ == "__main__":
    unittest.main()
