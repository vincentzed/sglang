"""Unit tests for the FP4 token-scaled MHA host pool (fp4_e4m3_block16)."""

import ctypes
import unittest

import torch

from sglang.srt.mem_cache.device_pool_info import (
    KVBufferLayout,
    KVBuffers,
    KVScaleBuffers,
    KVScaleLayout,
    MHABufferInfo,
)
from sglang.srt.mem_cache.pool_host.mha import (
    MHATokenToKVPoolHost,
    get_mha_host_pool_cls,
)
from sglang.srt.mem_cache.pool_host.mha_fp4 import MHATokenToKVPoolFP4Host
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE_SIZE = 4
LAYER_NUM = 2
HEAD_NUM = 2
LOGICAL_HEAD_DIM = 32
PHYS_HEAD_DIM = LOGICAL_HEAD_DIM // 2
SF_DIM = LOGICAL_HEAD_DIM // 16
SF_TOKEN_BYTES = HEAD_NUM * SF_DIM
SF_PAGE_BYTES = PAGE_SIZE * SF_TOKEN_BYTES


def _make_host(layout: str = "page_first"):
    host = MHATokenToKVPoolFP4Host.__new__(MHATokenToKVPoolFP4Host)
    host.layout = layout
    host.page_size = PAGE_SIZE
    host.layer_num = LAYER_NUM
    host.target_layer_num = LAYER_NUM
    host.page_num = 4
    host.size = host.page_num * PAGE_SIZE
    host.head_num = HEAD_NUM
    host.head_dim = PHYS_HEAD_DIM
    host.v_head_dim = PHYS_HEAD_DIM
    host.dtype = torch.uint8
    host.k_sf_token_bytes = SF_TOKEN_BYTES
    host.v_sf_token_bytes = SF_TOKEN_BYTES
    host.k_sf_page_bytes = SF_PAGE_BYTES
    host.v_sf_page_bytes = SF_PAGE_BYTES
    scale_shape = (
        (LAYER_NUM, host.page_num, SF_PAGE_BYTES)
        if layout == "layer_first"
        else (host.page_num, LAYER_NUM, SF_PAGE_BYTES)
    )
    host.k_scale_host = torch.zeros(scale_shape, dtype=torch.uint8)
    host.v_scale_host = torch.zeros(scale_shape, dtype=torch.uint8)
    if layout == "layer_first":
        host.k_scale_host_layers = [host.k_scale_host[i] for i in range(LAYER_NUM)]
        host.v_scale_host_layers = [host.v_scale_host[i] for i in range(LAYER_NUM)]
    else:
        host.k_scale_host_layers = list(host.k_scale_host.transpose(0, 1))
        host.v_scale_host_layers = list(host.v_scale_host.transpose(0, 1))
    host.k_scale_device_rows = []
    host.v_scale_device_rows = []
    return host


def _make_fp4_buffer_info(layer_num: int = LAYER_NUM, total_slots: int = 16):
    k_bufs = tuple(
        torch.zeros((total_slots, HEAD_NUM, PHYS_HEAD_DIM), dtype=torch.uint8)
        for _ in range(layer_num)
    )
    v_bufs = tuple(
        torch.zeros((total_slots, HEAD_NUM, PHYS_HEAD_DIM), dtype=torch.uint8)
        for _ in range(layer_num)
    )
    k_scales = tuple(
        torch.zeros((total_slots, HEAD_NUM, SF_DIM), dtype=torch.uint8)
        for _ in range(layer_num)
    )
    v_scales = tuple(
        torch.zeros((total_slots, HEAD_NUM, SF_DIM), dtype=torch.uint8)
        for _ in range(layer_num)
    )
    ptrs = torch.zeros(layer_num, dtype=torch.uint64)
    return MHABufferInfo(
        buffers=KVBuffers(
            k=k_bufs,
            v=v_bufs,
            k_data_ptrs=ptrs,
            v_data_ptrs=ptrs,
            layout=KVBufferLayout.NHD,
        ),
        page_size=PAGE_SIZE,
        head_num=HEAD_NUM,
        head_dim=PHYS_HEAD_DIM,
        v_head_dim=PHYS_HEAD_DIM,
        dtype=torch.uint8,
        device=torch.device("cpu"),
        scales=KVScaleBuffers(k=k_scales, v=v_scales, layout=KVScaleLayout.TOKEN),
    )


class TestFP4MHATokenToKVPoolHost(CustomTestCase):
    def test_get_mha_host_pool_cls_routes_token_scales(self):
        info = _make_fp4_buffer_info()
        self.assertIs(get_mha_host_pool_cls(info), MHATokenToKVPoolFP4Host)
        with self.assertRaises(ValueError):
            MHATokenToKVPoolHost(
                info,
                1.0,
                0,
                PAGE_SIZE,
                "page_first",
                pin_memory=False,
                device_capacity_tokens=16,
                start_layer=0,
                end_layer=LAYER_NUM,
            )

    def test_size_per_token_and_packed_draft_accounting(self):
        target_info = _make_fp4_buffer_info(layer_num=2)
        draft_info = _make_fp4_buffer_info(layer_num=1)
        host = MHATokenToKVPoolFP4Host(
            target_info,
            1.0,
            0,
            PAGE_SIZE,
            "page_first",
            pin_memory=False,
            device_capacity_tokens=16,
            start_layer=0,
            end_layer=2,
            draft_buffer_infos=(draft_info,),
        )
        try:
            expected_payload_per_layer = 2 * HEAD_NUM * PHYS_HEAD_DIM
            expected_scale_per_layer = 2 * HEAD_NUM * SF_DIM
            self.assertEqual(
                host.get_size_per_token(),
                3 * (expected_payload_per_layer + expected_scale_per_layer),
            )
            self.assertEqual(
                host.get_mapping_lengths(),
                [
                    host.size * 3 * expected_payload_per_layer,
                    host.page_num * 3 * SF_PAGE_BYTES,
                    host.page_num * 3 * SF_PAGE_BYTES,
                ],
            )
        finally:
            host.destroy()

    def test_storage_objects_round_trip_payload_and_scales(self):
        def read(ptrs, sizes):
            return b"".join(ctypes.string_at(p, s) for p, s in zip(ptrs, sizes))

        def to_indices(pages):
            return torch.cat(
                [torch.arange(p * PAGE_SIZE, (p + 1) * PAGE_SIZE) for p in pages]
            )

        for layout in ("page_first", "page_first_direct", "layer_first"):
            with self.subTest(layout=layout):
                def make(seed):
                    host = _make_host(layout=layout)
                    gen = torch.Generator().manual_seed(seed)
                    host.kv_buffer = torch.randint(
                        0,
                        256,
                        (2 * host.size * LAYER_NUM * HEAD_NUM * PHYS_HEAD_DIM,),
                        dtype=torch.uint8,
                        generator=gen,
                    )
                    for scales in (host.k_scale_host, host.v_scale_host):
                        scales.copy_(
                            torch.randint(
                                0, 256, scales.shape, dtype=torch.uint8, generator=gen
                            )
                        )
                    return host

                src, dst = make(0), make(1)
                src_pages, dst_pages = [2, 0], [1, 3]
                src_ptrs, src_sizes = src.get_page_buffer_meta(to_indices(src_pages))
                objects = [read(p, s) for p, s in zip(src_ptrs, src_sizes)]
                dst_ptrs, dst_sizes = dst.get_page_buffer_meta(to_indices(dst_pages))
                for obj, ptrs, sizes in zip(objects, dst_ptrs, dst_sizes):
                    offset = 0
                    for ptr, size in zip(ptrs, sizes):
                        ctypes.memmove(ptr, obj[offset : offset + size], size)
                        offset += size
                for sp, dp in zip(src_pages, dst_pages):
                    if layout == "layer_first":
                        self.assertTrue(
                            torch.equal(dst.k_scale_host[:, dp], src.k_scale_host[:, sp])
                        )
                        self.assertTrue(
                            torch.equal(dst.v_scale_host[:, dp], src.v_scale_host[:, sp])
                        )
                    else:
                        self.assertTrue(
                            torch.equal(dst.k_scale_host[dp], src.k_scale_host[sp])
                        )
                        self.assertTrue(
                            torch.equal(dst.v_scale_host[dp], src.v_scale_host[sp])
                        )


if __name__ == "__main__":
    unittest.main()
