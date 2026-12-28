import unittest
from unittest.mock import patch

from imba.bootstrap import (
    CPU_INDEX_URL,
    CUDA_INDEX_URL,
    ROCM_INDEX_URL,
    detect_backend,
    index_url_for_backend,
)


class BackendDetectionTests(unittest.TestCase):
    def test_video_adapter_names_select_expected_backend_and_index(self):
        examples = (
            ("AMD Radeon RX 7800 XT", "amd_rocm_gfx110x", ROCM_INDEX_URL),
            ("AMD Radeon RX 9070 XT", "amd_rocm_gfx120x", ROCM_INDEX_URL),
            ("NVIDIA GeForce RTX 4080", "nvidia_cuda", CUDA_INDEX_URL),
            ("Microsoft Basic Display Adapter", "cpu", CPU_INDEX_URL),
        )
        for name, expected_backend, expected_url in examples:
            with self.subTest(adapter=name):
                with patch("imba.bootstrap._query_gpu_names", return_value=[name]):
                    backend, names = detect_backend()
                self.assertEqual(names, [name])
                self.assertEqual(backend, expected_backend)
                self.assertEqual(index_url_for_backend(backend), expected_url)

    def test_amd_generations_use_amd_rocm_package_index(self):
        self.assertEqual(
            index_url_for_backend("amd_rocm_gfx110x"),
            "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/",
        )
        self.assertEqual(
            index_url_for_backend("amd_rocm_gfx120x"),
            "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/",
        )


if __name__ == "__main__":
    unittest.main()
