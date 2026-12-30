import unittest
from types import SimpleNamespace

from imba.model_loading import model_loading_kwargs


class ModelLoadingOptionsTests(unittest.TestCase):
    def setUp(self):
        self.fake_torch = SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
        )

    def test_transformers_five_disables_optional_kernels_and_offloads_state_dict(self):
        options = model_loading_kwargs(self.fake_torch, "float16", "cuda", "5.27.1")
        self.assertEqual(options["dtype"], "fp16")
        self.assertTrue(options["low_cpu_mem_usage"])
        self.assertTrue(options["offload_state_dict"])
        self.assertFalse(options["use_kernels"])
        self.assertEqual(options["device_map"], "cuda")

    def test_transformers_four_does_not_receive_version_five_option(self):
        options = model_loading_kwargs(self.fake_torch, "float32", "cpu", "4.43.1")
        self.assertEqual(options["torch_dtype"], "fp32")
        self.assertNotIn("use_kernels", options)


if __name__ == "__main__":
    unittest.main()
