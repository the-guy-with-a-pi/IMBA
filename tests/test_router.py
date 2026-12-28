import unittest

from imba.profiler import HardwareProfile
from imba.router import select_execution_plan


def profile(
    backend="nvidia_cuda",
    free_vram=20.0,
    free_ram=32.0,
    unified=False,
):
    return HardwareProfile(
        backend=backend,
        device_name="Mock GPU",
        free_vram_gb=free_vram,
        free_ram_gb=free_ram,
        is_unified_memory=unified,
        quant_strategy="mock",
        model_size_gb=8.0,
    )


class ExecutionPlanTests(unittest.TestCase):
    def test_tier_one_when_full_precision_fits_with_buffer(self):
        plan = select_execution_plan(profile(free_vram=20.1), {"model_size_gb": 8})
        self.assertEqual((plan.tier, plan.mode, plan.batch_size), (1, "monolithic", 16))

    def test_tier_two_default_16gb_class_gpu(self):
        plan = select_execution_plan(profile(free_vram=9.0), {"model_size_gb": 8})
        self.assertEqual((plan.tier, plan.mode, plan.batch_size), (2, "split_compute", 4))
        self.assertEqual(plan.max_prompt_length, 512)
        self.assertEqual(plan.quantization, "nf4")
        self.assertEqual(plan.precision, "bnb_4bit")

    def test_tier_three_below_split_threshold(self):
        plan = select_execution_plan(profile(free_vram=8.7), {"model_size_gb": 8})
        self.assertEqual((plan.tier, plan.mode, plan.batch_size), (3, "shard_streaming", 1))
        self.assertEqual(plan.device_map, "auto")

    def test_nvidia_tier_three_uses_nf4(self):
        plan = select_execution_plan(profile(free_vram=0.0), {"model_size_gb": 20})
        self.assertEqual(plan.quantization, "nf4")
        self.assertEqual(plan.precision, "bnb_4bit")

    def test_rocm_avoids_bitsandbytes_nf4(self):
        plan = select_execution_plan(
            profile(backend="amd_rocm", free_vram=8.8), {"model_size_gb": 8}
        )
        self.assertEqual(plan.tier, 2)
        self.assertIsNone(plan.quantization)
        self.assertEqual(plan.precision, "float16")
        self.assertIn("bitsandbytes NF4 is disabled", plan.notice)

    def test_unified_memory_apu_can_use_tier_one(self):
        plan = select_execution_plan(
            profile(backend="amd_rocm", free_vram=0.0, free_ram=32.0, unified=True),
            {"model_size_gb": 8},
        )
        self.assertEqual(plan.tier, 1)

    def test_declared_quantized_rocm_checkpoint_is_preserved(self):
        plan = select_execution_plan(
            profile(backend="amd_rocm", free_vram=9.0),
            {"model_size_gb": 8, "quantization_config": {"quant_method": "gptq"}},
        )
        self.assertEqual(plan.quantization, "prequantized")

    def test_cpu_plan_has_throughput_notice(self):
        plan = select_execution_plan(
            profile(backend="cpu", free_vram=0.0), {"model_size_gb": 20}
        )
        self.assertEqual(plan.device_map, "auto")
        self.assertIn("throughput may be limited", plan.notice)


if __name__ == "__main__":
    unittest.main()
