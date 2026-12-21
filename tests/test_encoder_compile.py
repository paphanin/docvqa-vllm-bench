import unittest

from encoder_compile.blocker import logged_config
from encoder_compile.plan import diff


class LoggedConfiguration(unittest.TestCase):
    def test_native_enums_and_early_endpoint_survive_log_parsing(self):
        line=("Initializing a V1 LLM engine with config: model='official', "
              "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, "
              "'compile_ranges_endpoints': [2048], 'compile_mm_encoder': False}, "
              "kernel_config=KernelConfig(linear_backend='auto')")
        actual=logged_config(line)
        self.assertEqual(actual["compilation_config"]["mode"],"CompilationMode.VLLM_COMPILE")
        self.assertEqual(actual["compilation_config"]["compile_ranges_endpoints"],[2048])
        candidate=logged_config(line.replace("False","True"))
        self.assertEqual(diff(actual,candidate),{"compilation_config.compile_mm_encoder":{"Q1":False,"E1":True}})

    def test_unrelated_engine_and_kernel_settings_remain_in_diff(self):
        line="engine with config: seed=7, compilation_config={}, kernel_config=KernelConfig(a=1)"
        changes=diff(logged_config(line),logged_config(line.replace("seed=7","seed=8").replace("a=1","a=2")))
        self.assertEqual(set(changes),{"engine_fields_before_compilation","kernel_config"})
