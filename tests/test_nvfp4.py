import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nvfp4 import telemetry


class GpuTelemetryTest(unittest.TestCase):
    def test_query_is_bracketed_and_unknown_is_preserved(self):
        keys=[*telemetry.BASE,"temperature.gpu","clocks_event_reasons.supported","clocks_event_reasons.active"]
        help_text="\n".join('"'+k+'"' for k in keys)
        tick=[10]
        def query(*args,**kwargs):
            tick[0]=30
            return SimpleNamespace(returncode=0,stdout=b"2026/11/25 13:24:17.000,42,84,0,96,[N/A],0x4,0x4\n",stderr=b"")
        with tempfile.TemporaryDirectory() as tmp, patch.object(telemetry.subprocess,"check_output",return_value=help_text), \
             patch.object(telemetry.subprocess,"run",side_effect=query), patch.object(telemetry.time,"perf_counter_ns",side_effect=lambda:tick[0]):
            p=Path(tmp)
            telemetry.sample(p,count=1)
            with (p/"gpu.csv").open() as f:
                row,=csv.DictReader(f)
            self.assertEqual((row["sequence"],row["query_before_perf_counter_ns"],row["query_after_perf_counter_ns"]),("0","10","30"))
            self.assertEqual(row["timestamp"],"2026/11/25 13:24:17.000")
            self.assertEqual(row["temperature.gpu [C]"],"unknown")
            self.assertEqual(row["clocks.current.sm [MHz]"],"unknown")
            self.assertEqual(row["clocks_event_reasons.sw_power_cap"],"Active")
            self.assertEqual(row["clocks_event_reasons.hw_thermal_slowdown"],"unknown")


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires the pinned benchmark environment")
class MeasurementContractTest(unittest.TestCase):
    def test_repeated_instance_does_not_change_body_or_raw_id_uniqueness(self):
        from nvfp4.collect import prepared_instances
        pages={"a":{"sample_id":"a","answers":["x"]}}
        feed=[(b"canonical",{"sample_id":"a","request_sha256":"same"})]
        items=[{"page_id":"a","instance_id":f"p{i}-a","pass":i,"position":1,"request_sha256":"same"} for i in range(1,6)]
        with patch("nvfp4.collect.preload",return_value=feed) as preload:
            ready,expected=prepared_instances(items,pages,{})
        self.assertEqual(len(preload.call_args.args[0]),1)
        self.assertEqual([b for b,_ in ready],[b"canonical"]*5)
        self.assertEqual([r["sample_id"] for _,r in ready],[r["instance_id"] for r in items])
        self.assertEqual([r["page_id"] for r in expected],["a"]*5)

    def test_fp8_symbol_does_not_count_as_native_fp4(self):
        from nvfp4.analysis import classify_kernel
        self.assertEqual(classify_kernel("deep_gemm::sm120_fp8_fp4_gemm"),"FP8 GEMM")
        self.assertEqual(classify_kernel("vllm::scaled_fp4_quant_kernel"),"FP4 activation quantization or fusion")
        self.assertEqual(classify_kernel("cutlass::kernel<blockscaled_gemm<float_e2m1_t>>"),"native FP4 GEMM")
        self.assertEqual(classify_kernel("ordinary_unidentified_kernel"),"other or unidentified")


if __name__=="__main__":
    unittest.main()
