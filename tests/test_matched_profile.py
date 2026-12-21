import unittest
from pathlib import Path

from matched_profile.plan import normalized_argv
from matched_profile.timeline import owner, scope_index, trace_clock, union_us


class MatchedProfile(unittest.TestCase):
    def test_simultaneous_streams_count_once(self):
        intervals = [(40, 70), (10, 50), (20, 30), (80, 90)]
        self.assertEqual(union_us(intervals), 70)
        self.assertEqual(sum(hi - lo for lo, hi in intervals), 90)
        with self.assertRaises(ValueError):
            union_us([(5, 4)])

    def test_launch_thread_and_scope_boundary(self):
        scopes = [{"pid": 4, "tid": 4, "ts": 1, "dur": 5}, {"pid": 4, "tid": 4, "ts": 6, "dur": 5}]
        index = scope_index(scopes)
        self.assertIs(owner(index, {"pid": 4, "tid": 4, "ts": 6}), scopes[1])
        self.assertIsNone(owner(index, {"pid": 4, "tid": 5, "ts": 6}))
        self.assertIsNone(owner(index, {"pid": 4, "tid": 4, "ts": 11}))

    def test_launch_pairing_retains_real_setting_changes(self):
        def argv(port, path, budget, shapes):
            cfg = '{"torch_profiler_dir":"%s","torch_profiler_record_shapes":%s}' % (path, shapes)
            return normalized_argv(["vllm","--port",port,"--max-num-batched-tokens",budget,"--profiler-config",cfg])
        ref = argv("8000", "/a", "2048", "false")
        self.assertEqual(ref, argv("9000", "/b", "2048", "false"))
        self.assertNotEqual(ref, argv("9000", "/b", "8192", "false"))
        self.assertNotEqual(ref, argv("9000", "/b", "2048", "true"))

    def test_clock_step_during_export_and_genuine_late_trace(self):
        bounds = {k: {"monotonic_ns": 10**9+i*10**6, "realtime_ns": 3*10**9+i*10**6,
                      "read_bracket_ns": 500} for i,k in enumerate(("after_warmup","start_profile_sent",
                      "start_profile_ack","before_replay","after_replay_and_buffered_writes","stop_profile_sent","stop_profile_ack"))}
        bounds["stop_profile_ack"]["realtime_ns"] -= 47_000_000
        requests = [{"t_submit": 1_003_100_000, "t_ready": 1_003_900_000}]
        event = {"ph": "X", "cat": "Trace", "ts": 3_002_000, "dur": 3_000}
        data = {"baseTimeNanoseconds": 0, "traceEvents": [event]}
        checked = trace_clock(Path(__file__).resolve(), data, bounds, requests)
        self.assertTrue(checked["encloses_all_client_lifetimes"])
        self.assertEqual(checked["post_flush_offset_change_ns"], -47_000_000)
        event["ts"] = 3_003_500
        self.assertFalse(trace_clock(Path(__file__).resolve(), data, bounds, requests)["encloses_all_client_lifetimes"])


if __name__ == "__main__":
    unittest.main()
