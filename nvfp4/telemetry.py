"""WSL whole-device sampling. The sampling process shares the client's monotonic clock."""
import csv
import io
import re
import select
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from bench.files import write

INTERVAL_NS = 250_000_000
BASE = {"timestamp": "timestamp", "memory.used": "memory.used [MiB]", "memory.free": "memory.free [MiB]",
        "utilization.gpu": "utilization.gpu [%]", "power.draw": "power.draw [W]"}
CLOCKS = {f"clocks.current.{k}": f"clocks.current.{k} [MHz]" for k in ("graphics", "sm", "memory", "video")}
REASON_BITS = {"gpu_idle": 1, "applications_clocks_setting": 2, "sw_power_cap": 4, "hw_slowdown": 8,
               "sync_boost": 16, "sw_thermal_slowdown": 32, "hw_thermal_slowdown": 64, "hw_power_brake_slowdown": 128,
               "display_clock_setting": 256}
REASONS = ["clocks_event_reasons." + k for k in ("supported", "active", *REASON_BITS)]
FIELDS = {**BASE, **CLOCKS, "temperature.gpu": "temperature.gpu [C]", **{k: k for k in REASONS}}


def sample(path, count=None):
    help_text = subprocess.check_output(["nvidia-smi", "--help-query-gpu"], text=True)
    supported = set(re.findall(r'"([\w.]+)"', help_text))
    selected = [key for key in FIELDS if key in supported]
    if not set(BASE).issubset(selected):
        raise RuntimeError("Driver does not expose the historical telemetry query")
    cmd = ["nvidia-smi", "--id=0", "--query-gpu=" + ",".join(selected), "--format=csv,noheader,nounits"]
    write(path/"telemetry-schema.json", {"query": cmd, "nominal_interval_ns": INTERVAL_NS,
          "before_after_clock": "WSL time.perf_counter_ns around each synchronous query, including command overhead",
          "wall_clock": "unaltered nvidia-smi timestamp", "missing": "unknown",
          "reason_flags": "use named values or decode the driver's supported and active masks when both are available",
          "fields_absent_from_driver_schema": sorted(set(FIELDS)-set(selected)), "scope": "whole GPU 0; desktop-shared"})
    headers = ["sequence", "query_before_perf_counter_ns", "query_after_perf_counter_ns", *FIELDS.values(), "query_status"]
    with (path/"gpu.csv").open("x", newline="", buffering=1) as out:
        writer = csv.DictWriter(out, fieldnames=headers)
        writer.writeheader()
        sequence = 0
        target = time.perf_counter_ns()
        while True:
            before = time.perf_counter_ns()
            result = subprocess.run(cmd, capture_output=True)
            after = time.perf_counter_ns()
            lines = list(csv.reader(io.StringIO(result.stdout.decode(errors="replace")), skipinitialspace=True))
            values = {}
            status = "ok"
            if result.returncode or len(lines) != 1 or len(lines[0]) != len(selected):
                status = f"query error {result.returncode}: {(result.stderr or result.stdout).decode(errors='replace').strip()}"
            else:
                values = {k: ("unknown" if v.strip().lower() in {"", "n/a", "[n/a]", "not supported", "[not supported]"} else v)
                          for k, v in zip(selected, lines[0], strict=True)}
                mask = values.get("clocks_event_reasons.supported", "unknown")
                active = values.get("clocks_event_reasons.active", "unknown")
                if mask.startswith("0x"):
                    for reason, bit in REASON_BITS.items():
                        key = "clocks_event_reasons."+reason
                        if not int(mask, 16) & bit:
                            values[key] = "unknown"
                        elif values.get(key, "unknown") == "unknown" and active.startswith("0x"):
                            values[key] = "Active" if int(active, 16) & bit else "Not Active"
            writer.writerow({"sequence": sequence, "query_before_perf_counter_ns": before, "query_after_perf_counter_ns": after,
                             **{label: values.get(key, "unknown") for key, label in FIELDS.items()}, "query_status": status})
            if sequence == 0:
                if status != "ok":
                    raise RuntimeError(status)
                print("ready", flush=True)
            sequence += 1
            if count is not None and sequence >= count:
                return
            target += INTERVAL_NS
            now = time.perf_counter_ns()
            if target <= now:
                target += ((now-target)//INTERVAL_NS + 1)*INTERVAL_NS
            wait = (target-now)/1e9
            if count is None:
                if select.select([sys.stdin], [], [], wait)[0]:
                    return
            else:
                time.sleep(wait)


@contextmanager
def telemetry(path):
    with (path/"telemetry-stderr.log").open("x") as errors:
        with subprocess.Popen([sys.executable, "-m", "nvfp4.telemetry", str(path)], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=errors, text=True) as sampler:
            try:
                if sampler.stdout.readline().strip() != "ready":
                    raise RuntimeError(f"GPU sampler failed; see {path}/telemetry-stderr.log")
                yield
            finally:
                sampler.stdin.close()
                if sampler.wait(timeout=15):
                    raise RuntimeError(f"GPU sampler failed; see {path}/telemetry-stderr.log")


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    sample(dest, int(sys.argv[2]) if len(sys.argv) == 3 else None)
