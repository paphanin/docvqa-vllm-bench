"""Post-run audit of startup, warm-up, logs and report regeneration."""
import argparse
import re
import subprocess
import sys
import time
from collections import Counter
from itertools import combinations
from statistics import mean

from bench.files import ART, CONFIG, DATA, ROOT, digest, encode, file_hash, keyed, read, rel, reproduction_source, rows, source_state, write
from bench.score import score


def profile_fp8():
    """One separate four-page trace to identify the device kernels at the study load."""
    from bench.study import config, run

    matrix = read(CONFIG / "final_comparison.yaml")
    dev = rows(DATA / "dev_manifest.jsonl")
    metadata = keyed(rows(DATA / "input_metadata.jsonl"))
    grids = [tuple(metadata[r["sample_id"]]["Q1"]["grid_thw"]) for r in dev]
    common_grid = Counter(grids).most_common(1)[0][0]
    concurrency = matrix["client_concurrency"]
    pages = [r for r, g in zip(dev, grids) if g == common_grid][:concurrency]
    cfg = config("profile", "Q1", budget=matrix["configs"]["Q1"]["budget"])
    path, _ = run(cfg, pages, concurrency, common=matrix["controls"])
    write(ART / "study/fp8-kernel-profile.json", {
        "run": rel(path), "sample_ids": [r["sample_id"] for r in pages], "grid_thw": common_grid,
        "purpose": "Identify actual FP8 device kernels in an isolated concurrent development profile",
    })


def runtime_costs(run):
    path = ROOT / run["run"]
    startup = read(path / "startup.json")
    worker = read(path / "worker.json")
    env = read(path / "environment.json")
    window = read(path / "measured-log-window.json")
    server = (path / "server.log").read_bytes()
    warmup = {}
    for concurrency in (1, 2, 4):
        records = rows(path / "warmup" / f"c{concurrency}" / "requests.jsonl")
        warmup[str(concurrency)] = (max(r["t_ready"] for r in records) -
                                    min(r["t_submit"] for r in records)) / 1e9
    before = server[:window["start_byte"]].decode(errors="replace")
    graph = re.search(r"Graph capturing finished in ([\d.]+) secs?, took ([\d.]+) GiB", before)
    engine = re.search(r"init engine .* took ([\d.]+) s \(compilation: ([\d.]+) s\)", before)
    measured = server[window["start_byte"]:window["end_byte"]].decode(errors="replace")
    notice = re.compile(r"compil|\bjit\b|graph captur|autotun", re.IGNORECASE)
    return {
        "run": run["run"], "condition": run["condition"], "repetition": run["repetition"],
        "startup_to_verified_endpoint_s": startup["duration_ns"] / 1e9,
        "startup_engine_init_s": float(engine[1]) if engine else None,
        "startup_engine_compilation_s": float(engine[2]) if engine else None,
        "startup_graph_capture_log_s": float(graph[1]) if graph else None,
        "startup_graph_capture_log_gib": float(graph[2]) if graph else None,
        "startup_cubin_reload_warning_count": before.count("Failed to reload cubin file"),
        "warmup_serving_makespan_s_by_concurrency": warmup,
        "measured_serving_makespan_s": run["makespan_s"],
        "measured_log_window": window,
        "measured_log_compile_or_capture_notices": [s for s in measured.splitlines() if notice.search(s)],
        "compute_before_start": env["gpu_before"]["compute"],
        "compute_at_ready": startup["gpu_after_start"]["compute"],
        "compute_before_shutdown": read(path / "gpu-before-shutdown.json")["compute"],
        "weight_load_bytes": worker["model_memory_usage_bytes"],
        "cuda_parameter_bytes": worker["parameter_bytes_by_device"],
        "kv_pool_bytes": worker["cache"]["kv_cache_memory_bytes"],
        "cuda_allocator_before": read(path / "counters-before.json"),
        "cuda_allocator_after": read(path / "counters-after.json"),
        "device_sampled_peak_mib": run["peak_device_mib"],
    }


def outputs():
    analysis = ART / "analysis"
    paths = [ROOT / "BENCHMARK_REPORT.md"]
    paths.extend(analysis / name for name in ("runs.jsonl", "comparisons.json", "blocked.json"))
    if (ART / "study/smoke-1.json").is_file():
        paths.append(ROOT / "SMOKE_REPORT.md")
    if (ART / "study/load.json").is_file():
        paths.extend([ROOT / "PROFILE.md", analysis / "profile-counter-deltas.json"])
    paths.extend(analysis.glob("*-paired.jsonl"))
    metrics = ("p95_ready_s", "completed_per_s", "outcome_anls", "peak_device_mib")
    paths.extend(ART / "figures" / f"{metric}.png" for metric in metrics)
    paths.append(ART / "figures" / "evidence.json")
    return {rel(p): file_hash(p) for p in sorted(paths)}


def archives():
    # Hash all captured streams, run summaries, logs, profiles, telemetry and request bodies.
    files = (p for root in (ART / "runs", ART / "bodies") for p in root.rglob("*") if p.is_file())
    hashes = {rel(p): file_hash(p) for p in files}
    return {"file_count": len(hashes), "tree_sha256": digest(encode(hashes))}


def verify_regeneration():
    before, inputs = outputs(), archives()
    start = time.perf_counter_ns()
    subprocess.run([sys.executable, "-m", "bench", "report"], cwd=ROOT, check=True)
    elapsed = (time.perf_counter_ns() - start) / 1e9
    after, checked = outputs(), archives()
    if before != after or inputs != checked:
        raise ValueError("Report-only regeneration changed report bytes or archived inputs")
    write(ART / "analysis/report-regeneration.json", {
        "report_only_wall_s": elapsed, "before_and_after_sha256": after,
        "archive_before": inputs, "archive_after": checked,
    })


def plot_quality_changes():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparisons = read(ART / "analysis/comparisons.json")
    campaigns = {}
    for comparison in comparisons:
        campaigns.setdefault(comparison["campaign"], []).append(comparison)
    for campaign, results in campaigns.items():
        fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
        labels = []
        for row in results:
            for metric, label, color in (("anls", "ANLS", "#155671"), ("em", "Exact match", "#994e25")):
                y = len(labels)
                center = 100 * row[f"mean_delta_{metric}"]
                low, high = (100 * x for x in row[f"{metric}_ci95"])
                labels.append(f"{row['candidate']}   {label}")
                ax.hlines(y, low, high, color=color, lw=2)
                ax.scatter(center, y, color=color, s=45, zorder=3)
        floor = read(CONFIG / "final_comparison.yaml")["guardrail"]
        for loss in sorted({floor["max_anls_loss"], floor["max_em_loss"]}):
            ax.axvline(-100 * loss, color="#9f2831", linestyle="--", label="Guardrail floor")
        ax.axvline(0, color="grey", lw=1)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - .5, -.5)
        ax.set_xlabel("Absolute score change from B0 (percentage points)")
        ax.set_title(f"Paired quality change across {results[0]['unique_pages']} held-out pages")
        ax.legend(loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(ART / "figures" / f"{campaign}-quality-change.png", dpi=180)
        plt.close(fig)


def verify_controls(final):
    frozen = read(CONFIG / "final_comparison.yaml")
    original = frozen["code"]["sha256"]
    current = original if source_state() == frozen["code"] else reproduction_source(CONFIG / "final_comparison.yaml")
    if file_hash(CONFIG / "wheels.json") != frozen["build"]:
        raise ValueError("Source or environment lock differs from the frozen campaign")
    measured = {}
    for run in final:
        path = ROOT / run["run"]
        condition, repetition = run["condition"], run["repetition"]
        expected = {**frozen["configs"][condition], "repetition": repetition}
        order = next(o for o in frozen["orders"] if o["repetition"] == repetition)
        env = read(path / "environment.json")
        source = env["code"]["sha256"]
        if source not in {original, current} or measured.setdefault(run["campaign"], source) != source:
            raise ValueError(f"Unexpected or mixed measurement code in {path}")
        if (run["sample_order"] != order["samples"] or run["concurrency"] != frozen["client_concurrency"]
                or read(path / "launch.json")["config"] != expected or read(path / "controls.json") != frozen["controls"]
                or file_hash(path / "packages.txt") != frozen["packages"]):
            raise ValueError(f"Archived run differs from its frozen protocol in {path}")
    pages = rows(DATA / "dev_manifest.jsonl") + rows(DATA / "eval_manifest.jsonl")
    hashes = [int(p["dhash256"], 16) for p in pages]
    min_distance = min((a ^ b).bit_count() for a, b in combinations(hashes, 2))
    inputs = keyed(rows(DATA / "input_metadata.jsonl"))
    if min_distance <= 8 or set(inputs) != set(keyed(pages)) or any(i["B0"] != i["Q1"] for i in inputs.values()):
        raise ValueError("Page separation or cross-checkpoint processor equivalence failed")
    return {"verified_run_controls": len(final), "identical_input_metadata_pairs": len(inputs),
            "minimum_selected_image_dhash_distance_bits": min_distance,
            "measurement_code_sha256": next(iter(measured.values())) if len(set(measured.values())) == 1 else measured}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-regeneration", action="store_true")
    mode.add_argument("--profile-fp8", action="store_true", help="Launch a separate development-only GPU trace")
    args = parser.parse_args()
    if args.profile_fp8:
        profile_fp8()
        return
    if args.check_regeneration:
        verify_regeneration()
    final = [r for r in rows(ART / "analysis/runs.jsonl") if r["stage"] == "confirm"]
    if not final:
        raise ValueError("Run confirmation and generate the report first")
    controls = verify_controls(final)
    manifest = keyed(rows(DATA / "eval_manifest.jsonl"))
    results = []
    for run in final:
        path = ROOT / run["run"]
        records = rows(path / "measured/requests.jsonl")
        expected = [manifest[k] for k in run["sample_order"]]
        start = time.perf_counter_ns()
        scored = score(expected, records)
        elapsed = (time.perf_counter_ns() - start) / 1e9
        if scored != rows(path / "scores.jsonl"):
            raise ValueError(f"Offline re-score differs from capture in {path}")
        results.append({**runtime_costs(run), "offline_rescore_s": elapsed,
                        "mean_file_read_verify_ms_per_page": mean(r["file_read_and_verify_ns"] for r in records) / 1e6,
                        "mean_body_build_ms_per_page": mean(r["request_build_ns"] for r in records) / 1e6})
    write(ART / "analysis/runtime-costs.json", {
        "scope": "The startup interval contains engine initialization and graph capture. Each warm-up pass has four requests. Log scans can detect only messages emitted inside the saved window. CUDA allocator peaks are process lifetime counters. Device memory includes desktop graphics. Evaluator durations time offline re-scoring of saved responses.",
        "analysis_script_sha256": file_hash(ROOT / "audit_results.py"),
        "matrix_sha256": file_hash(CONFIG / "final_comparison.yaml"),
        "checked_controls": controls,
        "runs": results,
    })
    plot_quality_changes()
    print(f"Audited runtime evidence for {len(results)} confirmation runs.")


if __name__ == "__main__":
    main()
