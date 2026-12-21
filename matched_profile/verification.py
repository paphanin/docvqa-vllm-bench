"""Check report idempotence and archive preservation without GPU inference."""
from bench.files import ROOT, atomic, digest, encode, file_hash, read, rel, write
from .analysis import report_campaign
from .plan import preservation


def hashes(paths):
    return {rel(p): file_hash(p) for p in paths if p.is_file()}


def derived(campaign):
    out = campaign / "analysis"
    files = [out / n for n in ("activity.csv", "paired-requests.jsonl", "pairing-audit.json", "matched-activity.png", "REPORT.md")]
    for job in read(campaign / "campaign.json")["jobs"]:
        files.append(out / job["run"] / "summary.json")
        if job["profile"]:
            files.extend(out / job["run"] / n for n in ("batches.csv", "device-activities.csv"))
    if any(not p.is_file() for p in files):
        raise ValueError("Run the diagnostic report command before checking regenerated output")
    return hashes(files)


def verify_campaign(campaign):
    run_files = hashes((campaign / "runs").rglob("*"))
    previous = derived(campaign)
    report_campaign(campaign)
    current = derived(campaign)
    after = hashes((campaign / "runs").rglob("*"))
    preservation(campaign)
    before = read(campaign / "preservation-before.json")
    old = read(ROOT / "artifacts/analysis/report-regeneration.json")
    source_files = {**before["runs"], **before["bodies"]}
    historic = {"original_file_count": len(source_files), "original_tree_sha256": digest(encode(source_files)),
                "prior_tree_sha256": old["archive_after"]["tree_sha256"]}
    historic["matches"] = (historic["original_tree_sha256"] == historic["prior_tree_sha256"]
                           and len(source_files) == old["archive_after"]["file_count"])
    # PROFILE.md has an explicitly requested addendum. Verify its original bytes separately.
    original_profile = campaign / "original-documents/PROFILE.md"
    report_files = old["before_and_after_sha256"]
    historic["original_numerical_outputs"] = {n: file_hash(ROOT / n) == sha for n,sha in report_files.items() if n != "PROFILE.md"}
    if original_profile.exists():
        historic["original_numerical_outputs"]["PROFILE.md"] = (
            file_hash(original_profile) == report_files["PROFILE.md"] and (ROOT/"PROFILE.md").read_bytes().startswith(original_profile.read_bytes()))
    passed = run_files == after and previous == current and historic["matches"] and all(historic["original_numerical_outputs"].values())
    result = {"passed": passed, "identical_generated_files": len(previous) if previous == current else None,
              "derived_sha256": current, "run_file_count": len(after), "run_tree_sha256_before": digest(encode(run_files)),
              "run_tree_sha256_after": digest(encode(after)), "original_archive_check": read(campaign / "preservation.json")["passed"],
              "preexisting_confirmation_seal": historic}
    write(campaign / "analysis/regeneration-check.json", result)
    if not passed:
        raise ValueError("Diagnostic report bytes or run evidence differ across report-only regeneration")
    print(f"Verified {len(current)} derived files and {len(after)} diagnostic run files; original archives match.")


def restore_profile(campaign):
    """Restore the published matched section after regenerating its historical prefix."""
    appendix = (campaign / "published-profile.md").read_bytes()
    marker = f"<!-- matched-profile {campaign.name} -->".encode()
    if not appendix.startswith(marker):
        raise ValueError("Published section does not belong to this campaign")
    path = ROOT / "PROFILE.md"
    body = path.read_bytes()
    if marker in body:
        if appendix.rstrip() not in body:
            raise ValueError("The published section has local edits; the current text is preserved")
        return
    atomic(path, body + (b"\n" if body.endswith(b"\n") else b"\n\n") + appendix)
