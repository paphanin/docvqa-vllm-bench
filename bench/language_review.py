"""Re-examine uncertain validation pages before freezing the held-out workload."""
import argparse
import shutil
from collections import Counter

from lingua import LanguageDetectorBuilder

from .data import MANIFESTS, index_pages, ocr_page, screen, verify
from .files import ART, CONFIG, DATA, ROOT, atomic, file_hash, jsonl, read, rel, rows, write


def review():
    dev = rows(DATA/"dev_manifest.jsonl")
    original = read(DATA/"selection.json")
    candidates, _ = index_pages()
    dev_ids = {p["sample_id"] for p in dev}
    docs = {p["source_group"] for p in dev}
    hashes = {int(p["dhash256"],16) for p in dev}
    prior = {r["sample_id"]:r for r in rows(DATA/"language_audit.jsonl")}
    manual_path = DATA/"manual_language.json"
    manual = read(manual_path) if manual_path.exists() else {}
    high = LanguageDetectorBuilder.from_all_languages().with_minimum_relative_distance(.10).build()
    audit, selected = [], []
    for p in candidates:
        key = p["sample_id"]
        if key in dev_ids:
            continue
        phash = int(p["dhash256"],16)
        prior_row = prior[key]
        reason = prior_row["decision"]
        method = "low-accuracy full-page and span screen"
        if p["source_group"] in docs:
            reason = "development document"
        elif any((phash^h).bit_count()<=8 for h in hashes):
            reason = "near-duplicate page"
        elif reason != "English":
            method = "full Lingua models, minimum relative distance 0.10"
            reason = screen(high,p,ocr_page(p))
            if reason=="question language ambiguous or non-English" and key in manual:
                method = "Visual inspection of the whole page and question: "+manual[key]
                reason = "English"
        audit.append({**prior_row,"first_decision":prior_row["decision"],"decision":reason,"method":method})
        if reason != "English":
            continue
        hashes.add(phash)
        path = DATA/"images"/f"{p['image_sha256']}.{p['ext']}"
        if not path.exists():
            atomic(path,(ROOT/".work/pages"/path.name).read_bytes())
        selected.append({**p,"image_path":rel(path),"language":"English",
                         "language_method":f"Full-page OCR, page/question/line/paragraph screening; {method}"})
        if len(selected)==200:
            break
    dest = ART/"setup/reviewed"
    jsonl(dest/"eval_manifest.jsonl",selected)
    jsonl(dest/"language_audit.jsonl",audit)
    write(dest/"selection.json",{**original,"eval_n":len(selected),
          "language_audit_sha256":file_hash(dest/"language_audit.jsonl"),
          "manual_language_sha256":file_hash(manual_path) if manual else None,
          "evaluation_screen":"For initially uncertain pages, run the full Lingua models with minimum relative distance 0.10 on the same page, question and every substantive span. Use the initial strict 20-page development set.",
          "screen_counts":dict(Counter(r["decision"] for r in audit))})
    print(f"Re-screened {len(audit)} candidates; eligible evaluation pages: {len(selected)}",flush=True)


def freeze_review():
    src = ART/"setup/reviewed"
    archive = ART/"setup/smoke-workload"
    if (CONFIG/"final_comparison.yaml").exists() or archive.exists():
        raise ValueError("held-out workload already frozen")
    if not (src/"selection.json").is_file():
        raise ValueError("language review incomplete")
    archive.mkdir(parents=True)
    for f in [*(DATA/n for n in MANIFESTS),DATA/"language_audit.jsonl",DATA/"manifest.sha256",
              DATA/"input_metadata.jsonl",CONFIG/"workload.json"]:
        shutil.copyfile(f,archive/f.name)
    for name in ("eval_manifest.jsonl","language_audit.jsonl","selection.json"):
        atomic(DATA/name,(src/name).read_bytes())
    atomic(DATA/"manifest.sha256","".join(f"{file_hash(DATA/n)}  {n}\n" for n in MANIFESTS).encode())
    verify()
    from .inputs import offline
    offline()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    if parser.parse_args().freeze:
        freeze_review()
    else:
        review()
