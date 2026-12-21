import ast
import base64
import csv
import hashlib
import io
import itertools
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

from .acquire import RAW
from .files import ART, DATA, ROOT, atomic, digest, encode, file_hash, jsonl, keyed, read, rel, rows, write


SEED = "docvqa-20261123"
MANIFESTS = ["dev_manifest.jsonl", "eval_manifest.jsonl", "selection.json"]


def rank(value):
    return digest(f"{SEED}/{value}".encode())


def parse_list(value):
    items = ast.literal_eval(value)
    if not isinstance(items, list) or not items or not all(isinstance(x, str) and x.strip() for x in items):
        raise ValueError("invalid packaged string list")
    return items


def index_pages():
    csv.field_size_limit(64 << 20)
    with (RAW / "DocVQA_VAL.tsv").open(encoding="utf-8", newline="") as f:
        package = list(csv.DictReader(f, delimiter="\t"))
    by_id = {r["index"]: r for r in package}
    if len(by_id) != len(package) or {r["split"] for r in package} != {"val"}:
        raise ValueError("unexpected split or duplicate package index")
    images, groups = {}, defaultdict(list)
    aliases = 0
    for row in package:
        key = row["index"]
        traversed = set()
        while by_id[key]["image"] in by_id:
            if key in traversed:
                raise ValueError("cyclic packaged image alias")
            traversed.add(key)
            key = by_id[key]["image"]
        aliases += int(bool(traversed))
        if key not in images:
            raw = base64.b64decode(by_id[key]["image"], validate=True)
            sha = digest(raw)
            with Image.open(io.BytesIO(raw)) as im:
                width, height = im.size
                ext = {"JPEG": "jpg", "PNG": "png"}[im.format]
                thumb = im.convert("L").resize((17, 16), Image.Resampling.LANCZOS)
                pixels = list(thumb.get_flattened_data())
                bits = "".join(str(int(pixels[i] < pixels[i+1])) for i in range(272) if i % 17 != 16)
            path = ROOT / ".work/pages" / f"{sha}.{ext}"
            if not path.exists():
                atomic(path, raw)
            images[key] = {"image_sha256": sha, "width": width, "height": height,
                           "dhash256": f"{int(bits, 2):064x}", "ext": ext, "mime": Image.MIME[im.format]}
        meta = images[key]
        refs = parse_list(row["answer"])
        item = {**meta, "sample_id": f"dv-val-{row['index']}", "packaged_index": row["index"],
                "image_row_index": key, "packaged_image_path": row["image_path"], "question": row["question"],
                "question_sha256": digest(row["question"].encode()), "answers": refs,
                "question_types": ast.literal_eval(row["question_types"]) if row["question_types"] else [],
                "source_question_id": row.get("questionId"), "docId": row["docId"],
                "source_group": row["ucsf_document_id"], "source_page": row["ucsf_document_page_no"]}
        if not item["source_group"]:
            raise ValueError("missing UCSF source document ID")
        groups[meta["image_sha256"]].append(item)
    # Pick the question once, before screening or assignment, even if another question would pass.
    chosen = [min(group, key=lambda r: rank(r["sample_id"])) for group in groups.values()]
    strata = defaultdict(list)
    for page in sorted(chosen, key=lambda r: rank(r["image_sha256"])):
        strata[page["question_types"][0] if page["question_types"] else "unspecified"].append(page)
    ordered = [p for batch in itertools.zip_longest(*(strata[s] for s in sorted(strata)))
               for p in batch if p is not None]
    return ordered, {"package_rows": len(package), "unique_image_hashes": len(chosen),
                     "alias_rows": aliases, "columns": list(package[0]), "representations": dict(Counter(
                         r["mime"] for r in chosen))}


def ocr_page(page):
    import tesserocr
    from tesserocr import PyTessBaseAPI, PSM

    sha = page["image_sha256"]
    cache = ART / "screen" / f"{sha}.json"
    if cache.exists():
        return read(cache)
    image = ROOT / ".work/pages" / f"{sha}.{page['ext']}"
    with PyTessBaseAPI(path=str(RAW / "tessdata"), lang="eng", psm=PSM.AUTO) as api:
        with Image.open(image) as im:
            api.SetImage(im)
            text = api.GetUTF8Text()
            confidence = api.MeanTextConf()
    audit = {"image_sha256": sha, "page_text": text, "mean_ocr_confidence": confidence,
             "engine": tesserocr.tesseract_version().splitlines()[0]}
    write(cache, audit)
    return audit


def screen(detector, record, audit):
    from lingua import Language

    text = audit["page_text"]
    words = re.findall(r"[^\W\d_]{2,}", text)
    lines = [s.strip() for s in text.splitlines() if len(re.findall(r"[^\W\d_]{2,}", s)) >= 5]
    if len(words) < 20 or audit["mean_ocr_confidence"] < 72:
        return "ambiguous text coverage"
    for label, sample in [("page", text), ("question", record["question"])]:
        if detector.detect_language_of(sample) != Language.ENGLISH:
            return f"{label} language ambiguous or non-English"
    # Whole-page identification can miss an embedded passage. Check readable
    # individual lines and paragraphs too. Exclude uncertain substantive spans.
    passages = lines + [p for p in text.split("\n\n") if len(p.split()) >= 7]
    if any(detector.detect_language_of(p) != Language.ENGLISH for p in passages):
        return "ambiguous or non-English passage"
    return "English"


def restore_manifests():
    """Rebuild missing private manifests from public IDs and the checked TSV."""
    pages = keyed(index_pages()[0])
    methods = {
        MANIFESTS[0]: [(key, "Full-page English OCR and page, question, line and paragraph language screening")
                       for key in read(DATA / "dev_ids.json")],
        MANIFESTS[1]: [(r["sample_id"], "Full-page OCR, page/question/line/paragraph screening; " + r["method"])
                       for r in rows(DATA / "language_audit.jsonl") if r["decision"] == "English"],
    }
    for line in (DATA / "manifest.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        if name not in methods or (DATA / name).exists():
            continue
        records = []
        for key, method in methods[name]:
            page = pages[key]
            path = DATA / "images" / f"{page['image_sha256']}.{page['ext']}"
            records.append({**page, "image_path": rel(path), "language": "English", "language_method": method})
        payload = b"".join(encode(record) + b"\n" for record in records)
        if digest(payload) != expected:
            raise ValueError(f"Reconstructed manifest differs from frozen selection: {name}")
        atomic(DATA / name, payload)


def select(sources):
    from lingua import LanguageDetectorBuilder

    if (DATA / "manifest.sha256").exists():
        restored = any(not (DATA / name).exists() for name in MANIFESTS[:2])
        if restored:
            restore_manifests()
        missing = [r for n in MANIFESTS[:2] for r in rows(DATA / n) if not (ROOT/r["image_path"]).exists()]
        if missing and not restored:
            index_pages()
        for r in missing:
            path = ROOT / r["image_path"]
            atomic(path, (ROOT / ".work/pages" / path.name).read_bytes())
        return verify()
    pages, package = index_pages()
    detector = LanguageDetectorBuilder.from_all_languages().with_low_accuracy_mode().build()
    os.environ["OMP_THREAD_LIMIT"] = "1"
    dev, evaluation, audit_log, hashes = [], [], [], set()
    dev_groups = set()
    manual = DATA / "screen_exclusions.json"
    excluded = read(manual) if manual.exists() else {}
    with ProcessPoolExecutor(max_workers=4) as workers:
        for start in range(0, len(pages), 24):
            batch = pages[start:start+24]
            for page, ocr in zip(batch, workers.map(ocr_page, batch)):
                reason = screen(detector, page, ocr)
                key, group = page["sample_id"], page["source_group"]
                phash = int(page["dhash256"], 16)
                if key in excluded:
                    reason = excluded[key]
                if group in dev_groups:
                    reason = "source document reserved for development"
                if any((phash ^ old).bit_count() <= 8 for old in hashes):
                    reason = "near-duplicate page"
                audit_log.append({"sample_id": key, "image_sha256": page["image_sha256"],
                                  "decision": reason, "ocr_confidence": ocr["mean_ocr_confidence"],
                                  "ocr_words": len(ocr["page_text"].split())})
                if reason != "English":
                    continue
                hashes.add(phash)
                p = DATA / "images" / f"{page['image_sha256']}.{page['ext']}"
                atomic(p, (ROOT / ".work/pages" / p.name).read_bytes())
                record = {**page, "image_path": rel(p), "language": "English", "language_method":
                          "Full-page English OCR and page, question, line and paragraph language screening"}
                if len(dev) < 20:
                    dev.append(record)
                    dev_groups.add(group)
                else:
                    evaluation.append(record)
                if len(evaluation) == 200:
                    break
            if len(evaluation) == 200:
                break
    if len(dev) != 20 or not evaluation:
        raise ValueError("insufficient screened pages for development and evaluation")
    jsonl(DATA / MANIFESTS[0], dev)
    jsonl(DATA / MANIFESTS[1], evaluation)
    jsonl(DATA / "language_audit.jsonl", audit_log)
    write(DATA / MANIFESTS[2], {"source": sources["dataset"], **package, "seed": SEED,
          "split": "Project-defined subsets of validation; UCSF document-disjoint",
          "source_question_id": "Unavailable as a separate column; packaged index retained verbatim",
          "selection": "Minimum seeded SHA-256 per page, then round-robin by first question type in seeded image order. First 20 eligible pages from distinct documents form development.",
          "near_duplicates": "Exclude selected-page 256-bit horizontal dHash distances <= 8",
          "image_bytes": "Decoded packaged base64 without re-encoding. Original scan resolution unverified.",
          "screen": "Tesseract eng PSM_AUTO on the entire packaged page. At least 20 words and mean confidence 72. Lingua all languages, low accuracy mode; require English for page, question and substantive lines/paragraphs. Ambiguous items excluded.",
          "language_audit_sha256": file_hash(DATA / "language_audit.jsonl"),
          "screen_exclusions": excluded, "dev_n": len(dev), "eval_n": len(evaluation),
          "screen_counts": dict(Counter(r["decision"] for r in audit_log))})
    (DATA / "manifest.sha256").write_text("".join(f"{file_hash(DATA/n)}  {n}\n" for n in MANIFESTS))
    return verify()


def verify():
    signatures = (DATA / "manifest.sha256").read_text().splitlines()
    if [line.split("  ")[1] for line in signatures] != MANIFESTS:
        raise ValueError("incomplete manifest hash inventory")
    for line in signatures:
        expected, name = line.split("  ")
        if file_hash(DATA / name) != expected:
            raise ValueError(f"frozen file changed: {name}")
    dev, evaluation = (rows(DATA / n) for n in MANIFESTS[:2])
    selection = read(DATA / "selection.json")
    if len(dev)!=20 or len(evaluation)!=selection["eval_n"] or not 0<len(evaluation)<=200:
        raise ValueError("unexpected workload cardinality")
    if file_hash(DATA/"language_audit.jsonl")!=selection["language_audit_sha256"]:
        raise ValueError("language audit changed")
    if {r["source_group"] for r in dev} & {r["source_group"] for r in evaluation}:
        raise ValueError("source document leakage")
    all_pages = dev + evaluation
    keyed(all_pages)
    if len({r["image_sha256"] for r in all_pages}) != len(all_pages):
        raise ValueError("repeated page")
    for r in all_pages:
        if file_hash(ROOT / r["image_path"]) != r["image_sha256"] or digest(r["question"].encode()) != r["question_sha256"] or r["language"] != "English":
            raise ValueError(f"invalid input {r['sample_id']}")
    return {"dev": len(dev), "eval": len(evaluation), "evaluation_documents": len({r["source_group"] for r in evaluation}),
            "manifest_sha256": file_hash(DATA / "manifest.sha256")}
