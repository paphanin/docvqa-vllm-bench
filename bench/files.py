import hashlib
import json
import os
import tempfile
import tarfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ART = ROOT / "artifacts"
CONFIG = ROOT / "configs"
MODELS = {
    "B0": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
    "Q1": ("Qwen/Qwen3-VL-8B-Instruct-FP8", "9cdc6310a8cb770ce18efaf4e9935334512aee45"),
}
TOOLKIT = "79140a6eaff749f6298cf27e6907f0e68b778819"


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path, algo="sha256"):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, algo).hexdigest()


def rel(path):
    return str(Path(path).relative_to(ROOT).as_posix())


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    os.replace(tmp, path)


def write(path, value):
    atomic(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def jsonl(path, values):
    atomic(path, b"".join(encode(value) + b"\n" for value in values))


def keyed(records):
    mapping = {}
    for record in records:
        key = record["sample_id"]
        if key in mapping:
            raise ValueError(f"duplicate sample ID {key}")
        mapping[key] = record
    return mapping


def run_dir(stage):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ART / "runs" / f"{stamp}-{stage}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def source_state():
    paths = sorted(list((ROOT / "bench").rglob("*.py")) + list((ROOT / "scripts").glob("*.*")))
    files = {rel(p): file_hash(p) for p in paths if p.is_file()}
    return {"sha256": digest(encode(files)), "files": files}


def reproduction_source(matrix_path):
    """Check the distributed code separately from the original measurement code."""
    lock = read(CONFIG / "reproduction.json")
    if (file_hash(matrix_path) != lock["matrix_sha256"]
            or source_state()["sha256"] != lock["source_sha256"]):
        raise ValueError("Source or matrix differs from the published reproduction lock")
    return lock["source_sha256"]


def archive_source():
    state = source_state()
    target = ART / "source" / (state["sha256"] + ".tar.gz")
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
            with tarfile.open(fileobj=tmp,mode="w:gz") as archive:
                for name in state["files"]:
                    archive.add(ROOT/name,arcname=name)
        os.replace(tmp.name,target)
    return {**state,"archive":rel(target)}
