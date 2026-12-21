import ast
import hashlib
import shutil
import urllib.request
from pathlib import Path

from .files import ART, DATA, MODELS, ROOT, TOOLKIT, atomic, file_hash, read, write


RAW = DATA / "raw"
REGISTRY_URL = "https://opencompass.openxlab.space/utils/VLMEval/DocVQA_VAL.tsv"
STORAGE_URL = "https://opencompass.oss-cn-shanghai.aliyuncs.com/utils/VLMEval/DocVQA_VAL.tsv"
MD5 = "d5ee77e1926ff10690d469c56b73eabf"
TESS_REV = "87416418657359cb625c412a48b6e1d6d41c29bd"
TESS_HASH = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
UPSTREAM = {
    "vlmeval/dataset/image_vqa.py": "7d0ce25062cde9bb2c5e938fc497b0e09c1a8e9517895a92f3007de3fe06f712",
    "vlmeval/dataset/utils/vqa_eval.py": "c04e0a1cad29cd8caa786ea1a96d2d945630304d756d1bba234b36e66c83f06d",
    "vlmeval/smp/misc.py": "407ec5eaaf84227368365c6c7c93725166becfe755ed6a24eb93260d65464258",
    "LICENSE": "5f0538b314b13e062d1fed3991ec1868cc71c49d0838cd7bc6ef563be06a5ad3",
}


def retrieve(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".download")
    with urllib.request.urlopen(url, timeout=120) as remote, tmp.open("wb") as out:
        shutil.copyfileobj(remote, out, 1 << 20)
    tmp.replace(path)


def get_checked(url, path, expected, algo="sha256"):
    if not path.exists():
        retrieve(url, path)
    actual = file_hash(path, algo)
    if actual != expected:
        raise ValueError(f"{path} {algo}={actual}, expected {expected}")


def validate_registry():
    tree = ast.parse((RAW / "vlmeval/image_vqa.py").read_text())
    values = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict):
            for key, val in zip(node.value.keys, node.value.values):
                if isinstance(key, ast.Constant) and key.value == "DocVQA_VAL":
                    values[ast.unparse(node.targets[0])] = ast.literal_eval(val)
    if values.get("DATASET_URL") != REGISTRY_URL or values.get("DATASET_MD5") != MD5:
        raise ValueError(f"pinned registry mismatch: {values}")


def pinned_source():
    for name, expected in UPSTREAM.items():
        get_checked(f"https://raw.githubusercontent.com/open-compass/VLMEvalKit/{TOOLKIT}/{name}",
                    RAW / "vlmeval" / Path(name).name, expected)
    validate_registry()
    get_checked(f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/{TESS_REV}/eng.traineddata",
                RAW / "tessdata/eng.traineddata", TESS_HASH)
    path = RAW / "DocVQA_VAL.tsv"
    staging = RAW / "DocVQA_VAL.tsv.part"
    if not path.exists() and staging.exists() and file_hash(staging, "md5") == MD5:
        staging.replace(path)
    get_checked(STORAGE_URL, path, MD5, "md5")
    lock = ROOT / "sources.json"
    sha = file_hash(path)
    if lock.exists() and read(lock)["dataset"]["sha256"] != sha:
        raise ValueError("dataset SHA-256 differs from frozen source")
    return {"name": "DocVQA_VAL", "split": "validation", "registry_url": REGISTRY_URL,
            "download_url": STORAGE_URL, "size": path.stat().st_size, "md5": MD5, "sha256": sha}


def get_models():
    models = {}
    for variant, (repo, revision) in MODELS.items():
        meta = RAW / "models" / variant
        listing = meta / "hub-revision.json"
        if not listing.exists():
            retrieve(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true", listing)
        info = read(listing)
        if info["sha"] != revision:
            raise ValueError(f"Hub revision differs for {repo}")
        files = {}
        for item in info["siblings"]:
            name = item["rfilename"]
            if name.endswith(".safetensors"):
                files[name] = {"size": item["size"], "expected_sha256": item["lfs"]["sha256"]}
            elif name.endswith((".json", ".txt", ".jinja")) and "/" not in name:
                path = meta / name
                if not path.exists():
                    retrieve(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", path)
                content = path.read_bytes()
                blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                if blob != item["blobId"]:
                    raise ValueError(f"local metadata differs from Hub blob: {repo}/{name}")
                files[name] = {"size": len(content), "sha256": file_hash(path)}
        models[variant] = {"id": repo, "revision": revision, "url": f"https://huggingface.co/{repo}/tree/{revision}",
                           "files": files}
    return models


def acquire():
    dataset = pinned_source()
    models = get_models()
    result = {"dataset": dataset, "task": "https://site.docvqa.org/datasets/docvqa",
              "terms": "https://rrc.cvc.uab.es/?ch=17", "model_license": "Apache-2.0",
              "vlmevalkit": {"commit": TOOLKIT, "sha256": UPSTREAM}, "models": models,
              "vllm": {"version": "0.34.0", "commit": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"},
              "tessdata_fast": {"revision": TESS_REV, "eng_sha256": TESS_HASH}}
    write(ROOT / "sources.json", result)
    return result
