"""Inspect the exact official cache wheels and prove which binary the native loader maps."""
import base64
import csv
import hashlib
import importlib.metadata as md
import importlib.util
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

from bench.files import atomic, file_hash, write

TARGET = "fp4_gemm_cutlass_sm120"
VERSION = "0.7.3+cu130"
NAMES = ("flashinfer-python", "flashinfer-cubin", "flashinfer-jit-cache", "flashinfer-jit-cache-sm120f")
VENV = Path(os.environ.get("DOCVQA_ENV") or Path.home() / ".venvs/docvqa-runtime-034").expanduser()


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        if tag == "a" and dict(attrs).get("href"):
            self.urls.append(dict(attrs)["href"])


def cache_files():
    path = Path.home()/".cache/flashinfer/0.7.3/120f/cached_ops"/TARGET
    return {p.name: [p.stat().st_size, p.stat().st_mtime_ns, file_hash(p)]
            for p in sorted(path.glob("*")) if p.is_file() and p.name != "lock"}


def environment(d, label):
    import flashinfer.jit.env as env
    import torch
    info = {}
    for name, module in zip(NAMES, ("flashinfer", "flashinfer_cubin", "flashinfer_jit_cache", "flashinfer_jit_cache_sm120f")):
        spec = importlib.util.find_spec(module)
        try:
            version = md.version(name)
        except md.PackageNotFoundError:
            version = None
        info[name] = {"version": version, "module": module, "origin": spec.origin if spec else None}
    own = {k: md.version(k) for k in ("vllm", "torch", "flashinfer-python", "nvidia-cuda-runtime")}
    path = env.get_aot_path(TARGET)
    result = {"packages": info, "pinned": own, "python": sys.executable, "glibc": platform.libc_ver(),
              "torch_version": torch.__version__, "cuda_build": torch.version.cuda, "device": torch.cuda.get_device_name(),
              "capability": torch.cuda.get_device_capability(), "targets": sorted(env._target_cuda_architectures()),
              "providers": [{"id": p.provider_id, "version": p.version, "distribution": p.distribution,
                             "architectures": sorted(p.cuda_architectures), "has_target": TARGET in p.modules,
                             "cache_dir": str(p.jit_cache_dir)} for p in env.FLASHINFER_AOT_PROVIDERS],
              "target_path": str(path), "target_exists": path.is_file(), "jit_files": cache_files(),
              "version_check_override": os.environ.get("FLASHINFER_DISABLE_VERSION_CHECK")}
    write(d/f"{label}.json", result)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True).strip()+"\n"
    atomic(d/f"{label}-freeze.txt", freeze.encode())
    return result


def official(d, package):
    index = f"https://flashinfer.ai/whl/cu130/{package}/"
    page = urllib.request.urlopen(index, timeout=45).read()
    atomic(d/(package+"-index.html"), page)
    links = Links()
    links.feed(page.decode())
    candidates = []
    for href in links.urls:
        url = urllib.parse.urljoin(index, href)
        name = urllib.parse.unquote(urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1])
        if not name.endswith(".whl"):
            continue
        distribution, ver, _, tags = parse_wheel_filename(name)
        if str(ver) == VERSION and distribution == package and tags.intersection(sys_tags()):
            candidates.append((url, name))
    (url, name), = candidates
    path = d/name
    print(f"Fetching {url}", flush=True)
    if not path.is_file():
        remote, _ = urllib.parse.urldefrag(url)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(remote, timeout=90) as response, partial.open("wb") as out:
            length = response.headers.get("Content-Length")
            shutil.copyfileobj(response, out, 1 << 20)
        if length:
            assert partial.stat().st_size == int(length)
        partial.replace(path)
    sha = file_hash(path)
    fragments = urllib.parse.parse_qs(urllib.parse.urlsplit(url).fragment)
    if "sha256" in fragments:
        assert [sha] == fragments["sha256"]
    with zipfile.ZipFile(path) as z:
        members = z.namelist()
        atomic(d/(package+"-contents.txt"), ("\n".join(members)+"\n").encode())
        meta, = [m for m in members if m.endswith(".dist-info/METADATA")]
        atomic(d/(package+"-METADATA.txt"), z.read(meta))
        msg = BytesParser().parsebytes(z.read(meta))
        assert msg["Version"] == VERSION and msg["Name"].lower().replace("_","-") == package
        records, = [m for m in members if m.endswith(".dist-info/RECORD")]
        rec = {line[0]: line[1:] for line in csv.reader(io.StringIO(z.read(records).decode()))}
        artifacts = {}
        for member in members:
            if member.endswith("/"+TARGET+"/"+TARGET+".so"):
                data = z.read(member)
                digest = hashlib.sha256(data)
                assert rec[member] == ["sha256="+base64.urlsafe_b64encode(digest.digest()).decode().rstrip("="), str(len(data))]
                assert data[:4] == b"\x7fELF" and int.from_bytes(data[18:20],"little")==62
                artifacts[member] = {"bytes": len(data), "sha256": digest.hexdigest(), "elf_machine": "x86_64"}
            if member.endswith(("entry_points.txt","/jit_cache.py","/providers.py")) or member == "flashinfer_jit_cache/__init__.py":
                atomic(d/"contents"/member, z.read(member))
        item = {"package": package, "index": index, "url": url, "filename": name, "wheel_sha256": sha,
                "index_sha256": fragments.get("sha256"), "bytes": path.stat().st_size, "requires_dist": msg.get_all("Requires-Dist", []),
                "compatible_wheel_tag": True, "target_artifacts": artifacts}
        write(d/(package+".json"), item)
        print(f"{package}: {path.stat().st_size} bytes, {len(artifacts)} exact target artifacts", flush=True)
        return item


def load_proof(d):
    import flashinfer.jit.env as env
    from flashinfer.jit.gemm import gen_gemm_sm120_module_cutlass_fp4
    spec = gen_gemm_sm120_module_cutlass_fp4()
    assert spec.name == TARGET and spec.is_aot
    package = json.loads((d/"flashinfer-jit-cache-sm120f.json").read_text())
    lib = spec.get_library_path().resolve()
    provider, = env.get_aot_artifacts(TARGET)
    value, = package["target_artifacts"].values()
    assert lib == provider.path.resolve() and file_hash(lib) == value["sha256"]
    def maps():
        return [s for s in Path("/proc/self/maps").read_text().splitlines() if str(lib) in s]
    prior = maps()
    start = time.perf_counter_ns()
    module = spec.build_and_load()
    elapsed = time.perf_counter_ns()-start
    mapped = maps()
    assert not prior and mapped and module is not None
    assert cache_files() == json.loads((d/"before.json").read_text())["jit_files"]
    proof = {"module": spec.name, "is_aot": spec.is_aot, "provider": provider.provider_id, "path": str(lib),
             "sha256": file_hash(lib), "inode": lib.stat().st_ino, "before_maps": prior, "after_maps": mapped,
             "jit_files_unchanged": True, "loader_elapsed_ns": elapsed}
    write(d/"load-proof.json", proof)


def main():
    d = Path(sys.argv[1]).resolve()/"packages"
    assert Path(sys.prefix) == VENV
    d.mkdir(exist_ok=True, parents=True)
    if sys.argv[2] == "fetch":
        environment(d, "before")
        source = Path(importlib.util.find_spec("flashinfer").origin).parent
        for k in ("jit/core.py", "jit/env.py"):
            atomic(d/"loader-source"/k, (source/k).read_bytes())
        for package in NAMES[2:]:
            official(d, package)
    elif sys.argv[2] == "install":
        files = [json.loads((d/(p+".json")).read_text()) for p in NAMES[2:]]
        assert len(files[1]["target_artifacts"]) == 1
        assert all(file_hash(d/f["filename"]) == f["wheel_sha256"] for f in files)
        # Exact versions via the local wheel directory keep pip freeze portable.
        subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps","--find-links",str(d),
                        *(f"{r['package']}=={VERSION}" for r in files)], check=True)
    elif sys.argv[2] == "prove":
        after = environment(d, "after")
        before = json.loads((d/"before.json").read_text())
        assert after["pinned"] == before["pinned"] and not after["version_check_override"]
        def lines(label):
            return set((d/f"{label}-freeze.txt").read_text().splitlines())
        added = sorted(lines("after")-lines("before"))
        removed = sorted(lines("before")-lines("after"))
        write(d/"package-diff.json", {"added": added, "removed": removed})
        assert added == sorted(p+"=="+VERSION for p in NAMES[2:]) and not removed
        load_proof(d)


if __name__ == "__main__":
    main()
