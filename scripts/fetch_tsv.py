"""Resumable range transfer for the public OpenCompass storage object."""
import concurrent.futures
import hashlib
import shutil
import subprocess
from pathlib import Path

URL = "https://opencompass.oss-cn-shanghai.aliyuncs.com/utils/VLMEval/DocVQA_VAL.tsv"
SIZE = 631032770
MD5 = "d5ee77e1926ff10690d469c56b73eabf"
ROOT = Path(__file__).resolve().parents[1]
cache = ROOT / ".work/transfer"


def fetch(span):
    start, end = span
    path = cache / f"{start}-{end}"
    if path.exists() and path.stat().st_size == end - start + 1:
        return path
    for attempt in range(12):
        have = path.stat().st_size if path.exists() else 0
        remaining = end-start+1-have
        if remaining == 0:
            return path
        if remaining < 0:
            raise ValueError(f"oversized cached range {path}")
        with path.open("ab") as out:
            subprocess.run(["curl","--silent","--fail","--max-time","18","--max-filesize",str(remaining),
                            "--range",f"{start+have}-{end}",URL],stdout=out)
    if path.stat().st_size != end-start+1:
        raise TimeoutError(f"retry to resume unfinished range {start}-{end}")
    return path


def main():
    cache.mkdir(parents=True, exist_ok=True)
    target = ROOT / "data/raw/DocVQA_VAL.tsv"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
                raise ValueError("checksum mismatch for existing TSV")
        return
    chunk = 512 << 10
    spans = [(s, min(s + chunk, SIZE) - 1) for s in range(0, SIZE, chunk)]
    partial = target.with_suffix(".tsv.part")
    if partial.exists():
        with partial.open("rb") as f:
            for start, end in spans:
                block = f.read(end - start + 1)
                if len(block) < end - start + 1:
                    break
                (cache / f"{start}-{end}").write_bytes(block)
    staging = cache / "verified.tsv"
    with concurrent.futures.ThreadPoolExecutor(20) as pool, staging.open("wb") as out:
        for path in pool.map(fetch, spans):
            with path.open("rb") as part:
                shutil.copyfileobj(part, out)
    with staging.open("rb") as f:
        actual = hashlib.file_digest(f, "md5").hexdigest()
    if actual != MD5:
        raise ValueError(f"registry checksum mismatch: {actual}")
    staging.replace(target)
    print(f"Verified {SIZE} bytes, MD5 {actual}")


if __name__ == "__main__":
    main()
