"""Acquire the immutable public candidate and check both Git and LFS object identities."""
import hashlib
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from bench.files import file_hash, write

MODEL = "mbehr90/Qwen3-VL-8B-Instruct-nvfp4"
REVISION = "16341fefb0fc7c5d99767866e9c99af56de895a0"


def acquire(campaign):
    dest = campaign/"provenance"
    dest.mkdir(exist_ok=True)
    info = HfApi(token=False).model_info(MODEL, revision=REVISION, files_metadata=True)
    assert info.sha == REVISION
    files = {s.rfilename: {"size": s.size, "git_blob": s.blob_id, "lfs_sha256": s.lfs.sha256 if s.lfs else None}
             for s in info.siblings}
    write(dest/"remote.json", {"id": MODEL, "revision": info.sha, "license": info.card_data.get("license"),
          "card_metadata": info.card_data.to_dict(), "files": files, "url": f"https://huggingface.co/{MODEL}/tree/{REVISION}",
          "base_weight_revision": "unknown"})
    print(f"Fetching {len(files)} immutable files, {sum(f['size'] for f in files.values()):,} bytes", flush=True)
    path = Path(snapshot_download(repo_id=MODEL, revision=REVISION, token=False, max_workers=3))
    assert path.name == REVISION
    for name, entry in files.items():
        item = path/name
        assert item.stat().st_size == entry["size"], name
        sha = file_hash(item)
        if entry["lfs_sha256"]:
            assert sha == entry["lfs_sha256"], name
        else:
            assert hashlib.sha1(f"blob {entry['size']}\0".encode()+item.read_bytes()).hexdigest() == entry["git_blob"], name
            (dest/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(item,dest/name)
        entry["sha256"] = sha
    write(dest/"snapshot.json", {"id": MODEL, "revision": REVISION, "path": str(path), "files": files})
    print(f"Verified {path}", flush=True)


if __name__ == "__main__":
    acquire(Path(sys.argv[1]).resolve())
