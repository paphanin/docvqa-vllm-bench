import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
report = json.loads((root / "artifacts/setup/install.json").read_text(encoding="utf-8"))
entries = []
for item in report["install"]:
    info = item["download_info"]
    url = info["url"]
    entries.append({"name":item["metadata"]["name"],"version":item["metadata"]["version"],
                    "wheel":unquote(urlsplit(url).path.rsplit("/",1)[-1]),"url":url,
                    "sha256":info["archive_info"]["hashes"]["sha256"]})
entries.sort(key=lambda x:x["name"].lower())
if not any(r["name"]=="vllm" and r["version"]=="0.34.0" for r in entries):
    raise ValueError("requires a full, fresh installation report")
(root/"configs/wheels.json").write_text(json.dumps({"environment":report["environment"],"packages":entries},indent=2)+"\n")
(root/"configs/runtime-requirements.txt").write_text("".join(
    f"{r['name']}=={r['version']} --hash=sha256:{r['sha256']}\n" for r in entries))
