"""Verify pinned checkpoint files and distinguish semantic from byte differences."""
from pathlib import Path

from huggingface_hub import snapshot_download

from .acquire import RAW, get_models
from .files import ART, CONFIG, file_hash, read, write


def main():
    models = get_models()
    hashes = {}
    for variant, source in models.items():
        snap = Path(snapshot_download(repo_id=source["id"], revision=source["revision"],
                                      allow_patterns=list(source["files"]), token=False))
        actual = {name:file_hash(snap/name) for name in source["files"]}
        for name,h in actual.items():
            declared = source["files"][name]
            if h != declared.get("sha256",declared.get("expected_sha256")):
                raise ValueError(f"checkpoint mismatch: {variant}/{name}")
        write(ART/"setup"/f"{variant}-verified-snapshot.json",{"path":str(snap),"sha256":actual})
        hashes[variant] = actual
    names = set.intersection(*(set(v) for v in hashes.values()))
    compare = {name:{"bytes_equal":hashes["B0"][name]==hashes["Q1"][name],
                     "json_equal":read(RAW/"models/B0"/name)==read(RAW/"models/Q1"/name)}
               for name in sorted(names) if name.endswith(".json")}
    configs = [read(RAW/"models"/v/"config.json") for v in ("B0","Q1")]
    info = {"sources":{v:{k:s[k] for k in ("id","revision")} for v,s in models.items()},
            "metadata":compare, "architectures":[c["architectures"] for c in configs],
            "text_configs_match":configs[0]["text_config"]==configs[1]["text_config"],
            "vision_configs_match":configs[0]["vision_config"]==configs[1]["vision_config"],
            "quantization":configs[1]["quantization_config"],
            "generation_defaults":{v:read(RAW/"models"/v/"generation_config.json") for v in models},
            "special_token_ids":{v:{k:c.get(k) for k in ("image_token_id","vision_start_token_id","vision_end_token_id")}
                                 for v,c in zip(("B0","Q1"),configs)}}
    write(CONFIG/"model_identity.json",info)
    print("Both pinned model snapshots passed SHA-256 verification.")


if __name__ == "__main__":
    main()
