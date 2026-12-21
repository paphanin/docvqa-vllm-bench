"""Extract the three required metric functions and their dispatcher helper verbatim."""
import ast
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
src = root / "data/raw/vlmeval"
dst = root / "bench/upstream"
dst.mkdir(exist_ok=True)
parts = ["# Copyright (c) OpenMMLab. All rights reserved.\n"
         "# Partly adopted from GT-Vision-Lab/VQA, copyright 2014 Aishwarya Agrawal.\n"
         "# VLMEvalKit 79140a6eaff749f6298cf27e6907f0e68b778819. See LICENSE.\n"
         "import numpy as np"]
for filename, sha, names in [
    ("misc.py", "407ec5eaaf84227368365c6c7c93725166becfe755ed6a24eb93260d65464258", ["listinstr"]),
    ("vqa_eval.py", "c04e0a1cad29cd8caa786ea1a96d2d945630304d756d1bba234b36e66c83f06d",
     ["levenshtein_distance", "anls_compute", "hit_calculate"]),
]:
    data = (src / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"upstream source mismatch: {filename}")
    source = data.decode()
    functions = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    parts.extend(ast.get_source_segment(source, functions[name]) for name in names)
(dst / "docvqa.py").write_bytes(("\n\n\n".join(parts) + "\n").encode())
(dst / "LICENSE").write_bytes((src / "LICENSE").read_bytes())
