"""Build a standalone Colab script from a clean, committed source tree."""

import argparse
import base64
import io
from pathlib import Path
import subprocess
import zipfile

from research.final_project.colab_stage import FILES


def build(path):
    files = FILES + [
        "research/requalification/overfit.py",
        "research/requalification/caps.py",
        "research/requalification/optimize.py",
        "research/requalification/evaluate.py",
        "research/requalification/validation_split.json",
    ]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            content = subprocess.check_output(["git", "show", f"{commit}:{name}"])
            if content != Path(name).read_bytes():
                raise ValueError(f"Uncommitted source {name}")
            archive.writestr(name, content)
    encoded = base64.b64encode(payload.getvalue()).decode()
    code = f"""import base64, io, os, sys, subprocess, time, zipfile
from pathlib import Path
from urllib.request import urlopen
root = Path("/content/requal")
root.mkdir(exist_ok=False)
os.chdir(root)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as z:
    z.extractall()
Path("commit.txt").write_text({commit!r})
try:
    subprocess.run([sys.executable,"-m","pip","install","-q","transformers==4.57.6","peft==0.17.1","math-verify[antlr4_13_2]==0.6.1"],check=True,timeout=240)
    source = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl"
    Path("train.jsonl").write_bytes(urlopen(source,timeout=60).read())
    env = dict(os.environ,USE_TF="0",PYTHONUNBUFFERED="1")
    subprocess.run([sys.executable,"-m","research.requalification.overfit","train.jsonl","out","--cap","1024","--hard"],env=env,check=True,timeout=4500)
finally:
    with zipfile.ZipFile("/content/overfit-evidence.zip","w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        z.write("commit.txt")
        for p in Path("out").glob("*"):
            if p.is_file(): z.write(p)
        cps = sorted(Path("out").glob("collection-[0-9]*"))
        if cps:
            for p in cps[-1].iterdir(): z.write(p)
    import hashlib
    print("ARCHIVE_SHA",hashlib.sha256(Path("/content/overfit-evidence.zip").read_bytes()).hexdigest(),flush=True)
"""
    path.write_text(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    build(parser.parse_args().path)
