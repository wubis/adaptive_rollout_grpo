"""Run inside the named Colab session before transferring the experiment bundle."""

import subprocess
import sys


def setup():
    print(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], text=True
        )
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers==4.57.6",
            "peft==0.17.1",
        ],
        check=True,
    )
    from huggingface_hub import snapshot_download

    print(
        snapshot_download(
            "Qwen/Qwen2.5-Math-1.5B",
            revision="4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2",
            allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"],
        )
    )


setup()
