"""Download the official InSwapper model in byte ranges."""
import concurrent.futures
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "models"
URL = "https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx"
SIZE = 554253681
CHUNK = 32 * 1024 * 1024


def fetch(index):
    start = index * CHUNK
    end = min(start + CHUNK, SIZE) - 1
    part = ROOT / f"swap_chunk_{index:02}.part"
    if part.exists() and part.stat().st_size == end - start + 1:
        return part
    expected = end - start + 1
    if part.exists() and part.stat().st_size > expected:
        part.unlink()
    for attempt in range(20):
        size = part.stat().st_size if part.exists() else 0
        if size == expected:
            print(f"Downloaded part {index + 1}", flush=True)
            return part
        temp = ROOT / f"swap_transfer_{index:02}.part"
        subprocess.run(["curl.exe", "-L", "--fail", "--silent", "--show-error",
                        "--max-time", "180", "--range", f"{start + size}-{end}",
                        "--output", str(temp),
                        f"{URL}?chunk={index}-{time.time_ns()}"])
        if temp.exists():
            received = temp.stat().st_size
            if 0 < received <= expected - size:
                with part.open("ab") as target, temp.open("rb") as source:
                    shutil.copyfileobj(source, target)
            temp.unlink()
    raise RuntimeError(f"Could not finish chunk {index}")


def main():
    ROOT.mkdir(exist_ok=True)
    output = ROOT / "inswapper_128.onnx"
    if output.exists() and output.stat().st_size == SIZE:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(fetch, range((SIZE + CHUNK - 1) // CHUNK)))
    temporary = ROOT / "inswapper_joined.part"
    with temporary.open("wb") as target:
        for part in parts:
            with part.open("rb") as source:
                shutil.copyfileobj(source, target)
    if temporary.stat().st_size != SIZE:
        raise RuntimeError("Unexpected model size")
    temporary.replace(output)
    for part in parts:
        part.unlink()


if __name__ == "__main__":
    main()
