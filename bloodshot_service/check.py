#!/usr/bin/env python3
"""Send the sample takes to a running service and save what comes back as videos (needs ffmpeg).

    python3 check.py [--server http://127.0.0.1:8765] [--out folder] [sample ...]
"""

import argparse
import gzip
import json
import subprocess
import time
import urllib.error
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent


def array(archive, name):
    data = archive.read(name)
    return data[10 + int.from_bytes(data[8:10], "little"):]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:8765")
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("samples", nargs="*", default=sorted(p.name.split(".")[0] for p in (HERE / "samples").glob("*.json.gz")))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for name in args.samples:
        body = gzip.decompress((HERE / "samples" / f"{name}.json.gz").read_bytes())
        take, began = json.loads(body), time.time()
        try:
            answer = opener.open(urllib.request.Request(args.server + "/previs", data=body), timeout=900).read()
        except urllib.error.HTTPError as error:
            print(f"{name}: FAILED {error.code} {error.read().decode('utf-8', 'replace')}")
            continue
        spent = time.time() - began
        with zipfile.ZipFile(BytesIO(answer)) as archive:
            frames, meta = array(archive, "frames.npy"), json.loads(array(archive, "meta.npy"))
        target = args.out / f"{name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{take['width']}x{take['height']}",
                        "-r", str(take["fps"]), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(target)], input=frames, check=True)
        print(f"{name}: OK {spent:.1f} s, {len(frames) // (take['width'] * take['height'] * 3)} frames, {target}")
        for note in meta["notes"]:
            print("   " + note)


if __name__ == "__main__":
    main()
