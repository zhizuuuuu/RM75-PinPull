"""Browser-friendly proxies of all original frames. No inference or motion."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
import re

VIEWS = ('left', 'hand', 'right')


def sessions(root):
    paths = [d for d in sorted(Path(root).rglob("events.jsonl"))
             if "_run_" in d.parent.name and any(d.parent.glob("*_observation.npz"))]
    names = [d.parent.name for d in paths]
    if not names or len(names) != len(set(names)) or any(
            not re.fullmatch("[A-Za-z0-9_-]+", name) for name in names):
        raise ValueError("No runs with observations, unsafe or duplicate session names")
    return [p.parent for p in paths]


def encode(job):
    folder, camera, media = job
    src = folder / "video" / (camera + "_camera.mp4")
    with src.with_name(src.stem + "_frames.csv").open(encoding='utf-8-sig') as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    dest = media / folder.name / (camera + ".webm")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    # Keep the frame index identical even on cameras that started late.
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-threads", "2",
        "-i", str(src), "-an", "-vf", "scale=640:-2,settb=1/30,setpts=N",
        "-vsync", "0", "-threads", "2", "-c:v", "libvpx",
        "-deadline", "realtime", "-cpu-used", "7", "-g", "10",
        "-b:v", "900k", "-crf", "15", str(dest)], check=True)
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams",
        "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets,r_frame_rate",
        "-of", "json", str(dest)]))["streams"][0]
    if int(info["nb_read_packets"]) != count or info["r_frame_rate"] != "30/1":
        raise ValueError(f"Preview index mismatch {dest} {count} {info}")
    print(folder.name, camera, count, flush=True)


def build(root, output):
    folder = Path(output) / "media"
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [(d, c, folder) for d in sessions(root) for c in VIEWS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(encode, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build(args.logs, args.out)
