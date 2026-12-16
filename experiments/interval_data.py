"""E7에서만 쓰는 전처리. 15, 30, 60은 모두 5의 배수이므로 원본 영상을 한 번만 읽는다."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from detection import detect  # noqa: E402
from description import describe  # noqa: E402


def frame_data():
    """수업 제공 추출기를 전용 임시 폴더에만 실행한다. 원래 Set1_frames는 건드리지 않는다."""
    video = ROOT / "data" / "Set1.MOV"
    frames = ROOT / "data" / "frames5"
    summary = frames / "summary.json"
    if not summary.is_file() or not all((frames / f"frame_{i:03d}.jpg").is_file() for i in range(155)):
        subprocess.run([sys.executable, str(ROOT / "provided" / "extract_frames.py"), str(video.relative_to(ROOT)),
                        "--set", "1", "--every", "5", "-o", str(frames.relative_to(ROOT))],
                       cwd=ROOT, check=True)
    info = json.loads(summary.read_text())
    ids = info["selection"]["chosen_src_frames"]
    assert ids == list(range(0, info["frames"], 5))
    return frames, info


def prepare(cache, detector="harris"):
    frames, info = frame_data()
    ids = info["selection"]["chosen_src_frames"]
    cache.mkdir(parents=True, exist_ok=True)
    features = {}
    for i, frame in enumerate(ids):
        img_path = frames / f"frame_{i:03d}.jpg"
        key = hashlib.sha256(img_path.read_bytes()).hexdigest()[:12]
        path = cache / f"desc_{detector}_{frame}_{key}.npz"
        if not path.exists():
            img = cv2.imread(str(img_path))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            xy, desc = describe(*detect(gray, detector))
            np.savez(path, xy=xy, desc=desc)
        features[frame] = path
        if i % 10 == 0:
            print(f"E7 특징점 계산  {i+1}/{len(ids)}", flush=True)
    return info, features


def load_features(path):
    with np.load(path) as arrays:
        return arrays["xy"], arrays["desc"]


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
