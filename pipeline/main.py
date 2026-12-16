"""컴퓨터 비전 과제 2.2. 실행 예시: python main.py --detector harris"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detection import detect
from description import describe
from matching import lowe_ratio_test, draw_matches
from homography import ransac
from chaining import chain_homographies, canvas_geometry
from warping import inverse_warp, forward_warp
from blending import blend, crop_valid_rows


HERE = Path(__file__).resolve().parent
SET1 = HERE.parent / "data" / "Set1_frames"
FRAME_NAMES = [f"frame_{i:03d}.jpg" for i in range(4)]


def read_set1(folder):
    """이름 순서가 촬영 순서다. 네 장 중 한 장이라도 없으면 중단한다."""
    images = []
    for name in FRAME_NAMES:
        path = folder / name
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"사진을 읽을 수 없습니다. {path}")
        images.append(image)
    return images


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"저장 실패. {path}")


def extract(image, detector):
    """1~2. 사진 한 장에서 좌표와 128차원 기술자를 한 번만 계산한다."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pyramid, keypoints = detect(gray, detector)
    return describe(pyramid, keypoints)


def fit_pair(i, images, features, output, args):
    """3~4. i번째 사진에서 i+1번째 사진으로 보내는 H를 구한다."""
    name = f"{i:03d}_{i+1:03d}"
    xy1, desc1 = features[i]
    xy2, desc2 = features[i + 1]
    pairs, _, distances = lowe_ratio_test(desc1, desc2, args.ratio)
    if len(pairs) < 4:
        raise ValueError(f"{name} 매칭이 {len(pairs)}쌍뿐입니다. 최소 4쌍이 필요합니다.")
    src = xy1[pairs[:, 0]]
    dst = xy2[pairs[:, 1]]
    d1, d2 = distances[pairs[:, 0]].T
    ratio = d1 / d2

    H, mask, error = ransac(src, dst, iterations=args.iterations,
                            threshold=args.threshold, seed=args.seed + i)
    # 화면에 표시되는 선의 개수와 관계없이 RANSAC에는 모든 매칭을 사용했다.
    view = draw_matches(images[i], images[i+1], src[mask], dst[mask],
                        ratio[mask], args.lines)
    save_image(output / f"matches_{name}.jpg", view)
    table = np.column_stack((src, dst, d1, d2, ratio, error, mask))
    np.savetxt(output / f"pairs_{name}.csv", table, delimiter=",",
               header="x1,y1,x2,y2,d1,d2,ratio,error_px,inlier", comments="",
               fmt=["%.0f"]*4 + ["%.8f"]*4 + ["%d"])

    stats = {
        "pair": [i, i+1], "matches": len(pairs), "inliers": int(mask.sum()),
        "inlier_ratio": float(mask.mean()), "mean_inlier_error_px": float(error[mask].mean()),
        "H_to_next": H.tolist(),
    }
    print(f"  {i} → {i+1}  매칭 {len(pairs)}쌍, 인라이어 {mask.sum()}쌍, "
          f"평균 인라이어 오차 {error[mask].mean():.2f} px", flush=True)
    return H, stats


def compose(images, shape, matrices, order, warp):
    """한 장씩 워핑한 뒤 바로 합쳐서 메모리에는 현재 합성본과 새 프레임만 둔다."""
    panorama = np.zeros((*shape, 3), dtype=np.float32)
    coverage = np.zeros(shape, dtype=bool)
    for i in order:
        warped, mask = warp(images[i], matrices[i], shape)
        panorama, coverage = blend(panorama, coverage, warped, mask)
    return np.rint(panorama).astype(np.uint8), coverage


def render(images, transforms, output, reference):
    """5~7. 동일한 좌표계에서 두 워핑 방식을 실행하고 겹치는 곳을 혼합한다."""
    shape, matrices, order = canvas_geometry(images, transforms, reference)
    inverse, covered = compose(images, shape, matrices, order, inverse_warp)
    forward, filled = compose(images, shape, matrices, order, forward_warp)
    panorama, (top, bottom) = crop_valid_rows(inverse, covered)
    save_image(output / "panorama.png", panorama)
    save_image(output / "forward.png", forward[top:bottom])

    # 같은 영역에서 역방향으로는 유효하지만 정방향에서 비어 있는 픽셀만 센다.
    holes = int((covered & ~filled)[top:bottom].sum())
    print(f"  파노라마 {panorama.shape[1]} × {panorama.shape[0]}, 정방향 빈 픽셀 {holes:,}개")

    # 원본의 모서리까지 보존한 전체 투영본도 남긴다. 외곽의 빈 부분은 검은색이다.
    full_shape, full_matrices, order = canvas_geometry(images, transforms, reference, full=True)
    full, _ = compose(images, full_shape, full_matrices, order, inverse_warp)
    save_image(output / "panorama_full.png", full)
    crop_shift = np.array([[1, 0, 0], [0, 1, -top], [0, 0, 1]])
    return {
        "width": panorama.shape[1], "height": panorama.shape[0],
        "forward_holes": holes, "full_width": full_shape[1], "full_height": full_shape[0],
        "blend_order": order, "H_to_panorama": [(crop_shift @ H).tolist() for H in matrices],
        "H_to_full": [H.tolist() for H in full_matrices],
    }


def run(args):
    output = args.output / args.detector
    images = read_set1(args.input)
    output.mkdir(parents=True, exist_ok=True)
    features = []
    print(f"1~2. {args.detector.upper()} 검출과 SIFT 기술자 계산", flush=True)
    for name, image in zip(FRAME_NAMES, images):
        xy, descriptors = extract(image, args.detector)
        features.append((xy, descriptors))
        print(f"  {name}  {len(xy)}개", flush=True)

    print("3~4. 인접한 세 쌍의 매칭과 호모그래피 추정", flush=True)
    pairwise, pairs = [], []
    for i in range(len(images) - 1):
        H, stats = fit_pair(i, images, features, output, args)
        pairwise.append(H)
        pairs.append(stats)

    print(f"5~7. 기준 {FRAME_NAMES[args.reference]}에 맞춰 워핑과 블렌딩", flush=True)
    transforms = chain_homographies(pairwise, args.reference)
    result = render(images, transforms, output, args.reference)
    stats = {
        "frames": FRAME_NAMES, "detector": args.detector, "reference": args.reference,
        "keypoint_counts": [len(xy) for xy, _ in features], "ratio": args.ratio,
        "ransac_threshold_px": args.threshold, "iterations": args.iterations,
        "seed": args.seed, "pairs": pairs, "H_to_reference": [H.tolist() for H in transforms],
        "output": result,
    }
    (output / "summary.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"저장 위치  {output}")
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Set1 사진 네 장으로 파노라마를 합성합니다.")
    parser.add_argument("--input", type=Path, default=SET1, help="frame_000~003.jpg 폴더")
    parser.add_argument("--output", type=Path, default=HERE.parent / "results" / "panorama", help="검출기별 결과의 상위 폴더")
    parser.add_argument("--detector", choices=["harris", "sift"], default="harris")
    parser.add_argument("--reference", type=int, choices=range(4), default=1, help="기준 사진 번호")
    parser.add_argument("--ratio", type=float, default=0.75, help="Lowe 거리비 임계값")
    parser.add_argument("--iterations", type=int, default=1000, help="RANSAC 반복 수")
    parser.add_argument("--threshold", type=float, default=3.0, help="인라이어 기준 거리(px)")
    parser.add_argument("--seed", type=int, default=42, help="첫 쌍의 난수 시드")
    parser.add_argument("--lines", type=int, default=40, help="매칭 그림의 최대 선 수, 0이면 전체")
    args = parser.parse_args()
    if not (0 < args.ratio < 1 and 0 < args.threshold < np.inf and args.iterations > 0
            and args.lines >= 0 and args.seed >= 0):
        parser.error("거리비는 0~1 사이, 반복 수와 거리는 양수, 선 수와 시드는 0 이상이어야 합니다.")
    return args


if __name__ == "__main__":
    run(parse_args())
