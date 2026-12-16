"""표 10과 두 역방향 경로를 직접 검산한다. 원본 이미지와 제출 코드는 변경하지 않는다."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
HARRIS = "--harris" in sys.argv[1:]
DETECTOR = "harris" if HARRIS else "sift"
RESULTS = ROOT / "results" / ("harris" if HARRIS else "sift")
OUT = HERE.parent / "harris" if HARRIS else HERE
sys.path.insert(0, str(EXP))
import shared as s


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(name, rows):
    with (OUT / (("E5_" if HARRIS else "") + name)).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

from unittest.mock import patch
import E5
import warping


def verify_black():
    # 0을 미기록으로 세지 않는지, 96행 타일을 넘어가도 유지되는지 확인한다.
    for shape in [(97, 13), (97, 13, 3)]:
        black = np.zeros(shape, np.uint8)
        result, valid = warping.inverse_warp(black, np.eye(3), shape[:2])
        np.testing.assert_array_equal(result, black)
        np.testing.assert_array_equal(valid, np.ones(shape[:2], bool))
    for _, result, valid, holes in E5.compare(np.zeros((97, 13), np.uint8), np.eye(3),
                                               inverse_only=True):
        if not valid.all() or holes.any() or result.any():
            raise ValueError("검은색 화소 판정 실패")


def run():
    verify_black()
    old_data = [] if HARRIS else read_rows(HERE/"sift_skip_1.csv")
    old_by_key = {(r["pair"], r["test"]): r for r in old_data}
    saved = {(r["pair"], r["warp"]): r for r in read_rows(RESULTS/"E5/table.csv")}
    meta = s.read_json(ROOT/"results/panorama"/DETECTOR/"summary.json")
    output = []
    write = warping.write_samples
    for i, pair in enumerate(s.PAIRS):
        image = s.gray(s.image(i))
        H = np.asarray(meta["pairs"][i]["H_to_next"])
        target = None
        for skip in (False, True):
            offset = 0
            skipped = 0

            def controlled_write(tile, valid, samples):
                # 최근접은 전체, 쌍선형은 96행 단위로 쓰므로 실제 출력 행을 추적한다.
                nonlocal offset, skipped
                row, col = target
                if offset <= row < offset + len(valid):
                    local = row-offset
                    if not valid[local, col]:
                        raise ValueError("누락시킬 위치가 투영 영역 밖입니다.")
                    keep = valid.copy()
                    keep[local, col] = False
                    write(tile, keep, samples[keep[valid]])
                    skipped += 1
                else:
                    write(tile, valid, samples)
                offset += len(valid)

            with patch.object(warping, "write_samples", controlled_write if skip else write):
                for method, result, inside, holes in E5.compare(image, H, inverse_only=True):
                    reference = saved[pair, method]
                    if int(inside.sum()) != int(reference["inside"]):
                        raise ValueError("투영 영역이 표 10과 다릅니다.")
                    if not skip and int(holes.sum()) != int(reference["holes"]):
                        raise ValueError("정상 출력이 표 10과 다릅니다.")
                    if target is None:
                        # 종전 검산과 같은 방법으로 첫 번째 방식에서 좌표 하나를 정한다.
                        indices = np.flatnonzero(inside & (result != 0))
                        target = np.unravel_index(indices[(len(indices)-1)//2], inside.shape)
                    expected = np.zeros_like(inside)
                    if skip:
                        expected[target] = True
                        if skipped != 1 or offset != len(inside):
                            raise ValueError("기록 생략이 한 번 수행되지 않았습니다.")
                    np.testing.assert_array_equal(holes, expected)
                    before = int((inside & ~inside).sum())
                    test = "controlled_skip" if skip else "normal"
                    row, col = target
                    entry = dict(pair=pair, warp=method, test=test, inside=int(inside.sum()),
                                 intentionally_skipped=int(skip), original_rule_holes=before,
                                 corrected_rule_holes=int(holes.sum()),
                                 first_skipped_output_x=int(col) if skip else "",
                                 first_skipped_output_y=int(row) if skip else "")
                    if not HARRIS and method == "I-nearest":
                        original = old_by_key[pair, test]
                        if any(str(entry[k]) != v for k, v in original.items()):
                            raise ValueError("이전 최근접 검산과 불일치")
                    output.append(entry)
                    print(pair, method, test, "기존", before, "수정", int(holes.sum()))
                    offset = skipped = 0
    if len(output) != 12:
        raise ValueError("검산 행 수가 다릅니다.")
    save_rows("comparison.csv", output)
    print("두 보간법 12조건과 검은색 입력 확인 완료.")


if __name__ == "__main__":
    run()
