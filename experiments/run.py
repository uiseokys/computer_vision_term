"""python experiments/run.py --experiment E1a 또는 --experiment all"""
import argparse
import os
import importlib
import time

CODES = ("E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9")


def main():
    parser = argparse.ArgumentParser(description="과제 2.3 비교 실험")
    parser.add_argument("--experiment", choices=(*CODES, "all"), default="all")
    parser.add_argument("--detector", choices=("harris", "sift"), default="harris",
                        help="E2~E9 검출기. E1a는 둘 다, E1b는 SIFT와 고정 스케일 대조.")
    args = parser.parse_args()
    os.environ["CV23_DETECTOR"] = args.detector
    import shared
    print("E2~E9 검출기:", shared.DETECTOR, "저장 폴더:", shared.OUTPUT, flush=True)
    names = CODES if args.experiment == "all" else [args.experiment]
    for name in names:
        print(f"시작  {name}", flush=True)
        start = time.monotonic()
        importlib.import_module(name).run()
        print(f"완료  {name}  {time.monotonic()-start:.1f}초", flush=True)


if __name__ == "__main__":
    main()
