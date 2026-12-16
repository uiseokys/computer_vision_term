"""추출 사진에서 비교점을 직접 지정한다. 알고리즘의 대응점은 표시하지 않는다.

python experiments/mark_points.py               E3 검증점: 인접 세 쌍, 5쌍씩
python experiments/mark_points.py --target E9   Set 2: 먼 배경, 지붕, 1 m 안의 인형에서 5쌍씩
python experiments/mark_points.py --target E7   360번과 끝 프레임 네 장의 같은 5점
"""
import argparse
import shutil
from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import shared as s

ANCHOR = 360                    # E7.py의 기준 프레임
ENDS = (720, 750, 765, 770)     # 공통 끝점과 간격 30, 15, 5의 마지막 프레임


def collect(left, right, name, titles, fixed=None):
    """같은 지점 5쌍을 클릭으로 받는다. fixed가 있으면 왼쪽 5점은 그대로 두고 오른쪽만 받는다."""
    images = (left, right)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout="constrained")
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img[:, :, ::-1])
        ax.set_title(title)
    for k, (x, y) in enumerate(fixed or []):
        axes[0].plot(x, y, marker="+", color="yellow", ms=12)
        axes[0].text(x+4, y-4, str(k+1), color="yellow")
    clicks, dots = [], []
    heading = fig.suptitle("")
    need = 5 if fixed else 10

    def side():
        return 1 if fixed else len(clicks) % 2

    def number():
        return len(clicks)+1 if fixed else len(clicks)//2+1

    def update():
        if len(clicks) == need:
            message = "Enter: accept     Backspace: undo"
        else:
            where = "RIGHT" if side() else "LEFT"
            message = f"Point {number()} of 5  /  click {where}    Backspace: undo"
        heading.set_text(f"{name}   {message}    Esc: cancel")
        fig.canvas.draw_idle()

    def pick(event):
        if getattr(fig.canvas.toolbar, "mode", "") or event.button != 1:
            return
        if len(clicks) >= need or event.inaxes is not axes[side()]:
            return
        ax = event.inaxes
        x, y = round(event.xdata), round(event.ydata)
        h, w = images[side()].shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        label = ax.text(x+4, y-4, str(number()), color="yellow")
        dot, = ax.plot(x, y, marker="+", color="yellow", ms=12)
        dots.append((label, dot))
        clicks.append([x, y])
        update()

    accepted = []

    def keypress(event):
        if event.key == "backspace" and clicks:
            clicks.pop()
            for artist in dots.pop():
                artist.remove()
            update()
        elif event.key == "enter" and len(clicks) == need:
            if fixed:
                accepted.extend([list(p)+q for p, q in zip(fixed, clicks)])
            else:
                accepted.extend([clicks[k]+clicks[k+1] for k in range(0, 10, 2)])
            plt.close(fig)
        elif event.key == "escape":
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", pick)
    fig.canvas.mpl_connect("key_press_event", keypress)
    update()
    plt.show()
    if not accepted:
        raise SystemExit("지정을 취소했습니다. 기존 좌표는 유지됩니다.")
    return accepted


def save(path, data):
    """이전 좌표는 시각을 붙인 사본으로 남긴다."""
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        shutil.copy2(path, path.with_name(f"{path.stem}_{stamp}.json"))
    s.save_json(path, data)
    print("저장 완료", path)


def mark_checkpoints():
    data = {}
    for i, name in enumerate(s.PAIRS):
        titles = (f"frame_{i:03d}.jpg", f"frame_{i+1:03d}.jpg")
        data[name] = collect(s.image(i), s.image(i+1), name, titles)
    save(s.POINTS/"checkpoints.json", data)
    # 입력 좌표를 사용하는 실험만 다시 계산한다.
    import E3
    E3.run()


def mark_parallax():
    import E9
    left, right = s.image(E9.LEFT, 2), s.image(E9.RIGHT, 2)
    titles = (f"Set2 frame_{E9.LEFT:03d}.jpg", f"Set2 frame_{E9.RIGHT:03d}.jpg")
    names = {"background": "E9 background (far apartments)", "roof": "E9 roof (dark building)",
             "object": "E9 object (toy within 1 m)"}
    data = {"frames": [E9.LEFT, E9.RIGHT]}
    for group, _ in E9.GROUPS:
        data[group] = collect(left, right, names[group], titles)
    save(s.POINTS/"parallax_points.json", data)
    E9.run()


def interval_frame(number):
    """E7의 5프레임 간격 추출본에서 원본 프레임 번호에 해당하는 사진을 읽는다."""
    path = s.DATA/"frames5"/f"frame_{number//5:03d}.jpg"
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(path)
    return frame


def mark_interval():
    from interval_data import frame_data
    frame_data()
    anchor = interval_frame(ANCHOR)
    data, fixed = {}, None
    for end in ENDS:
        titles = (f"source frame {ANCHOR}", f"source frame {end}")
        pairs = collect(anchor, interval_frame(end), f"E7  {ANCHOR} / {end}", titles, fixed)
        # 첫 쌍에서 정한 360번의 5점을 나머지 끝 프레임에도 그대로 쓴다.
        fixed = [p[:2] for p in pairs]
        data[str(end)] = [p[2:] for p in pairs]
    save(s.POINTS/"interval_points.json", {str(ANCHOR): fixed, **data})
    import E7
    E7.run()


def run(target="checkpoints"):
    {"checkpoints": mark_checkpoints, "E9": mark_parallax, "E7": mark_interval}[target]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="비교점 직접 지정")
    parser.add_argument("--target", choices=("checkpoints", "E9", "E7"), default="checkpoints")
    run(parser.parse_args().target)
