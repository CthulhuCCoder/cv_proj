"""Manually annotate line crossings in a video for count validation."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "motion_detector.scripts"

from ..config import load_line_overrides
from ..main import _line_override_for_video


KEY_LABELS = {
    ord("1"): ("neg_to_pos", "person"),
    ord("2"): ("pos_to_neg", "person"),
    ord("3"): ("neg_to_pos", "car"),
    ord("4"): ("pos_to_neg", "car"),
}


def _draw_review_frame(
    frame: np.ndarray,
    line: list[tuple[int, int]],
    current_frame: int,
    fps: float,
    events: list[dict],
    playing: bool,
) -> np.ndarray:
    image = frame.copy()
    width, height = image.shape[1], image.shape[0]
    scale = min(1.0, 1400 / width, 900 / height)
    if scale < 1:
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    shown_line = [(round(x * scale), round(y * scale)) for x, y in line]
    cv2.arrowedLine(image, shown_line[0], shown_line[1], (0, 220, 255), 2, tipLength=0.05)
    time_seconds = current_frame / fps
    status = f"{current_frame} frame  {time_seconds:.2f}s  {'PLAY' if playing else 'PAUSE'}  events: {len(events)}"
    instructions = "1/2 person direction  3/4 car direction  SPACE play  . next  , back  Z undo  Q save and exit"
    cv2.rectangle(image, (0, 0), (image.shape[1], 58), (20, 20, 20), -1)
    cv2.putText(image, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, instructions, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 220, 255), 1, cv2.LINE_AA)
    return image


def _load_review_file(path: Path) -> dict:
    if not path.exists():
        return {"schema_version": 1, "videos": {}}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("videos"), dict):
        raise ValueError("manual count file must contain a 'videos' object")
    return data


def review_video(video: Path, line: list[tuple[int, int]], output: Path, frame_index: int = 0) -> dict:
    """Play a video and save timestamped, manually identified crossings."""
    if len(line) != 2 or tuple(line[0]) == tuple(line[1]):
        raise ValueError("line requires two different endpoints")
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    if frame_index:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    current_index = frame_index
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError(f"Cannot read frame {frame_index} from {video}")

    review = _load_review_file(output)
    events = list(review["videos"].get(video.name, []))
    playing = False
    try:
        cv2.namedWindow("Manual count review", cv2.WINDOW_NORMAL)
        while True:
            cv2.imshow("Manual count review", _draw_review_frame(frame, line, current_index, fps, events, playing))
            delay = max(1, round(1000 / fps)) if playing else 0
            key = cv2.waitKey(delay) & 0xFF
            if key == 255:
                if playing:
                    ok, next_frame = capture.read()
                    if not ok:
                        playing = False
                    else:
                        frame = next_frame
                        current_index += 1
                continue
            if key == ord(" "):
                playing = not playing
            elif key in (ord("."), ord(">")):
                playing = False
                ok, next_frame = capture.read()
                if ok:
                    frame = next_frame
                    current_index += 1
            elif key in (ord(","), ord("<")):
                playing = False
                current_index = max(0, current_index - 1)
                capture.set(cv2.CAP_PROP_POS_FRAMES, current_index)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot seek to frame {current_index} in {video}")
            elif key in KEY_LABELS:
                direction, class_label = KEY_LABELS[key]
                events.append({"frame": current_index, "time_seconds": current_index / fps,
                               "direction": direction, "class_label": class_label})
                review["videos"][video.name] = events
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(review, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            elif key == ord("z") and events:
                events.pop()
                review["videos"][video.name] = events
                output.write_text(json.dumps(review, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            elif key in (ord("q"), 27):
                review["videos"][video.name] = events
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(review, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    counts = {}
    for event in events:
        key = f"{event['class_label']}:{event['direction']}"
        counts[key] = counts.get(key, 0) + 1
    result = {"video": video.name, "manual_events": len(events), "counts": counts, "output": str(output)}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def _parse_point(value: str) -> tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("line points use x,y notation")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("line coordinates must be integers") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--line", nargs=2, type=_parse_point,
                        help="line endpoints as x1,y1 x2,y2")
    parser.add_argument("--video-lines", type=Path,
                        help="line overrides JSON; matched by video name or path")
    parser.add_argument("--output", type=Path, default=Path("results/manual_counts.json"))
    parser.add_argument("--start-frame", type=int, default=0)
    args = parser.parse_args()
    line = args.line
    if args.video_lines:
        overrides = load_line_overrides(args.video_lines)
        has_line, selected_line = _line_override_for_video(args.video, args.video.parent, overrides)
        if has_line:
            line = selected_line or []
    if not line:
        parser.error("provide --line or a matching --video-lines entry")
    review_video(args.video, line, args.output, args.start_frame)


if __name__ == "__main__":
    main()
