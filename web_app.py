"""Local Gradio interface for the same detector used by main.py."""

import base64
import csv
import json
import math
import sys
from contextlib import closing
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter, sleep

import cv2
import gradio as gr
from gradio.utils import get_upload_folder

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "motion_detector"

from .config import AppConfig, DetectorConfig, load_line_overrides
from .main import _line_override_for_video, stream_video
from .video_io import VIDEO_EXTENSIONS, find_video_files

ROOT = Path(__file__).resolve().parent
DIRECTIONS = {"neg_to_pos": "A → B", "pos_to_neg": "B → A"}
CLASSES = {"person": "Человек", "car": "Машина", "unknown": "Без класса"}
HEADERS = ["Направление", "Люди", "Машины", "Без класса", "Всего"]
REPORTS = ROOT / "results/web"
HAS_YOLO = find_spec("ultralytics") is not None


@dataclass
class Clip:
    path: Path
    width: int
    height: int
    fps: float
    frames: int
    line: list[tuple[int, int]]


@dataclass
class Session:
    sources: dict[str, Path]
    clip: Clip | None = None
    stopped: bool = False


def jpeg(frame) -> str:
    """Limit browser bandwidth without scaling the input to the detector."""
    height, width = frame.shape[:2]
    scale = min(1, 1280 / width, 960 / height)
    if scale < 1:
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise ValueError("Не удалось подготовить кадр для просмотра.")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def local_videos() -> dict[str, Path]:
    videos = {}
    for folder in (ROOT / "videos_mp4", ROOT / "videos", ROOT / "data/video"):
        if folder.is_dir():
            for video in find_video_files(folder):
                videos[video.relative_to(ROOT).as_posix()] = video
    demo = ROOT / "data/demo.mp4"
    if demo.is_file():
        videos["data/demo.mp4"] = demo
    return videos


def open_clip(path: Path) -> tuple[Clip, str]:
    if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
        raise ValueError("Выберите видео в формате MP4, AVI, MOV, MKV или M4V.")
    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Не удалось прочитать первый кадр. Проверьте файл и кодек.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    frames = int(count) if math.isfinite(count) and count > 0 else 0
    height, width = frame.shape[:2]
    line = None
    config = ROOT / "configs/video_lines.json"
    if config.exists():
        try:
            folder = next((p for p in path.parents if p.name in ("videos", "videos_mp4", "video")), path.parent)
            _, line = _line_override_for_video(path, folder, load_line_overrides(config))
        except (ValueError, OSError) as exc:
            gr.Warning(f"Проверьте configs/video_lines.json. {exc}")
    if not line or any(x >= width or y >= height for x, y in line):
        line = [(width // 2, 0), (width // 2, height - 1)]
    return Clip(path, width, height, fps, frames, line), jpeg(frame)


def choose_video(session: Session, evt: gr.EventData):
    session.clip = None
    try:
        key = evt.key
        if evt.uploaded:
            path = Path(evt.uploaded).resolve()
            if not path.is_relative_to(Path(get_upload_folder()).resolve()):
                raise ValueError("Выберите загруженное видео.")
            key = f"Загрузка / {path.name}"
            session.sources[key] = path
        clip, image = open_clip(session.sources[key])
        session.clip = clip
        return json.dumps(dict(kind="source", key=key, name=clip.path.name, image=image,
                               width=clip.width, height=clip.height, line=clip.line,
                               fps=clip.fps, frames=clip.frames))
    except (KeyError, ValueError, OSError, cv2.error) as exc:
        return json.dumps(dict(kind="error", message=f"Не удалось открыть видео. {exc}"))


def counts_table(summary, classify):
    rows = []
    by_class = summary["counts_by_class_direction"]
    for direction, title in DIRECTIONS.items():
        counts = [by_class[key][direction] for key in CLASSES]
        rows.append([title, *counts, summary["counts_by_direction"][direction]])
    totals = [sum(by_class[key].values()) for key in CLASSES]
    rows.append(["Итого", *totals, sum(totals)])
    if not classify:
        for row in rows:
            row[1:3] = ["—", "—"]
    return rows


def stop_analysis(session: Session):
    session.stopped = True


def live_updates(session: Session, evt: gr.EventData):
    clip = session.clip
    if clip is None:
        raise ValueError("Сначала загрузите или выберите видео.")
    if len(evt.points) != 2:
        raise ValueError("Укажите две точки линии на кадре.")
    cfg = DetectorConfig(method=evt.method, min_area=evt.area, line=evt.points)
    cfg.validate()
    limit = max(1, round(evt.seconds * clip.fps)) if evt.seconds else None
    available = min(clip.frames, limit) if limit and clip.frames else limit or clip.frames
    if available and available < cfg.warmup_frames + cfg.tracker_min_hits:
        # Leave enough frames for tracking in short previews.
        cfg.warmup_frames = max(1, available // 3)
    classify = evt.classify and HAS_YOLO
    REPORTS.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=clip.path.stem[:40] + "-", dir=REPORTS))
    frames = folder / "frames.csv"
    report = folder / "summary.csv"
    app = AppConfig(video_path=str(clip.path), headless=True, events_path=folder / "events.jsonl",
                    statistics_path=frames, max_frames=limit,
                    classification_model=Path("yolo11n.pt") if classify else None)
    session.stopped = False
    yield json.dumps(dict(kind="starting", classify=classify, warmup=cfg.warmup_frames))
    next_preview = 0
    started = None
    with closing(stream_video(app, cfg, should_stop=lambda: session.stopped)) as updates:
        for update in updates:
            if isinstance(update, dict):
                table = counts_table(update, classify)
                with report.open("w", encoding="utf-8-sig", newline="") as handle:
                    csv.writer(handle, delimiter=";").writerows([HEADERS, *table])
                yield json.dumps(dict(kind="done", stopped=session.stopped, frames=update["frames"],
                                      fps=round(update["end_to_end_fps"], 1), table=table,
                                      summary=report.as_posix(), statistics=frames.as_posix()))
                return

            frame, result = update
            # Pace fast videos by their source timestamps. Every frame still goes to the tracker.
            if started is None:
                started = perf_counter()
            deadline = started + result.time_seconds
            while not session.stopped and (delay := deadline - perf_counter()) > 0:
                sleep(min(delay, 0.05))
            now = perf_counter()
            last = result.frame_index + 1 in (limit, clip.frames, cfg.warmup_frames)
            if now < next_preview and not result.events and not last and not session.stopped:
                continue
            next_preview = now + 1 / 15
            tracks = [dict(id=t.track_id, bbox=t.bbox, center=t.centroid, trail=t.history, kind=t.class_label)
                      for t in result.tracks if not t.missed]
            events = [dict(id=e.track_id, frame=e.frame, time=e.time_seconds, direction=e.direction,
                           label=CLASSES[e.class_label], kind=e.class_label) for e in result.events]
            yield json.dumps(dict(kind="frame", frame=result.frame_index, image=jpeg(frame),
                                  tracks=tracks, settling=result.settling,
                                  events=events, fps=round(result.frame_index / max(now - started, 0.001), 1)))


def analyze(session: Session, evt: gr.EventData):
    try:
        yield from live_updates(session, evt)
    except Exception as exc:
        yield json.dumps(dict(kind="error", message=f"Ошибка обработки видео. {exc}"))


def build_app():
    videos = local_videos()
    css = (ROOT / "web.css").read_text(encoding="utf-8")
    markup = (ROOT / "web.html").read_text(encoding="utf-8")
    script = (ROOT / "web.js").read_text(encoding="utf-8")
    with gr.Blocks(title="Motion Detector", analytics_enabled=False, delete_cache=(3600, 86400)) as app:
        session = gr.State(Session(videos))
        dashboard = gr.HTML(html_template="<div></div>", js_on_load=script, apply_default_css=False,
                            layout=f"<style>{css}</style>{markup}", sources=list(videos), yolo=HAS_YOLO)
        dashboard.choose_video(choose_video, inputs=session, outputs=dashboard, show_progress="hidden")
        dashboard.analyze_video(analyze, inputs=session, outputs=dashboard, show_progress="hidden")
        dashboard.stop_analysis(stop_analysis, inputs=session, queue=False, show_progress="hidden")
    return app


if __name__ == "__main__":
    head = """
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
      body, gradio-app { background: #030b10 !important; }
      .gradio-container, .gradio-container > .main { max-width: none !important; padding: 0 !important; }
      .gradio-container .html-container { padding: 0 !important; }
    </style>
    """
    build_app().launch(server_name="127.0.0.1", share=False, footer_links=[], head=head,
                       allowed_paths=[str(REPORTS)], run_history=False)
