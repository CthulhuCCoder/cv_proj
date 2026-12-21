"""Compare automatic crossing events with manually reviewed videos."""

import argparse
import csv
import json
from pathlib import Path

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "motion_detector.evaluation"

from .counts import compare_counts


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    events = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if event.get("kind", "line_crossing") == "line_crossing":
                events.append(event)
        except (json.JSONDecodeError, AttributeError) as exc:
            raise ValueError(f"Invalid event at {path}:{line_number}: {exc}") from exc
    return events


def _aggregate(rows_by_video: list[list[dict]]) -> list[dict]:
    aggregates: dict[tuple[str, str], dict] = {}
    for video_rows in rows_by_video:
        for row in video_rows:
            key = (row["class_label"], row["direction"])
            total = aggregates.setdefault(key, {
                "class_label": key[0], "direction": key[1], "manual_count": 0,
                "detected_count": 0, "matched": 0,
                "repeated_or_false_positive": 0, "missed": 0,
            })
            for field in ("manual_count", "detected_count", "matched", "repeated_or_false_positive", "missed"):
                total[field] += row[field]
    rows = []
    for row in aggregates.values():
        row["count_difference"] = row["detected_count"] - row["manual_count"]
        denominator = row["manual_count"]
        row["count_error_percent"] = (
            abs(row["count_difference"]) / denominator * 100 if denominator
            else 0.0 if row["detected_count"] == 0 else None
        )
        rows.append(row)
    return rows


def evaluate(manual_path: Path, events_dir: Path, output_path: Path, tolerance_seconds: float = 1.0) -> list[dict]:
    data = json.loads(manual_path.read_text(encoding="utf-8-sig"))
    videos = data.get("videos") if isinstance(data, dict) else None
    if not isinstance(videos, dict):
        raise ValueError("manual annotations must contain a 'videos' object")
    report_rows = []
    rows_by_video = []
    for video_name, manual_events in videos.items():
        if not isinstance(manual_events, list):
            raise ValueError(f"manual events for {video_name!r} must be a list")
        detected_path = events_dir / f"{Path(video_name).stem}.jsonl"
        detected_events = read_events(detected_path)
        rows = compare_counts(manual_events, detected_events, tolerance_seconds)
        rows_by_video.append(rows)
        report_rows.extend({"video": video_name, **row} for row in rows)
    report_rows.extend({"video": "ALL", **row} for row in _aggregate(rows_by_video))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["video", "class_label", "direction", "manual_count", "detected_count", "count_difference",
              "count_error_percent", "matched", "repeated_or_false_positive", "missed"]
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)
    print(json.dumps({"videos": len(videos), "tolerance_seconds": tolerance_seconds,
                      "output": str(output_path), "rows": report_rows}, indent=2, ensure_ascii=False))
    return report_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", required=True, type=Path, help="manual_counts.json")
    parser.add_argument("--events-dir", required=True, type=Path, help="automatic JSONL event directory")
    parser.add_argument("--output", type=Path, default=Path("results/count_comparison.csv"))
    parser.add_argument("--tolerance", type=float, default=1.0,
                        help="maximum time difference to match the same crossing, seconds")
    args = parser.parse_args()
    evaluate(args.manual, args.events_dir, args.output, args.tolerance)


if __name__ == "__main__":
    main()
