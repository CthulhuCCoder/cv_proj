"""Compare detected crossings with manually annotated events."""

def _match_events(
    manual: list[dict],
    detected: list[dict],
    tolerance_seconds: float,
    *,
    match_class: bool,
) -> tuple[int, int, int]:
    candidates = []
    for manual_index, expected in enumerate(manual):
        for detected_index, actual in enumerate(detected):
            if expected.get("direction") != actual.get("direction"):
                continue
            if match_class and expected.get("class_label") != actual.get("class_label"):
                continue
            difference = abs(float(expected["time_seconds"]) - float(actual["time_seconds"]))
            if difference <= tolerance_seconds:
                candidates.append((difference, manual_index, detected_index))

    matched_manual: set[int] = set()
    matched_detected: set[int] = set()
    for _, manual_index, detected_index in sorted(candidates):
        if manual_index not in matched_manual and detected_index not in matched_detected:
            matched_manual.add(manual_index)
            matched_detected.add(detected_index)
    return len(matched_manual), len(detected) - len(matched_detected), len(manual) - len(matched_manual)


def _metrics(manual_count: int, detected_count: int, repeated: int, missed: int, matched: int) -> dict:
    error_percent = abs(detected_count - manual_count) / manual_count * 100 if manual_count else (
        0.0 if detected_count == 0 else None
    )
    return {
        "manual_count": manual_count,
        "detected_count": detected_count,
        "count_difference": detected_count - manual_count,
        "count_error_percent": error_percent,
        "matched": matched,
        "repeated_or_false_positive": repeated,
        "missed": missed,
    }


def compare_counts(manual: list[dict], detected: list[dict], tolerance_seconds: float = 1.0) -> list[dict]:
    """Return count and event-match metrics by direction and, when available, class."""
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be non-negative")
    directions = ("neg_to_pos", "pos_to_neg")
    rows = []
    for direction in directions:
        expected = [event for event in manual if event.get("direction") == direction]
        actual = [event for event in detected if event.get("direction") == direction]
        matched, repeated, missed = _match_events(expected, actual, tolerance_seconds, match_class=False)
        rows.append({"class_label": "all", "direction": direction,
                     **_metrics(len(expected), len(actual), repeated, missed, matched)})

    classes = sorted({event.get("class_label") for event in manual + detected
                      if event.get("class_label") in ("person", "car")})
    for class_label in classes:
        for direction in directions:
            expected = [event for event in manual if event.get("direction") == direction
                        and event.get("class_label") == class_label]
            actual = [event for event in detected if event.get("direction") == direction
                      and event.get("class_label") == class_label]
            matched, repeated, missed = _match_events(expected, actual, tolerance_seconds, match_class=True)
            rows.append({"class_label": class_label, "direction": direction,
                         **_metrics(len(expected), len(actual), repeated, missed, matched)})
    return rows


def aggregate_events(groups: list[list[dict]]) -> list[dict]:
    """Flatten event groups for a combined total across videos."""
    return [event for group in groups for event in group]
