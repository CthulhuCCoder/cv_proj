import unittest

from motion_detector.evaluation.counts import compare_counts


class CompareCountsTests(unittest.TestCase):
    def test_exact_match_and_per_class_direction_rows(self):
        events = [{"time_seconds": 2.0, "direction": "neg_to_pos", "class_label": "person"}]

        rows = compare_counts(events, events, tolerance_seconds=0.2)

        direction = next(row for row in rows if row["class_label"] == "all"
                         and row["direction"] == "neg_to_pos")
        person = next(row for row in rows if row["class_label"] == "person"
                      and row["direction"] == "neg_to_pos")
        self.assertEqual((direction["matched"], direction["count_error_percent"]), (1, 0.0))
        self.assertEqual((person["manual_count"], person["detected_count"]), (1, 1))

    def test_unmatched_detected_and_manual_events_are_reported(self):
        manual = [{"time_seconds": 1.0, "direction": "neg_to_pos", "class_label": "car"}]
        detected = [{"time_seconds": 4.0, "direction": "neg_to_pos", "class_label": "car"}]

        rows = compare_counts(manual, detected, tolerance_seconds=0.5)

        row = next(row for row in rows if row["class_label"] == "car"
                   and row["direction"] == "neg_to_pos")
        self.assertEqual((row["matched"], row["repeated_or_false_positive"], row["missed"]), (0, 1, 1))
        self.assertEqual(row["count_error_percent"], 0.0)

    def test_zero_manual_count_has_undefined_percentage_when_detection_is_nonzero(self):
        detected = [{"time_seconds": 1.0, "direction": "pos_to_neg", "class_label": "person"}]

        rows = compare_counts([], detected)

        row = next(row for row in rows if row["class_label"] == "all"
                   and row["direction"] == "pos_to_neg")
        self.assertIsNone(row["count_error_percent"])
        self.assertEqual(row["repeated_or_false_positive"], 1)


if __name__ == "__main__":
    unittest.main()
