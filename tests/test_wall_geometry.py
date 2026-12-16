import unittest

from archicad_ai_assistant.wall_geometry import (
    _tapir_detail_guid,
    analyze_wall_junctions,
    classify_integer_measurement,
    coordinate_distance_mm,
    meters_to_millimeters,
)


def _wall(
    guid: str,
    start: tuple[float, float],
    end: tuple[float, float],
    geometry_type: str = "Straight",
) -> dict[str, object]:
    return {
        "guid": guid,
        "geometry_type": geometry_type,
        "start_coordinate": {"x": start[0], "y": start[1]},
        "end_coordinate": {"x": end[0], "y": end[1]},
    }


class WallGeometryTests(unittest.TestCase):
    def test_coordinate_distance_converts_three_four_five_metres_to_mm(self) -> None:
        distance = coordinate_distance_mm(
            {"x": 0.0, "y": 0.0},
            {"x": 3.0, "y": 4.0},
        )

        self.assertEqual(distance, 5000.0)

    def test_meters_to_millimeters_preserves_fractional_mm(self) -> None:
        self.assertEqual(meters_to_millimeters(3.0109), 3010.9)

    def test_meters_to_millimeters_avoids_float_artifacts(self) -> None:
        self.assertEqual(meters_to_millimeters(1.001), 1001.0)

    def test_integer_review_for_millimetre_values(self) -> None:
        guid = "647c2af3-a325-1b49-ba12-c51e86ae5d47"
        cases = [
            (9000.0, "no_review"),
            (9000.000000000002, "no_review"),
            (9000.016920, "needs_review"),
            (3010.9, "needs_review"),
        ]

        for value, expected_status in cases:
            with self.subTest(value=value):
                result = classify_integer_measurement(
                    value,
                    0.000002,
                    "mm",
                    [guid],
                    "wall_length",
                )

                self.assertEqual(result["status"], expected_status)
                self.assertEqual(result["original_value"], value)
                self.assertEqual(
                    result["fractional_distance"],
                    abs(value - round(value)),
                )
                self.assertEqual(result["tolerance"], 0.000002)
                self.assertEqual(result["unit"], "mm")
                self.assertEqual(result["wall_guids"], [guid])

    def test_integer_review_for_degree_values(self) -> None:
        cases = [
            (90.0, "no_review"),
            (89.99999999999999, "no_review"),
            (90.1111, "needs_review"),
            (89.8889, "needs_review"),
            (90.5, "needs_review"),
            (91.0, "no_review"),
        ]

        for value, expected_status in cases:
            with self.subTest(value=value):
                result = classify_integer_measurement(
                    value,
                    0.00000002,
                    "degrees",
                    ["wall-guid-a", "wall-guid-b"],
                    "interior_angle",
                )

                self.assertEqual(result["status"], expected_status)
                self.assertEqual(
                    result["fractional_distance"],
                    abs(value - round(value)),
                )
                self.assertEqual(result["unit"], "degrees")

    def test_rectangle_reports_one_smaller_angle_per_corner(self) -> None:
        walls = [
            _wall("a", (0.0, 0.0), (2.0, 0.0)),
            _wall("b", (2.0, 0.0), (2.0, 2.0)),
            _wall("c", (2.0, 2.0), (0.0, 2.0)),
            _wall("d", (0.0, 2.0), (0.0, 0.0)),
        ]

        angles, unsupported = analyze_wall_junctions(walls)

        self.assertEqual(unsupported, [])
        self.assertEqual(len(angles), 4)
        self.assertTrue(all(angle["original_value"] == 90.0 for angle in angles))
        self.assertTrue(all(angle["status"] == "no_review" for angle in angles))

    def test_two_separate_rectangles_are_checked_independently(self) -> None:
        first = [
            _wall("a1", (0.0, 0.0), (2.0, 0.0)),
            _wall("a2", (2.0, 0.0), (2.0, 2.0)),
            _wall("a3", (2.0, 2.0), (0.0, 2.0)),
            _wall("a4", (0.0, 2.0), (0.0, 0.0)),
        ]
        second = [
            _wall("b1", (5.0, 0.0), (7.0, 0.0)),
            _wall("b2", (7.0, 0.0), (7.0, 2.0)),
            _wall("b3", (7.0, 2.0), (5.0, 2.0)),
            _wall("b4", (5.0, 2.0), (5.0, 0.0)),
        ]

        angles, unsupported = analyze_wall_junctions(first + second)

        self.assertEqual(unsupported, [])
        self.assertEqual(len(angles), 8)
        self.assertEqual(
            sum(angle["wall_guids"][0].startswith("a") for angle in angles),
            4,
        )
        self.assertEqual(
            sum(angle["wall_guids"][0].startswith("b") for angle in angles),
            4,
        )

    def test_shared_wall_layout_reports_distinct_pairs_once(self) -> None:
        walls = [
            _wall("left", (0.0, 0.0), (0.0, 1.0)),
            _wall("top-left", (0.0, 1.0), (1.0, 1.0)),
            _wall("top-right", (1.0, 1.0), (2.0, 1.0)),
            _wall("right", (2.0, 1.0), (2.0, 0.0)),
            _wall("bottom-right", (2.0, 0.0), (1.0, 0.0)),
            _wall("bottom-left", (1.0, 0.0), (0.0, 0.0)),
            _wall("shared", (1.0, 0.0), (1.0, 1.0)),
        ]

        angles, unsupported = analyze_wall_junctions(walls)

        keys = [
            (tuple(angle["wall_guids"]), angle["junction_coordinate"]["x"],
             angle["junction_coordinate"]["y"])
            for angle in angles
        ]
        self.assertEqual(unsupported, [])
        self.assertEqual(len(angles), 10)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(
            sum(angle["original_value"] == 0.0 for angle in angles),
            2,
        )

    def test_t_junction_recognizes_endpoint_on_segment(self) -> None:
        walls = [
            _wall("main", (-1.0, 0.0), (1.0, 0.0)),
            _wall("branch", (0.0, 0.0), (0.0, 1.0)),
        ]

        angles, unsupported = analyze_wall_junctions(walls)

        self.assertEqual(unsupported, [])
        self.assertEqual(len(angles), 1)
        self.assertEqual(angles[0]["junction_type"], "endpoint_on_segment")
        self.assertEqual(angles[0]["junction_coordinate"], {
            "x": 0.0,
            "y": 0.0,
            "unit": "m",
        })
        self.assertEqual(angles[0]["wall_guids"], ["branch", "main"])
        self.assertEqual(angles[0]["original_value"], 90.0)

    def test_crossing_reports_only_the_smaller_angle(self) -> None:
        walls = [
            _wall("horizontal", (-1.0, 0.0), (1.0, 0.0)),
            _wall("diagonal", (-1.0, -1.0), (1.0, 1.0)),
        ]

        angles, unsupported = analyze_wall_junctions(walls)

        self.assertEqual(unsupported, [])
        self.assertEqual(len(angles), 1)
        self.assertEqual(angles[0]["junction_type"], "segment_crossing")
        self.assertEqual(angles[0]["original_value"], 45.0)
        self.assertEqual(angles[0]["wall_guids"], ["diagonal", "horizontal"])

    def test_disconnected_walls_do_not_receive_angle_findings(self) -> None:
        walls = [
            _wall("a", (0.0, 0.0), (1.0, 0.0)),
            _wall("b", (3.0, 0.0), (3.0, 1.0)),
        ]

        angles, unsupported = analyze_wall_junctions(walls)

        self.assertEqual(angles, [])
        self.assertEqual(unsupported, [])

    def test_unsupported_geometry_is_reported(self) -> None:
        walls = [
            _wall("curved", (0.0, 0.0), (1.0, 0.0), "Arc"),
            _wall("overlap-a", (3.0, 0.0), (5.0, 0.0)),
            _wall("overlap-b", (4.0, 0.0), (6.0, 0.0)),
        ]

        angles, unsupported = analyze_wall_junctions(walls)

        self.assertEqual(angles, [])
        self.assertEqual(len(unsupported), 2)
        self.assertIn("unsupported_geometry_type: 'Arc'", unsupported[0]["reason"])
        self.assertEqual(
            unsupported[1]["reason"],
            "collinear_segment_overlap",
        )

    def test_tapir_guid_parser_accepts_nested_uppercase_guid(self) -> None:
        guid = "647c2af3-a325-1b49-ba12-c51e86ae5d47"

        result = _tapir_detail_guid(
            {"elementId": {"elementId": {"guid": guid.upper()}}}
        )

        self.assertEqual(result, guid)


if __name__ == "__main__":
    unittest.main()
