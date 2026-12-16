import math
import unittest

from archicad_ai_assistant.wall_geometry import (
    _tapir_detail_guid,
    analyze_wall_endpoints,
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


def _body_wall(
    guid: str,
    start: tuple[float, float],
    end: tuple[float, float],
    flipped: bool | None = False,
) -> dict[str, object]:
    return {
        **_wall(guid, start, end),
        "beg_thickness_m": 0.3,
        "end_thickness_m": 0.3,
        "reference_line_location": "Outside",
        "offset_from_outside_m": 0.0,
        "wall_offset_m": 0.0,
        "flipped": flipped,
        "general_thickness_mm": 300.0,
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

    def test_wall_end_checks_are_mirrored_for_both_body_sides(self) -> None:
        cases = [
            ("reference line", 0.0, None),
            ("inside body", 0.1, "reference line ends inside wall"),
            ("100 mm from face", 0.4, "wall end close to wall"),
            ("700 mm from face", 1.0, None),
            ("exactly 600 mm from face", 0.9, None),
            ("on face", 0.3, "wall end close to wall"),
        ]

        for flipped in (False, True):
            body_sign = 1.0 if flipped else -1.0
            for label, distance_from_reference, expected_reason in cases:
                with self.subTest(flipped=flipped, case=label):
                    endpoint_y = body_sign * distance_from_reference
                    source = _body_wall(
                        "source",
                        (5.0, endpoint_y),
                        (5.0, endpoint_y + body_sign),
                    )
                    target = _body_wall(
                        "target",
                        (0.0, 0.0),
                        (10.0, 0.0),
                        flipped=flipped,
                    )

                    findings, unsupported, body_geometry = (
                        analyze_wall_endpoints([source, target])
                    )
                    source_findings = [
                        finding
                        for finding in findings
                        if finding["source_wall_guid"] == "source"
                    ]

                    self.assertEqual(unsupported, [])
                    self.assertEqual(len(source_findings), int(expected_reason is not None))
                    if expected_reason is not None:
                        finding = source_findings[0]
                        self.assertEqual(finding["reason"], expected_reason)
                        self.assertEqual(finding["wall_guids"], ["source", "target"])
                        self.assertEqual(finding["thickness_used_mm"], 300.0)
                        self.assertEqual(finding["close_threshold_mm"], 600.0)
                        if expected_reason == "reference line ends inside wall":
                            self.assertEqual(
                                finding["reference_line_angle"]["original_value"],
                                90.0,
                            )
                            self.assertEqual(
                                finding["reference_line_angle"]["status"],
                                "no_review",
                            )
                        if label == "on face":
                            self.assertEqual(
                                finding["distance_to_nearest_face_mm"],
                                0.0,
                            )

                    target_geometry = next(
                        geometry
                        for geometry in body_geometry
                        if geometry["wall_guid"] == "target"
                    )
                    self.assertEqual(
                        target_geometry["body_side"],
                        (
                            "left_of_reference_line"
                            if flipped
                            else "right_of_reference_line"
                        ),
                    )

    def test_wall_end_at_exact_threshold_is_not_reported(self) -> None:
        target = _body_wall("target", (0.0, 0.0), (10.0, 0.0), True)
        source = _body_wall("source", (5.0, 0.9), (5.0, 2.0))

        findings, unsupported, _ = analyze_wall_endpoints([source, target])

        self.assertEqual(findings, [])
        self.assertEqual(unsupported, [])

    def test_wall_end_uses_finite_face_not_infinite_face_line(self) -> None:
        target = _body_wall("target", (0.0, 0.0), (1.0, 0.0), True)
        source = _body_wall("source", (2.0, 0.1), (2.0, 2.0))

        findings, unsupported, _ = analyze_wall_endpoints([source, target])

        self.assertEqual(findings, [])
        self.assertEqual(unsupported, [])

    def test_unknown_body_side_reports_both_alternatives_as_unsupported(self) -> None:
        target = _body_wall("target", (0.0, 0.0), (10.0, 0.0), None)
        source = _body_wall("source", (5.0, 0.1), (5.0, 2.0))

        findings, unsupported, body_geometry = analyze_wall_endpoints(
            [source, target]
        )

        self.assertEqual(findings, [])
        self.assertEqual(
            next(
                geometry
                for geometry in body_geometry
                if geometry["wall_guid"] == "target"
            )["body_side"],
            "unknown",
        )
        alternatives = next(
            item
            for item in unsupported
            if item.get("source_endpoint") == "begin"
        )
        self.assertEqual(alternatives["side"], "unknown")
        self.assertEqual(len(alternatives["alternative_face_distances"]), 2)
        self.assertEqual(
            sorted(
                item["distance_to_face_mm"]
                for item in alternatives["alternative_face_distances"]
            ),
            [100.0, 100.0],
        )

    def test_missing_body_thickness_is_unsupported(self) -> None:
        target = _body_wall("target", (0.0, 0.0), (10.0, 0.0))
        target["beg_thickness_m"] = None
        target["end_thickness_m"] = None
        target["general_thickness_mm"] = None
        source = _body_wall("source", (5.0, 0.1), (5.0, 2.0))

        findings, unsupported, _ = analyze_wall_endpoints([source, target])

        self.assertEqual(findings, [])
        self.assertTrue(
            any(
                item["reason"] == "missing_or_invalid_wall_thickness"
                for item in unsupported
            )
        )

    def test_general_thickness_is_used_when_tapir_thickness_is_missing(self) -> None:
        target = _body_wall("target", (0.0, 0.0), (10.0, 0.0), True)
        target["beg_thickness_m"] = None
        target["end_thickness_m"] = None
        source = _body_wall("source", (5.0, 0.1), (5.0, 2.0))

        findings, unsupported, _ = analyze_wall_endpoints([source, target])

        finding = next(
            item
            for item in findings
            if item["source_wall_guid"] == "source"
            and item["source_endpoint"] == "begin"
        )
        self.assertEqual(unsupported, [])
        self.assertEqual(finding["thickness_used_mm"], 300.0)
        self.assertEqual(finding["thickness_source"], "General_Thickness")

    def test_inside_wall_angle_uses_integer_angle_rule(self) -> None:
        target = _body_wall("target", (0.0, 0.0), (10.0, 0.0), True)
        source = _body_wall(
            "source",
            (5.0, 0.1),
            (5.0 + math.tan(math.radians(0.5)), 1.1),
        )

        findings, unsupported, _ = analyze_wall_endpoints([source, target])

        finding = next(
            item
            for item in findings
            if item["source_wall_guid"] == "source"
            and item["source_endpoint"] == "begin"
        )
        self.assertEqual(unsupported, [])
        self.assertAlmostEqual(
            finding["reference_line_angle"]["original_value"],
            89.5,
        )
        self.assertEqual(
            finding["reference_line_angle"]["status"],
            "needs_review",
        )

    def test_tapir_guid_parser_accepts_nested_uppercase_guid(self) -> None:
        guid = "647c2af3-a325-1b49-ba12-c51e86ae5d47"

        result = _tapir_detail_guid(
            {"elementId": {"elementId": {"guid": guid.upper()}}}
        )

        self.assertEqual(result, guid)


if __name__ == "__main__":
    unittest.main()
