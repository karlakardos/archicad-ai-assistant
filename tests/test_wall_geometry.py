import unittest
from unittest.mock import Mock

from archicad_ai_assistant.wall_geometry import (
    coordinate_distance_mm,
    meters_to_millimeters,
    retrieve_wall_geometry,
)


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

    def test_retrieval_accepts_nested_uppercase_tapir_guid(self) -> None:
        guid = "647c2af3-a325-1b49-ba12-c51e86ae5d47"
        archicad = Mock()
        archicad.execute_tapir_command.side_effect = [
            {"version": "3.0.0"},
            {
                "detailsOfElements": [
                    {
                        "elementId": {
                            "elementId": {
                                "guid": guid.upper(),
                            }
                        },
                        "type": "Wall",
                        "id": "SW - 005",
                        "details": {
                            "begCoordinate": {"x": 0.0, "y": 0.0},
                            "endCoordinate": {"x": 9.0, "y": 0.0},
                        },
                    }
                ]
            },
        ]
        archicad.get_element_properties.return_value = {
            "truncated": False,
            "total_count": 1,
            "returned_count": 1,
            "elements": [
                {
                    "guid": guid,
                    "properties": {
                        "General_3DLength": {
                            "status": "normal",
                            "value": 8950.0,
                        }
                    },
                }
            ],
        }

        result = retrieve_wall_geometry(archicad)

        self.assertEqual(result["elements"][0]["guid"], guid)
        self.assertEqual(result["elements"][0]["coordinate_length_mm"], 9000.0)
        self.assertEqual(result["elements"][0]["difference_mm"], 50.0)


if __name__ == "__main__":
    unittest.main()
