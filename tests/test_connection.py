from types import SimpleNamespace
import unittest

from archicad_ai_assistant.archicad_connection import ArchicadConnection


def element(guid: str) -> SimpleNamespace:
    return SimpleNamespace(elementId=SimpleNamespace(guid=guid))


def element_type(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        typeOfElement=SimpleNamespace(elementType=name),
        error=None,
    )


def property_value(
    value_type: str, status: str, value: object = None
) -> SimpleNamespace:
    return SimpleNamespace(
        type=value_type,
        status=status,
        value=value,
    )


def property_values_result(
    *values: SimpleNamespace,
) -> SimpleNamespace:
    return SimpleNamespace(
        propertyValues=[
            SimpleNamespace(propertyValue=value, error=None)
            for value in values
        ],
        error=None,
    )


class ArchicadConnectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.elements = [element("wall-1"), element("wall-2")]
        self.commands = SimpleNamespace(
            GetAllElements=lambda: self.elements,
            GetTypesOfElements=lambda element_ids: [
                element_type("Wall") for _ in element_ids
            ],
            GetPropertyIds=lambda properties: [
                SimpleNamespace(
                    propertyId=SimpleNamespace(
                        guid=f"property-{property.nonLocalizedName}"
                    ),
                    error=None,
                )
                for property in properties
            ],
        )
        self.commands.GetPropertyValuesOfElements = (
            lambda element_ids, property_ids: []
        )
        self.connection = ArchicadConnection(
            SimpleNamespace(
                commands=self.commands,
                types=SimpleNamespace(
                    BuiltInPropertyUserId=lambda name: SimpleNamespace(
                        nonLocalizedName=name
                    )
                ),
                utilities=SimpleNamespace(
                    GetValueFromPropertyValue=lambda property_id, value: value.value
                ),
            )
        )

    def test_get_element_count(self) -> None:
        self.assertEqual(self.connection.get_element_count(), 2)

    def test_list_elements_returns_ids_and_types(self) -> None:
        result = self.connection.list_elements()

        self.assertEqual(result["total_count"], 2)
        self.assertFalse(result["truncated"])
        self.assertEqual(
            result["elements"],
            [
                {"guid": "wall-1", "type": "Wall"},
                {"guid": "wall-2", "type": "Wall"},
            ],
        )

    def test_list_elements_marks_truncated_results(self) -> None:
        result = self.connection.list_elements(limit=1)

        self.assertEqual(result["returned_count"], 1)
        self.assertTrue(result["truncated"])

    def test_list_elements_rejects_out_of_range_limit(self) -> None:
        for limit in (0, 501):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    self.connection.list_elements(limit=limit)

    def test_get_element_properties_returns_values_and_status(self) -> None:
        self.commands.GetPropertyValuesOfElements = (
            lambda element_ids, property_ids: [
                property_values_result(
                    property_value("length", "normal", 0.3)
                ),
                property_values_result(
                    property_value("length", "notAvailable")
                ),
            ]
        )

        result = self.connection.get_element_properties(["General_Thickness"])

        self.assertEqual(result["total_count"], 2)
        self.assertEqual(
            result["elements"],
            [
                {
                    "guid": "wall-1",
                    "type": "Wall",
                    "properties": {
                        "General_Thickness": {
                            "type": "length",
                            "status": "normal",
                            "value": 0.3,
                        }
                    },
                },
                {
                    "guid": "wall-2",
                    "type": "Wall",
                    "properties": {
                        "General_Thickness": {
                            "type": "length",
                            "status": "notAvailable",
                            "value": None,
                        }
                    },
                },
            ],
        )

    def test_get_element_properties_rejects_empty_property_list(self) -> None:
        with self.assertRaises(ValueError):
            self.connection.get_element_properties([])


if __name__ == "__main__":
    unittest.main()
