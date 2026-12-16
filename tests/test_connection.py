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
            ExecuteAddOnCommand=lambda command_id, parameters: {
                "version": "2.0.0"
            },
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
                    ),
                    AddOnCommandId=lambda namespace, name: {
                        "commandNamespace": namespace,
                        "commandName": name,
                    },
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
                            "unit": "mm",
                            "value": 300.0,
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
                            "unit": "mm",
                            "value": None,
                        }
                    },
                },
            ],
        )

    def test_get_element_properties_filters_type_before_applying_limit(self) -> None:
        self.elements = [
            element("object-1"),
            element("wall-1"),
            element("wall-2"),
        ]
        types_by_guid = {
            "object-1": "Object",
            "wall-1": "Wall",
            "wall-2": "Wall",
        }
        self.commands.GetTypesOfElements = lambda elements: [
            element_type(types_by_guid[item.elementId.guid])
            for item in elements
        ]
        self.commands.GetPropertyValuesOfElements = (
            lambda selected, property_ids: [
                property_values_result(
                    property_value("string", "normal", item.elementId.guid)
                )
                for item in selected
            ]
        )

        result = self.connection.get_element_properties(
            ["General_ElementID"],
            limit=1,
            element_type="Wall",
        )

        self.assertEqual(result["total_count"], 2)
        self.assertEqual(result["returned_count"], 1)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["elements"][0]["guid"], "wall-1")

    def test_execute_tapir_command_uses_add_on_command_api(self) -> None:
        response = self.connection.execute_tapir_command("GetAddOnVersion")

        self.assertEqual(response, {"version": "2.0.0"})

    def test_length_conversion_preserves_fractional_millimetres(self) -> None:
        self.commands.GetPropertyValuesOfElements = (
            lambda element_ids, property_ids: [
                property_values_result(
                    property_value("length", "normal", 3.0109)
                ),
                property_values_result(
                    property_value("length", "normal", 3.055)
                ),
            ]
        )

        result = self.connection.get_element_properties(["General_Height"])

        values = [
            item["properties"]["General_Height"]["value"]
            for item in result["elements"]
        ]
        self.assertEqual(values, [3010.9, 3055.0])
        self.assertEqual(
            [
                item["properties"]["General_Height"]["unit"]
                for item in result["elements"]
            ],
            ["mm", "mm"],
        )

    def test_length_conversion_avoids_float_artifacts_for_whole_mm(self) -> None:
        self.commands.GetPropertyValuesOfElements = (
            lambda element_ids, property_ids: [
                property_values_result(
                    property_value("length", "normal", 1.001)
                ),
                property_values_result(
                    property_value("length", "normal", 1.002)
                ),
            ]
        )

        result = self.connection.get_element_properties(["General_Height"])

        values = [
            item["properties"]["General_Height"]["value"]
            for item in result["elements"]
        ]
        self.assertEqual(values, [1001.0, 1002.0])

    def test_non_length_property_values_are_not_scaled(self) -> None:
        self.commands.GetPropertyValuesOfElements = (
            lambda element_ids, property_ids: [
                property_values_result(
                    property_value("string", "normal", "SW - 001")
                ),
                property_values_result(
                    property_value("string", "normal", "SW - 002")
                ),
            ]
        )

        result = self.connection.get_element_properties(["General_ElementID"])

        self.assertEqual(
            [
                item["properties"]["General_ElementID"]
                for item in result["elements"]
            ],
            [
                {
                    "type": "string",
                    "status": "normal",
                    "unit": None,
                    "value": "SW - 001",
                },
                {
                    "type": "string",
                    "status": "normal",
                    "unit": None,
                    "value": "SW - 002",
                },
            ],
        )

    def test_get_element_properties_rejects_empty_property_list(self) -> None:
        with self.assertRaises(ValueError):
            self.connection.get_element_properties([])


if __name__ == "__main__":
    unittest.main()
