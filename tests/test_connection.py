from types import SimpleNamespace
import unittest

from archicad_ai_assistant.archicad_connection import ArchicadConnection


def element(guid: str) -> SimpleNamespace:
    return SimpleNamespace(elementId=SimpleNamespace(guid=guid))


def element_type(name: str) -> SimpleNamespace:
    return SimpleNamespace(elementType=name)


class ArchicadConnectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.elements = [element("wall-1"), element("wall-2")]
        self.commands = SimpleNamespace(
            GetAllElements=lambda: self.elements,
            GetTypesOfElements=lambda element_ids: [
                element_type("Wall") for _ in element_ids
            ],
        )
        self.connection = ArchicadConnection(
            SimpleNamespace(commands=self.commands)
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


if __name__ == "__main__":
    unittest.main()
