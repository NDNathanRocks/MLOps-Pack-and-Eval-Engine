"""Unit tests for the AST ML script parser."""

from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

from src.parsers.ast_parser import MLScriptParser


class TestMLScriptParser(unittest.TestCase):
    def _write_temp_script(self, content: str) -> Path:
        temp_file = tempfile.NamedTemporaryFile("w", suffix=".py", delete=False)
        with temp_file:
            temp_file.write(textwrap.dedent(content))
        return Path(temp_file.name)

    def test_extract_imports_and_functions(self) -> None:
        script_path = self._write_temp_script(
            """
            import pandas as pd
            from sklearn.metrics import accuracy_score

            def train(data: pd.DataFrame, epochs: int):
                return data
            """
        )

        parser = MLScriptParser(str(script_path))

        imports = parser.extract_imports()
        functions = parser.extract_functions()

        self.assertEqual(
            imports,
            [
                "import pandas",
                "from sklearn.metrics import accuracy_score",
            ],
        )
        self.assertEqual(functions[0]["name"], "train")
        self.assertEqual(functions[0]["arguments"][0]["type_hint"], "pd.DataFrame")
        self.assertEqual(functions[0]["arguments"][1]["type_hint"], "int")

    def test_syntax_error_returns_structured_error(self) -> None:
        script_path = self._write_temp_script(
            """
            def broken(:
                pass
            """
        )

        parser = MLScriptParser(str(script_path))

        imports = parser.extract_imports()

        self.assertIsInstance(imports, dict)
        self.assertEqual(imports["error"]["type"], "SyntaxError")
        self.assertIn("file_path", imports["error"])


if __name__ == "__main__":
    unittest.main()
