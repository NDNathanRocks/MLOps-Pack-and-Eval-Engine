"""Static AST parser for raw Python ML scripts."""

from __future__ import annotations

import argparse
import ast
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

ErrorResponse = Dict[str, Any]
ImportList = List[str]
FunctionList = List[Dict[str, Any]]


class MLScriptParser:
    """Parse Python source files safely using the built-in AST module."""

    def __init__(self, file_path: str) -> None:
        self.file_path = Path(file_path)
        self._tree: Optional[ast.AST] = None
        self._error: Optional[ErrorResponse] = None
        self._load_ast()

    def _load_ast(self) -> None:
        """Read and parse a Python file without executing it."""
        try:
            source = self.file_path.read_text(encoding="utf-8")
            self._tree = ast.parse(source, filename=str(self.file_path))
        except FileNotFoundError:
            self._error = self._build_error("FileNotFoundError", "Target file was not found.")
            LOGGER.exception("Could not find file: %s", self.file_path)
        except SyntaxError as exc:
            self._error = self._build_error(
                "SyntaxError",
                "Malformed Python source code.",
                line=exc.lineno,
                column=exc.offset,
                text=exc.text.strip() if exc.text else None,
            )
            LOGGER.exception("Syntax error while parsing: %s", self.file_path)
        except OSError as exc:
            self._error = self._build_error("OSError", str(exc))
            LOGGER.exception("OS error while reading file: %s", self.file_path)

    def _build_error(
        self,
        error_type: str,
        message: str,
        line: Optional[int] = None,
        column: Optional[int] = None,
        text: Optional[str] = None,
    ) -> ErrorResponse:
        """Return a structured error dictionary for pipeline-safe handling."""
        error: ErrorResponse = {
            "error": {
                "type": error_type,
                "message": message,
                "file_path": str(self.file_path),
            }
        }
        if line is not None:
            error["error"]["line"] = line
        if column is not None:
            error["error"]["column"] = column
        if text:
            error["error"]["text"] = text
        return error

    def extract_imports(self) -> Union[ImportList, ErrorResponse]:
        """Extract top-level import statements from the module body."""
        if self._error:
            return self._error

        imports: ImportList = []
        module = self._tree
        if module is None or not isinstance(module, ast.Module):
            return self._build_error("ParseError", "AST module was not initialized.")

        # Only iterate top-level nodes so nested imports are not included.
        for node in module.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(f"import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                source = node.module or ""
                for alias in node.names:
                    imports.append(f"from {source} import {alias.name}")

        return imports

    def extract_functions(self) -> Union[FunctionList, ErrorResponse]:
        """Extract function names, argument names, and optional type hints."""
        if self._error:
            return self._error

        functions: FunctionList = []
        module = self._tree
        if module is None:
            return self._build_error("ParseError", "AST module was not initialized.")

        # Walk the full tree to include top-level and nested function definitions.
        for node in ast.walk(module):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(
                    {
                        "name": node.name,
                        "arguments": self._extract_arguments(node.args),
                    }
                )

        return functions

    def _extract_arguments(self, args: ast.arguments) -> List[Dict[str, Optional[str]]]:
        """Normalize all argument nodes into name/type-hint dictionaries."""
        ordered_args: List[Dict[str, Optional[str]]] = []

        def add_arg(argument: ast.arg) -> None:
            ordered_args.append(
                {
                    "name": argument.arg,
                    "type_hint": self._annotation_to_string(argument.annotation),
                }
            )

        # The AST stores argument groups separately; merge them in call order.
        for argument in args.posonlyargs:
            add_arg(argument)
        for argument in args.args:
            add_arg(argument)
        if args.vararg:
            add_arg(args.vararg)
        for argument in args.kwonlyargs:
            add_arg(argument)
        if args.kwarg:
            add_arg(args.kwarg)

        return ordered_args

    @staticmethod
    def _annotation_to_string(annotation: Optional[ast.expr]) -> Optional[str]:
        """Convert an annotation AST node to a readable string when possible."""
        if annotation is None:
            return None
        try:
            return ast.unparse(annotation)
        except Exception:  # pragma: no cover - extremely uncommon and non-fatal.
            return None


def main() -> None:
    """CLI entrypoint for parsing a target Python file path."""
    parser = argparse.ArgumentParser(description="Parse a Python script using AST")
    parser.add_argument("file_path", help="Absolute or relative path to Python file")
    args = parser.parse_args()

    script_parser = MLScriptParser(args.file_path)
    imports = script_parser.extract_imports()
    functions = script_parser.extract_functions()

    if isinstance(imports, dict) and "error" in imports:
        result: Dict[str, Any] = imports
    elif isinstance(functions, dict) and "error" in functions:
        result = functions
    else:
        result = {
            "file_path": str(Path(args.file_path)),
            "imports": imports,
            "functions": functions,
        }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
