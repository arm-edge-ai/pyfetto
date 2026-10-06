"""Synthetic registration packages, never native-format decoders."""

from pathlib import Path


METADATA = """from types import SimpleNamespace
PLUGIN_META = SimpleNamespace(
    name='Example', platform='synthetic', version='1.0', description='Test stub'
)
"""


def write_plugin(root: Path, name: str = "example", *, cli: str | None = None) -> Path:
    """Create a plugin with synthetic exports and an optional named CLI."""
    package = root / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        METADATA
        + "def example_value():\n    return 'synthetic'\n"
        + "AVAILABLE_FUNCTIONS = {'example_value': example_value}\n"
        + "GRAPH_FUNCTIONS = {'example_graph': example_value}\n"
        + "PARSER_FUNCTIONS = {'example_parser': example_value}\n",
        encoding="utf-8",
    )
    if cli is not None:
        (package / "cli.py").write_text(
            "import typer\nfrom . import example_value\n"
            f"plugin_app = typer.Typer(name={cli!r})\n"
            "@plugin_app.command()\ndef inspect_native(source: str):\n"
            "    typer.echo(source + ':' + example_value())\n",
            encoding="utf-8",
        )
    return package
