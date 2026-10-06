# External plugin contract

This directory contains documentation only. Pyfetto does not bundle plugin
implementations, native-format decoders or workload recipes. See the canonical
[scope and contribution policy](../README.md#scope-and-contributions).

## Installation and discovery

Keep plugins in a separate checkout, for example beneath `~/src/`. Install their
dependencies into the environment that runs Pyfetto, following the plugin's own
instructions. Set an absolute path to the directory whose immediate children
are plugin packages, not to an individual package:

```sh
export PYFETTO_PLUGINS_PATH="$HOME/src/example-plugins"
uv run pyfetto list
```

```text
example-plugins/
  example_adapter/
    __init__.py
    cli.py             # optional
    tests/             # plugin-owned tests
```

Do not clone over Pyfetto's non-empty `plugins/` directory. Existing local
packages beneath it remain supported and ignored by Git, except for this README.
Do not force-add their implementations to this repository.

`discover_plugins(plugins_dir=None)` resolves a non-empty `PYFETTO_PLUGINS_PATH`
first, then the explicit argument, then `plugins/` beside the source package.
The environment overrides even an explicit argument. Only immediate child
directories with `__init__.py` are loaded, in sorted directory-name order.
Absent, empty and documentation-only directories yield no plugins.

Default discovery is cached after scanning an existing directory. Changing the
environment afterwards does not invalidate that cache: restart the process to
switch installations. Explicit-directory calls rescan without replacing the
default cache, but still honour the environment. They are not isolated imports:
packages execute again and can retain imported submodules or other state.
Discovery adds the directory to `sys.path` and imports packages under
`plugins.<directory_name>`; relative imports are supported.

Plugins are trusted Python code executed during discovery. The loader is not a
sandbox, installer, dependency resolver or automatic trace-format detector.

## Registration

| Attribute | Contract |
|---|---|
| `PLUGIN_META` | Required object with non-empty string attributes `name`, `platform`, `version`, `description`. Dataclasses, Pydantic models and `SimpleNamespace` work; a dictionary does not provide this attribute-based interface. |
| `AVAILABLE_FUNCTIONS` | Required mapping of non-empty string names to callables; may be empty. These join the CLI analysis lookup. |
| `GRAPH_FUNCTIONS` | Optional mapping with the same key/value contract, exported lazily through `pyfetto.graphs`. |
| `PARSER_FUNCTIONS` | Optional mapping with the same contract, exported lazily through `pyfetto.perfetto_parser` for compatibility. This does not make its native format a core capability. |
| `cli.py:plugin_app` | Optional `typer.Typer` with an explicit non-empty command name, registered as a subcommand. |

The CLI lists `name` and `platform`; `version` and `description` remain available
on the descriptor. `platform` is descriptive, not a format/capability switch.
Mapping values are not invoked or signature-checked during discovery.

Minimal registration, without a parser implementation:

```python
from types import SimpleNamespace

PLUGIN_META = SimpleNamespace(
    name="Example adapter",
    platform="example",
    version="1.0",
    description="Separately maintained adapter",
)
AVAILABLE_FUNCTIONS = {}
```

Register actual callables in the external project. Missing required attributes
warn and skip the package. Malformed metadata/mappings or import/dependency
failures produce a descriptor with `error` and empty exports; other plugins and
core commands remain available. Invalid or failing optional CLIs warn but retain
valid library exports. This tightens validation of malformed registrations, not
the interface of conforming existing plugins.

Core exports take precedence. Duplicate plugin analysis, graph and parser names
use the first package in discovery order. Graph/parser exports are added on the
first missing-attribute lookup and appended to the module's `__all__`; ordinary
core imports need not load them eagerly. Existing direct imports remain supported;
this change does not introduce a separate parser namespace.

Core CLI command names are reserved; the first plugin subcommand with a name wins.
Repeated `create_app()` calls do not register duplicates. Switching installations
inside an already configured process is not a supported hot-reload mechanism.

## Library, CLI and data boundaries

An external parser owns decoding, optional tools and input conversion. Use the
adapter pattern: produce inputs for reusable analysis/graph functions, rather
than teaching core Perfetto processing to parse another format. Do not infer
format from suffixes or `platform` metadata.

`AVAILABLE_FUNCTIONS` join `pyfetto analyze`; they do not automatically become
library exports. That command supplies `trace_filename`/`trace_processor`
parameters and serialises DataFrames as CSV or other results as JSON. Decorated
functions follow `cli_registry.py`; undecorated functions use signatures/type
hints. Explicit backend options can initialise Perfetto before a function runs.
Native inputs should instead use the plugin's own CLI subcommand or library API,
with plugin-owned validation and errors, not core `query`/`analyze`.

There is no universal DataFrame shape. Read the exact graph's signature and
producer. For example, `create_cluster_parallelism_graph(df_parallelism,
cluster_map, ...)` consumes:

| Input | Meaning |
|---|---|
| `cluster` | Non-null string matching a key in `cluster_map`. |
| `active_cores` | Non-negative integer count, bounded by that cluster's CPU count. |
| `dur_ns` | Non-null, finite, non-negative numeric duration in nanoseconds for that cluster/count. |
| `cluster_map` | Mapping of cluster names to CPU-index lists. |

Aggregate rows per cluster/count in the adapter. Percentage plots require positive
total duration per cluster. The graph converts nanoseconds to seconds for display,
returns `None` and can save figures. Empty frames warn and return without a figure.
Invalid/missing columns do not have a standardised parser error: validate in the
adapter and raise useful exceptions before plotting instead of relying on incidental
pandas or plotting failures.

The models in `pyfetto/graphs/schemas/` are explicit validation helpers, not a
universal automatically enforced plotting interface. `ClusterParallelismSchema`
uses `parallelism` and `duration_ms`, whereas that graph uses `active_cores` and
`dur_ns`: explicitly rename and convert if using that model. Its strict/coercing
validation rejects extra columns, nulls and negative values. An empty correctly
typed frame can validate without producing a graph. Other models also have
established display units, such as `FreqIdleSchema.frequency_mhz` and `duration_ms`;
do not silently substitute kHz or nanoseconds. Existing schemas/units are unchanged.

External projects must test their actual conversion, tools, errors, null/empty
inputs and output schemas. Synthetic core tests certify the registration contract,
not external decoders or device coverage.

## Testing and contribution checks

See [plugin tests](../tests/README.md#plugin-tests). Runtime and optional pytest
discovery honour `PYFETTO_PLUGINS_PATH`; core-only checks isolate installed plugins
whilst exercising synthetic packages.

The normal core suite checks Git's index and rejects entries under `plugins/`
except this regular README, including force-added code, symlinks and Git links.
Ignored local installations remain usable. Distribution checks exclude the entire
directory from wheels and source archives.

This is not a semantic classifier or server-side push rule. Authors/reviewers
must also apply the scope policy elsewhere, including notebooks and examples.
