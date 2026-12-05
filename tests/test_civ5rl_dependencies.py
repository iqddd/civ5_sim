"""Enforce layer boundaries and keep CLI tools out of package dependencies."""

import ast
from importlib.util import resolve_name
from pathlib import Path

from civ5rl import _ALIASES

ROOT = Path(__file__).resolve().parent.parent / "civ5rl"
LOWER_LAYERS = {"core", "provenance", "protocols", "engine"}
REPORTING_LEAVES = (
    "civ5rl.core",
    "civ5rl.protocols",
    "civ5rl.provenance",
    "civ5rl.reporting",
    "civ5rl.engine.runtime.telemetry",
    "civ5rl.engine.runtime.telemetry_analysis",
)


def includes(module, namespace):
    return module == namespace or module.startswith(namespace + ".")


def canonical_module(module):
    parts = module.split(".", 2)
    if len(parts) > 1 and parts[0] == "civ5rl" and parts[1] in _ALIASES:
        return ".".join((parts[0], _ALIASES[parts[1]], *parts[2:]))
    return module


def imported_modules(tree, package):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                yield node.lineno, item.name
        elif isinstance(node, ast.ImportFrom):
            name = "." * node.level + (node.module or "")
            base = resolve_name(name, package) if node.level else name
            yield node.lineno, base
            for item in node.names:
                yield node.lineno, f"{base}.{item.name}"
        elif isinstance(node, ast.Call) and node.args:
            function = node.func
            name = (
                function.id
                if isinstance(function, ast.Name)
                else getattr(function, "attr", None)
            )
            argument = node.args[0]
            if (
                name in {"import_module", "__import__"}
                and isinstance(argument, ast.Constant)
                and isinstance(argument.value, str)
            ):
                yield node.lineno, resolve_name(argument.value, package)


def test_civ5rl_dependency_direction():
    violations = []
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        layer = relative.parts[0]
        package = ".".join((ROOT.name, *relative.parent.parts))
        forbidden = ["tests", "civ5rl.tests", "tools", "civ5rl.tools"]
        if layer in LOWER_LAYERS | {"reporting"}:
            forbidden.append("civ5rl.experiments")
        if layer in LOWER_LAYERS:
            forbidden.append("civ5rl.reporting")
        if layer in {"protocols", "provenance"}:
            forbidden.append("civ5rl.engine")
        if layer == "provenance":
            forbidden.append("civ5rl.protocols")
        if layer == "engine":
            forbidden.extend(("deploy", "civ5rl.deploy"))
        if relative.parts[:2] == ("engine", "imitation"):
            forbidden.extend(("civ5rl.engine.ppo", "civ5rl.ppo", "civ5rl.ppo_fast"))
        for line, module in imported_modules(ast.parse(path.read_bytes()), package):
            module = canonical_module(module)
            core_boundary = (
                layer == "core" and includes(module, "civ5rl") and not includes(module, "civ5rl.core")
            )
            reporting_boundary = (
                layer == "reporting" and includes(module, "civ5rl")
                and not any(includes(module, allowed) for allowed in REPORTING_LEAVES)
            )
            if core_boundary or reporting_boundary or any(includes(module, name) for name in forbidden):
                violations.append(f"{relative.as_posix()}:{line} imports {module}")
    assert not violations, "\n".join(violations)
