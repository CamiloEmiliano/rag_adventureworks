"""Generate a UML class diagram for this workspace using Graphviz.

This script scans Python files, extracts classes/methods/attributes with AST,
infers inheritance and association relationships, and writes project_uml.png.
"""

from __future__ import annotations

import ast
import shutil
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

try:
    from graphviz import Digraph
    from graphviz.backend.execute import ExecutableNotFound
except Exception as exc:
    raise RuntimeError(
        "Missing Python dependency 'graphviz'. Install it with: pip install graphviz"
    ) from exc


SKIP_DIRS = {".git", ".venv", "__pycache__"}


@dataclass
class ClassInfo:
    """Container for class metadata used to build UML nodes and edges."""

    class_id: str
    name: str
    module: str
    file_path: Path
    is_test_class: bool
    bases: list[str] = field(default_factory=list)
    attributes: list[str] = field(default_factory=list)
    methods: list[str] = field(default_factory=list)


def is_skipped(path: Path) -> bool:
    """Return True if path is inside a directory that should not be scanned."""
    return any(part in SKIP_DIRS for part in path.parts)


def python_files(root: Path) -> Iterable[Path]:
    """Yield Python source files under the project root."""
    for path in root.rglob("*.py"):
        if is_skipped(path):
            continue
        yield path


def module_name_from_path(root: Path, file_path: Path) -> str:
    """Build a dotted module path from a file path relative to project root."""
    rel = file_path.relative_to(root)
    if rel.stem == "__init__":
        return ".".join(rel.parts[:-1])
    return ".".join(rel.with_suffix("").parts)


def dotted_name(node: ast.AST | None) -> str:
    """Convert a Name/Attribute node to dotted text where possible."""
    if node is None:
        return ""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        left = dotted_name(node.value)
        return f"{left}.{node.attr}" if left else node.attr
    if isinstance(node, ast.Subscript):
        return dotted_name(node.value)
    return ""


def names_from_annotation(node: ast.AST | None) -> set[str]:
    """Extract candidate type names from an annotation AST subtree."""
    if node is None:
        return set()

    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id)
        elif isinstance(child, ast.Attribute):
            name = dotted_name(child)
            if name:
                names.add(name.split(".")[-1])
    return names


def method_signature(method_node: ast.FunctionDef) -> str:
    """Build a compact method signature for UML method compartment."""
    is_static = any(
        isinstance(dec, ast.Name) and dec.id == "staticmethod" for dec in method_node.decorator_list
    )
    is_classmethod = any(
        isinstance(dec, ast.Name) and dec.id == "classmethod" for dec in method_node.decorator_list
    )

    params: list[str] = []
    for idx, arg in enumerate(method_node.args.args):
        # Hide implicit receivers for readability.
        if idx == 0 and arg.arg in {"self", "cls"}:
            continue
        params.append(arg.arg)

    prefix = ""
    if is_static:
        prefix = "[static] "
    elif is_classmethod:
        prefix = "[class] "

    return f"{prefix}{method_node.name}({', '.join(params)})"


def escape_record_text(text: str) -> str:
    """Escape characters that have special meaning in Graphviz record labels."""
    escaped = text.replace("\\", "\\\\")
    for ch in ("{", "}", "|", "<", ">"):
        escaped = escaped.replace(ch, f"\\{ch}")
    return escaped


def extract_class_info(root: Path, file_path: Path) -> tuple[list[ClassInfo], ast.Module]:
    """Parse one Python file and return discovered class metadata."""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    module = module_name_from_path(root, file_path)

    classes: list[ClassInfo] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue

        class_id = f"{module}.{node.name}"
        info = ClassInfo(
            class_id=class_id,
            name=node.name,
            module=module,
            file_path=file_path,
            is_test_class="tests" in file_path.parts,
            bases=[dotted_name(base).split(".")[-1] for base in node.bases if dotted_name(base)],
        )

        class_attrs: list[str] = []
        methods: list[str] = []

        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                methods.append(method_signature(item))

                # Infer instance attributes from assignments in __init__.
                if item.name == "__init__":
                    for inner in ast.walk(item):
                        if isinstance(inner, ast.Assign):
                            for target in inner.targets:
                                if (
                                    isinstance(target, ast.Attribute)
                                    and isinstance(target.value, ast.Name)
                                    and target.value.id == "self"
                                ):
                                    class_attrs.append(target.attr)
                        elif isinstance(inner, ast.AnnAssign):
                            target = inner.target
                            if (
                                isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name)
                                and target.value.id == "self"
                            ):
                                class_attrs.append(target.attr)

            # Collect class-level fields (important for Pydantic/dataclass-like models).
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                class_attrs.append(item.target.id)
            elif isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        class_attrs.append(target.id)

        info.attributes = sorted(set(class_attrs))
        info.methods = sorted(set(methods))
        classes.append(info)

    return classes, tree


def collect_associations(
    trees_by_file: dict[Path, ast.Module],
    classes_by_file: dict[Path, list[ClassInfo]],
    classes_by_name: dict[str, list[str]],
) -> set[tuple[str, str]]:
    """Infer association edges between discovered classes.

    Associations are inferred from:
    - class member type annotations
    - method argument/return annotations
    - constructor/method call sites inside class methods
    - module-level function usage (links module's classes to used classes)
    """

    associations: set[tuple[str, str]] = set()

    def resolve_unique_class_ids(name: str) -> list[str]:
        return classes_by_name.get(name, [])

    for file_path, tree in trees_by_file.items():
        file_classes = classes_by_file.get(file_path, [])
        file_class_ids = [c.class_id for c in file_classes]
        # Map class ids to their AST class nodes.
        class_nodes = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for class_info in file_classes:
                    if class_info.name == node.name:
                        class_nodes[class_info.class_id] = node
                        break

        for class_id in file_class_ids:
            class_node = class_nodes.get(class_id)
            if class_node is None:
                continue

            for item in class_node.body:
                # Field annotation associations.
                if isinstance(item, ast.AnnAssign):
                    for name in names_from_annotation(item.annotation):
                        for target_id in resolve_unique_class_ids(name):
                            if target_id != class_id:
                                associations.add((class_id, target_id))

                if isinstance(item, ast.FunctionDef):
                    # Method type annotation associations.
                    for arg in item.args.args + item.args.kwonlyargs:
                        for name in names_from_annotation(arg.annotation):
                            for target_id in resolve_unique_class_ids(name):
                                if target_id != class_id:
                                    associations.add((class_id, target_id))

                    for name in names_from_annotation(item.returns):
                        for target_id in resolve_unique_class_ids(name):
                            if target_id != class_id:
                                associations.add((class_id, target_id))

                    # Method body call-site associations.
                    for inner in ast.walk(item):
                        if isinstance(inner, ast.Call):
                            called = dotted_name(inner.func).split(".")[-1]
                            for target_id in resolve_unique_class_ids(called):
                                if target_id != class_id:
                                    associations.add((class_id, target_id))

        # Module-level usage: tie a module's classes to classes used by module functions.
        referenced_names: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Name):
                        referenced_names.add(inner.id)
                    elif isinstance(inner, ast.Call):
                        called = dotted_name(inner.func).split(".")[-1]
                        if called:
                            referenced_names.add(called)

        module_target_ids: set[str] = set()
        for name in referenced_names:
            for target_id in resolve_unique_class_ids(name):
                module_target_ids.add(target_id)

        for source in file_class_ids:
            for target in module_target_ids:
                if source != target:
                    associations.add((source, target))

    return associations


def build_uml_graph(
    classes: list[ClassInfo],
    inheritance_edges: set[tuple[str, str]],
    association_edges: set[tuple[str, str]],
    output_stem: Path,
) -> Path:
    """Create and render the UML diagram as PNG."""
    dot = Digraph("project_uml", format="png")
    dot.attr(rankdir="LR", fontname="Helvetica", fontsize="10")
    dot.attr("node", shape="record", fontname="Helvetica", fontsize="10")
    dot.attr("edge", fontname="Helvetica", fontsize="9")

    class_ids = {c.class_id for c in classes}

    # Draw class nodes.
    for cls in sorted(classes, key=lambda c: c.class_id):
        attrs = "".join(f"+ {escape_record_text(a)}\\l" for a in cls.attributes) or "\\l"
        methods = "".join(f"+ {escape_record_text(m)}\\l" for m in cls.methods) or "\\l"
        title = escape_record_text(f"{cls.name}\\n({cls.module})")
        label = "{" + title + "|" + attrs + "|" + methods + "}"
        fillcolor = "#E8F5E9" if not cls.is_test_class else "#F5F5F5"
        dot.node(
            cls.class_id,
            label=label,
            style="filled,rounded",
            fillcolor=fillcolor,
            color="#37474F",
        )

    # Add external base nodes when base classes are not defined in the project.
    external_bases: set[str] = set()
    for _, base in inheritance_edges:
        if base not in class_ids:
            external_bases.add(base)
    for base in sorted(external_bases):
        dot.node(
            base,
            label="{" + base + "|external base}" if base else "{ExternalBase|external base}",
            style="filled,dashed",
            fillcolor="#FFF3E0",
            color="#8D6E63",
        )

    # Inheritance edges.
    for child, parent in sorted(inheritance_edges):
        parent_id = parent if parent in class_ids else parent
        if not parent_id:
            continue
        dot.edge(child, parent_id, arrowhead="empty", style="solid", label="inherits")

    # Association edges.
    for source, target in sorted(association_edges):
        if source in class_ids and target in class_ids:
            dot.edge(source, target, arrowhead="vee", style="dashed", label="uses")

    try:
        rendered = Path(dot.render(filename=str(output_stem), cleanup=True))
    except ExecutableNotFound as exc:
        raise RuntimeError(
            "Graphviz executable 'dot' was not found on PATH. "
            "Install Graphviz system binaries (for example: sudo apt install graphviz), "
            "then rerun this script."
        ) from exc
    return rendered


def main() -> None:
    """Scan workspace and generate project_uml.png in the current directory."""
    root = Path(__file__).resolve().parent

    if shutil.which("dot") is None:
        raise RuntimeError(
            "Graphviz executable 'dot' is not available on PATH. "
            "Install Graphviz binaries first (for example: sudo apt install graphviz)."
        )

    classes: list[ClassInfo] = []
    trees_by_file: dict[Path, ast.Module] = {}
    classes_by_file: dict[Path, list[ClassInfo]] = {}

    for py_file in python_files(root):
        parsed_classes, tree = extract_class_info(root, py_file)
        trees_by_file[py_file] = tree
        classes_by_file[py_file] = parsed_classes
        classes.extend(parsed_classes)

    # Resolve class name -> class ids to support relationship inference.
    classes_by_name: dict[str, list[str]] = {}
    for cls in classes:
        classes_by_name.setdefault(cls.name, []).append(cls.class_id)

    # Build inheritance edges.
    inheritance_edges: set[tuple[str, str]] = set()
    for cls in classes:
        for base in cls.bases:
            if not base:
                continue
            targets = classes_by_name.get(base)
            if targets:
                for target_id in targets:
                    inheritance_edges.add((cls.class_id, target_id))
            else:
                inheritance_edges.add((cls.class_id, base))

    association_edges = collect_associations(
        trees_by_file=trees_by_file,
        classes_by_file=classes_by_file,
        classes_by_name=classes_by_name,
    )

    output = build_uml_graph(
        classes=classes,
        inheritance_edges=inheritance_edges,
        association_edges=association_edges,
        output_stem=root / "project_uml",
    )
    print(f"UML diagram generated: {output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"UML generation failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
