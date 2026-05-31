import os
import ast

# Point at the actual package root (src/lida). The previous value ("../lida")
# referenced a phantom directory, so every check below passed vacuously.
PROJ_ROOT = os.path.join(os.path.dirname(__file__), "..", "src", "lida")


def get_imports(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        try:
            tree = ast.parse(f.read(), filename=file_path)
        except Exception:
            return []

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(n.name for n in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    return imports


def _py_files(subdir):
    root_dir = os.path.join(PROJ_ROOT, subdir)
    assert os.path.isdir(root_dir), f"expected package dir missing: {root_dir}"
    for root, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".py"):
                yield os.path.join(root, file)


def test_domain_layer_independence():
    """The domain is the dependency sink: it imports nothing from the outer layers."""
    forbidden = ("lida.infrastructure", "lida.application", "lida.components", "lida.web")
    scanned = 0
    for path in _py_files("domain"):
        scanned += 1
        for imp in get_imports(path):
            for bad in forbidden:
                assert bad not in imp, f"{os.path.basename(path)} imports outer layer: {imp}"
    assert scanned > 0, "no domain files scanned — package layout regression"


def test_domain_free_of_delivery_frameworks():
    """Domain models/ports stay free of web and LLM frameworks (delivery/infra concerns)."""
    forbidden = ("fastapi", "uvicorn", "litellm", "openai")
    for path in _py_files("domain"):
        for imp in get_imports(path):
            assert not any(imp == f or imp.startswith(f + ".") for f in forbidden), (
                f"{os.path.basename(path)} imports a delivery/infra framework: {imp}"
            )


def test_adapters_depend_on_domain():
    """Each adapter implements a domain port, so it must reference lida.domain."""
    scanned = 0
    for path in _py_files("infrastructure/adapters"):
        if os.path.basename(path) == "__init__.py":
            continue
        scanned += 1
        imports = get_imports(path)
        assert any("lida.domain" in imp for imp in imports), (
            f"adapter {os.path.basename(path)} does not depend on lida.domain"
        )
    assert scanned > 0, "no adapters scanned — package layout regression"
