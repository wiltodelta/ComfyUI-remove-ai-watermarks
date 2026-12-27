"""Tests for release workflow wiring."""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def test_sync_publish_checks_out_the_synchronized_commit() -> None:
    publish = (_ROOT / ".github/workflows/publish.yml").read_text()
    sync = (_ROOT / ".github/workflows/sync-library.yml").read_text()

    assert "checkout_ref:" in publish
    assert "ref: ${{ inputs.checkout_ref || github.sha }}" in publish
    assert "checkout_ref: main" in sync


def test_publish_action_preserves_the_prepared_checkout() -> None:
    publish = (_ROOT / ".github/workflows/publish.yml").read_text()

    assert "skip_checkout: true" in publish


def test_publish_verifies_registry_state_after_action_failure() -> None:
    publish = (_ROOT / ".github/workflows/publish.yml").read_text()

    assert "id: publish" in publish
    assert "continue-on-error: true" in publish
    assert "steps.publish.outcome == 'success' || steps.publish.outcome == 'failure'" in publish
    assert "Verify published node version" in publish
    # Comfy-Org/publish-node-action@main activates Python 3.10 on PATH, so post-publish checks cannot import tomllib.
    assert "tomllib" not in publish
    assert 'row["status"] == "NodeVersionStatusActive"' in publish
    assert "NodeVersionStatusFlagged" in publish


def test_comfyignore_allowlist_and_shipped_python_ast_avoid_subprocess() -> None:
    import ast
    import re
    import textwrap

    lines = [
        line.strip()
        for line in (_ROOT / ".comfyignore").read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines[0] == "*"
    allowed = {entry.removeprefix("!/") for entry in lines[1:] if entry.startswith("!/")}
    assert allowed == {
        "LICENSE",
        "README.md",
        "__init__.py",
        "nodes.py",
        "operation_nodes.py",
        "pyproject.toml",
        "requirements.txt",
        "example_workflows/Detect AI images.json",
        "example_workflows/Clean on CPU.json",
        "example_workflows/Clean with RAIW API.json",
    }
    for rel in sorted(allowed):
        path = _ROOT / rel
        assert path.is_file(), rel
        if path.suffix == ".py":
            tree = ast.parse(path.read_text(), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(alias.name != "subprocess" for alias in node.names), rel
                elif isinstance(node, ast.ImportFrom):
                    assert node.module != "subprocess", rel

    publish = (_ROOT / ".github/workflows/publish.yml").read_text()
    match = re.search(r"python -c '\n(.*?)\n\s*' \"\$node_version\"", publish, flags=re.DOTALL)
    assert match is not None
    ast.parse(textwrap.dedent(match.group(1)), feature_version=(3, 10))


def test_sync_retries_pypi_release_visibility() -> None:
    sync = (_ROOT / ".github/workflows/sync-library.yml").read_text()

    assert "for attempt in $(seq 1 30)" in sync
    assert "https://pypi.org/simple/remove-ai-watermarks/" in sync
    assert "application/vnd.pypi.simple.v1+json" in sync
    assert "--compressed" in sync
    assert "remove_ai_watermarks-${library_version}-" in sync
    assert "Published release is not visible on PyPI yet" in sync
    assert "did not become visible on PyPI" in sync


def test_test_script_retries_uncached_pip_installs() -> None:
    test_script = (_ROOT / "scripts/test.sh").read_text()

    assert "python -m pip install --no-cache-dir" in test_script
    assert "for attempt in $(seq 1 5)" in test_script
    assert "python -m pip install --requirement requirements.txt pytest" in test_script
