"""
OpenSpec Validator – agent contract validation via OpenSpec CLI.

Wraps ``deps/OpenSpec`` (fission-ai/OpenSpec) TypeScript CLI to validate
``specs/agent_contracts.yaml`` against OpenSpec schemas at build time.

Since OpenSpec is TypeScript, this adapter invokes the CLI via subprocess.
Falls back to basic YAML schema validation when Node.js is unavailable.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_DEPS_DIR = Path(__file__).resolve().parent.parent.parent / "deps" / "OpenSpec"
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class OpenSpecValidator:
    """OpenSpec agent contract validation.

    Provides:
    * Validate agent_contracts.yaml against OpenSpec schemas
    * Generate spec reports
    * Check spec compliance at build time
    """

    def __init__(self) -> None:
        self._cli_path: Path | None = None
        self._available = False
        self._backend = "none"
        self._init_openspec()

    @property
    def available(self) -> bool:
        return self._available

    def _init_openspec(self) -> None:
        """Detect OpenSpec CLI or Node.js availability."""
        # Check for npx-runnable openspec
        openspec_bin = _DEPS_DIR / "bin" / "openspec.js"
        if openspec_bin.exists():
            try:
                result = subprocess.run(
                    ["node", str(openspec_bin), "--version"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    cwd=str(_DEPS_DIR),
                )
                if result.returncode == 0:
                    self._cli_path = openspec_bin
                    self._available = True
                    self._backend = "cli"
                    logger.info("openspec_init", backend="cli", version=result.stdout.strip())
                    return
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass

        # Check npx availability
        try:
            result = subprocess.run(
                ["npx", "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0 and (_DEPS_DIR / "package.json").exists():
                self._available = True
                self._backend = "npx"
                logger.info("openspec_init", backend="npx")
                return
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Fallback: basic YAML validation
        try:
            import yaml  # noqa: F401
            self._available = True
            self._backend = "yaml"
            logger.info("openspec_init", backend="yaml_fallback")
        except ImportError:
            logger.info("openspec_unavailable", note="Install Node.js or PyYAML")

    def validate(
        self,
        spec_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Validate an agent contract spec file.

        Parameters
        ----------
        spec_path:
            Path to YAML spec file. Defaults to ``specs/agent_contracts.yaml``.

        Returns
        -------
        dict
            Validation result with ``valid``, ``errors``, ``warnings``.
        """
        path = Path(spec_path) if spec_path else _PROJECT_ROOT / "specs" / "agent_contracts.yaml"
        if not path.exists():
            return {"valid": False, "errors": [f"Spec file not found: {path}"], "warnings": []}

        if self._backend == "cli":
            return self._validate_cli(path)
        elif self._backend == "npx":
            return self._validate_npx(path)
        elif self._backend == "yaml":
            return self._validate_yaml(path)
        return {"valid": False, "errors": ["No validation backend available"], "warnings": []}

    def _validate_cli(self, path: Path) -> dict[str, Any]:
        """Validate using OpenSpec CLI directly."""
        try:
            result = subprocess.run(
                ["node", str(self._cli_path), "validate", str(path.resolve())],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(_DEPS_DIR),
            )
            if result.returncode == 0:
                return {"valid": True, "errors": [], "warnings": [], "output": result.stdout.strip()}
            else:
                return {
                    "valid": False,
                    "errors": [result.stderr.strip() or result.stdout.strip()],
                    "warnings": [],
                }
        except Exception as exc:
            return {"valid": False, "errors": [str(exc)], "warnings": []}

    def _validate_npx(self, path: Path) -> dict[str, Any]:
        """Validate using npx openspec."""
        try:
            result = subprocess.run(
                ["npx", "--yes", "@fission-ai/openspec", "validate", str(path.resolve())],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=str(_DEPS_DIR),
            )
            if result.returncode == 0:
                return {"valid": True, "errors": [], "warnings": [], "output": result.stdout.strip()}
            else:
                return {
                    "valid": False,
                    "errors": [result.stderr.strip() or result.stdout.strip()],
                    "warnings": [],
                }
        except Exception as exc:
            return {"valid": False, "errors": [str(exc)], "warnings": []}

    def _validate_yaml(self, path: Path) -> dict[str, Any]:
        """Fallback: basic YAML structure validation."""
        import yaml

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)

            errors: list[str] = []
            warnings: list[str] = []

            if not isinstance(data, dict):
                errors.append("Root must be a YAML mapping")
                return {"valid": False, "errors": errors, "warnings": warnings}

            # Check required top-level keys
            expected_keys = {"agents", "version"}
            missing = expected_keys - set(data.keys())
            for key in missing:
                warnings.append(f"Missing recommended top-level key: {key}")

            # Check agent definitions
            agents = data.get("agents", data)
            if isinstance(agents, dict):
                for name, spec in agents.items():
                    if isinstance(spec, dict):
                        if "role" not in spec and "description" not in spec:
                            warnings.append(f"Agent '{name}' missing role/description")
                        if "inputs" not in spec and "outputs" not in spec:
                            warnings.append(f"Agent '{name}' missing inputs/outputs contract")

            valid = len(errors) == 0
            return {"valid": valid, "errors": errors, "warnings": warnings}

        except yaml.YAMLError as exc:
            return {"valid": False, "errors": [f"YAML parse error: {exc}"], "warnings": []}

    def get_mcp_tools(self) -> list[dict[str, str]]:
        return [
            {
                "name": "validate_agent_contract",
                "description": "Validate agent contract YAML against OpenSpec schemas",
            },
        ]
