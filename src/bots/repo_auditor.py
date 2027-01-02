"""Auditor pre-commit para BOT-GITHUB-05 y SUB-ORQ-AUDIT."""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN_SUFFIXES = {".tmp", ".temp", ".bak", ".swp", ".swo", ".log", ".orig"}
FORBIDDEN_NAMES = {".env", "Thumbs.db", ".DS_Store"}
REQUIRED_FILES = [
    ".gitignore",
    ".env.example",
    "LICENSE",
    "CITATION.cff",
    "README.md",
    "pyproject.toml",
    "docs/documento_tecnico_base.md",
    "docs/arquitectura_agentes.md",
    "docs/auditoria_precommit.md",
    "data/parametros_simbolicos.csv",
    "src/quantum_core/ansatz_hamiltonian.py",
    "src/chem_bio_meta/coupled_models.py",
    "src/chem_bio_meta/spectral_and_bounds.py",
    "src/chem_bio_meta/ligo_dsi_analyzer.py",
    "src/algorithms/hybrid_optimizer.py",
    "src/bots/repo_auditor.py",
    "src/service/api.py",
    "src/service/providers.py",
    "src/service/circuit_breaker.py",
    "src/service/metrics.py",
    "src/service/agent_swarm.py",
    "scripts/analyze_ligo_cli.py",
    "deploy/Containerfile",
    "deploy/docker-compose.yml",
    "deploy/prometheus/prometheus.yml",
    "deploy/prometheus/alert_rules.yml",
    "deploy/alertmanager/alertmanager.yml",
    "deploy/systemd/proyecto-cuantico.service",
    "tests/test_dimensional_and_io.py",
    "tests/test_service_and_spectral.py",
    "tests/test_ligo_dsi.py",
    "tests/test_ligo_cli_and_gwosc.py",
]
VALID_EVIDENCE = {"HECHO", "MODELO", "HIPOTESIS", "NO_CONFIRMADO"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(root: Path = ROOT) -> tuple[bool, list[str]]:
    """Ejecuta auditoría de estructura, duplicados, archivos prohibidos y CSV."""
    errors: list[str] = []

    for rel in REQUIRED_FILES:
        if not (root / rel).is_file():
            errors.append(f"[BLOCK] Archivo requerido faltante: {rel}")

    hashes: dict[str, list[str]] = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if ".git" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.name in FORBIDDEN_NAMES or p.suffix in FORBIDDEN_SUFFIXES:
            errors.append(f"[BLOCK] Archivo prohibido detectado: {p.relative_to(root)}")
        if p.stat().st_size > 0 and p.name != "__init__.py":
            digest = _sha256(p)
            hashes.setdefault(digest, []).append(str(p.relative_to(root)))

    for digest, paths in hashes.items():
        if len(paths) > 1:
            errors.append(f"[BLOCK] Archivos duplicados ({digest[:8]}): {paths}")

    csv_path = root / "data/parametros_simbolicos.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            expected_cols = {
                "variable",
                "simbolo_latex",
                "unidad_si_o_adim",
                "estado_evidencia",
                "valor_o_rango_simbolico",
                "notas",
            }
            if not reader.fieldnames or not expected_cols.issubset(set(reader.fieldnames)):
                errors.append("[BLOCK] Columnas faltantes en data/parametros_simbolicos.csv")
            else:
                for idx, row in enumerate(reader, start=2):
                    if not row["unidad_si_o_adim"].strip():
                        errors.append(f"[BLOCK] Unidad SI vacía en fila {idx} del CSV")
                    if row["estado_evidencia"].strip() not in VALID_EVIDENCE:
                        errors.append(f"[BLOCK] Estado de evidencia inválido en fila {idx}: {row['estado_evidencia']}")

    return len(errors) == 0, errors


def main() -> int:
    ok, errors = run_audit()
    if ok:
        print("AUDITORIA PRE-COMMIT: PASS")
        return 0
    for err in errors:
        print(err)
    print("AUDITORIA PRE-COMMIT: BLOCK")
    return 1


if __name__ == "__main__":
    sys.exit(main())
