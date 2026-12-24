# Registro de Auditoría Pre-Commit

| BLOQUE | ARCHIVO / VAR | ESTADO | VERIFICACIÓN |
| :--- | :--- | :--- | :--- |
| **UNIDADES_SI** | `data/parametros_simbolicos.csv` | `[OK]` | Unidades SI explícitas y variables sin respaldo marcadas `NO_CONFIRMADO`. |
| **EVIDENCIA** | `README.md`, `docs/documento_tecnico_base.md` | `[OK]` | Etiquetas `[HECHO]`, `[MODELO]`, `[HIPÓTESIS]`, `[NO_CONFIRMADO]` aplicadas. |
| **ECUACIONES** | `src/quantum_core/`, `src/chem_bio_meta/`, `src/algorithms/` | `[OK]` | Notación uniforme y modo simulación declarado. |
| **LIMPIEZA_REPO** | `.gitignore`, `.env.example`, `LICENSE`, `CITATION.cff` | `[OK]` | Sin secretos, temporales ni binarios pesados; licencia MIT consistente. |

**Veredicto:** `PASS` (sujeto a validación continua mediante `python src/bots/repo_auditor.py` y `pytest -q`).
