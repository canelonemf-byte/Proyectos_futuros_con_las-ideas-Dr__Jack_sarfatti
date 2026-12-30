# Proyecto Cuántico-Multiescala

Marco científico y computacional que acopla **nanotecnología**, **metamateriales**, **química reactiva**, **biología/biosensado**, **mecánica cuántica** y **algoritmos híbridos** sobre escalas logarítmicas y variable compleja, junto con un servicio **FastAPI** resiliente para orquestación y observabilidad.

> **Estado de ejecución:** Modo de simulación clásica/híbrida (`QUANTUM_BACKEND_MODE=simulator`). No se asume hardware cuántico real ni resultados experimentales no verificados.

## Criterio de Evidencia y Rigor Científico

Todo el contenido técnico, ecuaciones y parámetros de este repositorio se clasifica estrictamente en cuatro niveles:

* **`[HECHO]`**: principios físicos, matemáticos o resultados teóricos establecidos.
* **`[MODELO]`**: formulación matemática, simulación o arquitectura propuesta pendiente de validación experimental integrada.
* **`[HIPÓTESIS]`**: acoplamiento o desempeño esperado sujeto a verificación empírica.
* **`[NO_CONFIRMADO: <variable>]`**: parámetro físico, biológico o de hardware cuántico sin medición verificada asignada todavía.

## Arquitectura de Agentes y Bots

* **`ORQ-01`** (`SUB-ORQ-PLAN`, `SUB-ORQ-AUDIT`): coordinación, control de unidades SI, contraste con cotas experimentales (MICROSCOPE) y trazabilidad de evidencias.
* **`QMETA-02`** (`SUB-Q-CIRC`, `SUB-META-WAVE`): Hamiltonianos parametrizados $\hat{H}(\boldsymbol{\theta})$ y respuesta electromagnética compleja $\varepsilon(\omega), \mu(\omega)$ (Drude-Lorentz).
* **`CHEMBIO-03`** (`SUB-CHEM-KIN`, `SUB-BIO-SENS`): reacción-difusión conservativa, orden de Fröhlich y transducción logarítmica.
* **`ALGMATH-04`** (`SUB-ALG-OPT`, `SUB-MATH-ANAL`): optimización híbrida cuántico-clásica, regularización logarítmica y estabilidad espectral.
* **`BOT-GITHUB-05`** (`SUB-BOT-REPO`, `SUB-BOT-DOC`): higiene de archivos, ausencia de duplicados y validación pre-commit.

## Estructura del Repositorio

* `docs/`: memoria técnica, arquitectura del enjambre y registro de auditoría.
* `src/quantum_core/`, `src/chem_bio_meta/`, `src/algorithms/`, `src/bots/`: núcleo científico, dispersión espectral, optimización híbrida y auditoría pre-commit.
* `src/service/`: API FastAPI (`/health`, `/metrics`, `/v1/generate`, `/v1/agents/run`), *circuit breaker* por proveedor, métricas Prometheus y cadena de *fallback* (`AGsGPT-LoRA` -> `OpenAI` -> `Anthropic` -> `local_simulator`).
* `deploy/`: `Containerfile`, `docker-compose.yml`, configuración de Prometheus, reglas de Alertmanager y unidad `systemd`.
* `data/`: tabla canónica de variables simbólicas, unidades SI y estado de confirmación.
* `tests/`: verificación automatizada de estructura, física numérica, API y *circuit breaker*.

## Validación Rápida Pre-Commit y Ejecución

```bash
python src/bots/repo_auditor.py
PYTHONPATH=src python -m unittest discover -s tests -v
# Arranque local del servicio FastAPI:
PYTHONPATH=src uvicorn service.api:app --host 0.0.0.0 --port 8000
```

## Atribución al Dr. Jack Sarfatti y Autoría

- **Atribución de ideas de base:** Las ideas y propuestas teóricas de partida relacionadas con metamateriales, métricas efectivas y física especulativa referenciadas en este repositorio (por ejemplo, en `src/chem_bio_meta/ligo_dsi_analyzer.py`) pertenecen al **Dr. Jack Sarfatti** y se citan exclusivamente como hipótesis de trabajo (`[HIPÓTESIS]` / `E0`). Ver [NOTICE.md](NOTICE.md).
- **Autoría del código y documentación propia:** Lázaro López Paz, El Prat de Llobregat, Barcelona, España, con asistencia de inteligencia artificial (investigador independiente, sin afiliación institucional). ORCID: [0000-0001-8601-1963](https://orcid.org/0000-0001-8601-1963).
