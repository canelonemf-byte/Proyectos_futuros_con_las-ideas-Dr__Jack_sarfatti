# Arquitectura de Agentes, Subagentes y Protocolo de Auditoría

## 1. Enjambre Científico (`proyecto-cuantico-multiescala`)

* **`ORQ-01` (Orquestador Principal)**
  * `SUB-ORQ-PLAN`: desglose de tareas multiescala y control de alcance.
  * `SUB-ORQ-AUDIT`: validación de unidades SI, coherencia notacional y etiquetado (`[HECHO]`, `[MODELO]`, `[HIPÓTESIS]`, `[NO_CONFIRMADO]`).
* **`QMETA-02` (Núcleo Cuántico y Metamateriales)**
  * `SUB-Q-CIRC`: construcción de Hamiltonianos parametrizados $\hat{H}(\boldsymbol{\theta})$ en modo simulación.
  * `SUB-META-WAVE`: respuesta dispersiva compleja $\varepsilon(\omega, \mathbf{k})$, $\mu(\omega, \mathbf{k})$ y factor de Purcell $F_p$.
* **`CHEMBIO-03` (Química Reactiva y Biosistemas)**
  * `SUB-CHEM-KIN`: ecuaciones de reacción-difusión y potenciales químicos logarítmicos.
  * `SUB-BIO-SENS`: transducción en biosensores y protocolos de falsación (p. ej. test de Fröhlich).
* **`ALGMATH-04` (Algoritmos y Análisis Complejo)**
  * `SUB-ALG-OPT`: optimización híbrida, Diseño de Experimentos (DoE) y regularización logarítmica.
  * `SUB-MATH-ANAL`: análisis en plano complejo, estabilidad espectral y complejidad $O(\cdot)$.
* **`BOT-GITHUB-05` (Higiene de Repositorio)**
  * `SUB-BOT-REPO`: detección de archivos prohibidos, secretos y duplicados por hash SHA-256.
  * `SUB-BOT-DOC`: verificación de sincronía entre `docs/`, `data/parametros_simbolicos.csv` y `src/`.

## 2. Regla de Backend
Mientras `QUANTUM_BACKEND_MODE=simulator`, toda ejecución cuántica opera en simulación clásica/híbrida y cualquier métrica de hardware real permanece marcada como `[NO_CONFIRMADO]`.
