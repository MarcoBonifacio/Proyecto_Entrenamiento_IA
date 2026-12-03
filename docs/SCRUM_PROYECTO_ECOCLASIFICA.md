# Marco de Trabajo SCRUM del Proyecto EcoClasifica

Documento oficial de gestión ágil del proyecto integrador **EcoClasifica** (*Construcción de Software — Universidad Continental*). Describe roles, visión del producto, planificación de 4 Sprints, estimación en Story Points, ceremonias, métricas tipo Burndown, gestión de impedimentos y matriz completa de trazabilidad.

---

## 1. Visión del Producto y Equipo Scrum (Equipo DEV)

- **Visión del Producto:** *Para ciudadanos, estudiantes, municipios y puntos limpios que necesitan separar correctamente residuos sólidos en origen y evitar la contaminación cruzada, EcoClasifica es un sistema inteligente web con visión computacional (ResNet-50), API REST FastAPI e interfaz React 19 empaquetado en Docker que identifica 6 categorías de residuos y entrega recomendaciones inmediatas de reciclaje.*
- **Duración total del proyecto:** 6 semanas de ejecución continua (`23 de octubre de 2026` al `03 de diciembre de 2026`), organizada en **4 Sprints** alineados a las 4 unidades de la asignatura.

### Roles Scrum del Equipo DEV

| Rol Scrum | Integrante | Responsabilidades en el Marco Ágil |
|---|---|---|
| **Product Owner (PO)** | **Marco Antonio Bonifacio Ruiz** | Define la visión del sistema, prioriza los ítems del Product Backlog (`PBI-01` a `PBI-07`), valida criterios de aceptación de las 6 clases y lidera la experimentación del modelo `microsoft/resnet-50`. |
| **Scrum Master (SM)** | **Bryan Alexander Cahuana Mendoza** | Facilita las ceremonias Scrum, remueve impedimentos técnicos (CI/CD, cobertura TDD, linter `flake8`, scripts locales), custodia la *Definition of Done* y el flujo Gitflow. |
| **Developer (Backend & Docker)** | **Yury Yohan Llanos Luna** | Diseña y construye la API REST en FastAPI, blindaje de seguridad en 6 capas, integración de `/ui`, `Dockerfile`, `docker-compose.yml` y publicación de la imagen en Docker Hub (`yury1289/ecoclasifica:latest`). |
| **Developer (Frontend UI/UX)** | **Benjamin Salazar Arenas** | Diseña e implementa la SPA en React 19 + TypeScript + Tailwind CSS v4 (Glassmorphism, cámara móvil guiada, `Ctrl + V`, efecto *typewriter*) y compila el bundle de producción en `frontend/dist/`. |
| **Developer (Fullstack & QA)** | **Jerson Alejandro Baca Medina** | Integra el controlador (`src/routes.py`, `src/api.py`), coordina los contratos JSON entre React y FastAPI, ejecuta pruebas ATDD y consolida la documentación de competencias. |

---

## 2. Roadmap, Velocidad y Planificación de los 4 Sprints

Se utilizó la **escala de Fibonacci** (`1, 2, 3, 5, 8, 13`) para estimar el esfuerzo en **Story Points (SP)**. La capacidad total ejecutada fue de **68 Story Points** distribuidos en 4 Sprints:

| Sprint | Fechas (Reales del Repo) | Sprint Goal (Objetivo del Sprint) | PBIs Comprometidos | Story Points (SP) | Estado |
|---|---|---|---|---:|---|
| **Sprint 1** | 23 oct – 04 nov | Construir la base del proyecto, pipeline de entrenamiento ResNet-50, preprocesamiento y postprocesamiento. | `PBI-01` | **13 SP** | Completado |
| **Sprint 2** | 05 nov – 10 nov | Exponer el modelo vía API REST FastAPI con validaciones estrictas, aplicar *Clean Code*, TDD >= 60% y CI/CD en GitHub Actions. | `PBI-02`, `PBI-03`, `PBI-04` | **18 SP** | Completado |
| **Sprint 3** | 11 nov – 25 nov | Implementar la SPA moderna en React 19 (Glassmorphism, `Ctrl + V`, cámara) e integrarla con FastAPI y el modelo afinado en Drive. | `PBI-05` | **16 SP** | Completado |
| **Sprint 4** | 26 nov – 03 dic | Contenerizar todo en Docker + Compose + Docker Hub (`yury1289/ecoclasifica:latest`), añadir cámara móvil guiada + TTA + `lifespan`, pruebas ATDD/Frontend y cerrar documentación de competencias. | `PBI-06`, `PBI-07` | **21 SP** | Completado |
| **TOTAL** | **6 semanas** | **Producto Incremental Funcional, Portable y Verificado** | **7 PBIs** | **68 SP** | **100% Done** |

### Seguimiento Tipo Burndown (SP Planificados vs. Completados)

| Hito / Cierre | SP Restantes Planificados | SP Restantes Reales | Observación |
|---|---:|---:|---|
| Inicio Proyecto (23 oct) | 68 | 68 | Definición de `plan-ecoclasifica.txt` y estructura base. |
| Fin Sprint 1 (04 nov) | 55 | 55 | `PBI-01` completado (`master` + pipeline ML/Gradio inicial). |
| Fin Sprint 2 (10 nov) | 37 | 37 | `PBI-02`, `PBI-03` y `PBI-04` completados (FastAPI, 100% cobertura TDD en core, CI/CD, modelo TrashNet 5 épocas en Drive). |
| Fin Sprint 3 (25 nov) | 21 | 21 | `PBI-05` completado (React 19 + Tailwind v4 + PR #3 y PR #4). |
| Fin Sprint 4 (03 dic) | 0 | 0 | `PBI-06` y `PBI-07` completados (Docker CPU optimizado, Compose, Docker Hub, cámara móvil + TTA, ATDD, SCRUM y guías CLI). |

---

## 3. Desglose de Sprint Backlogs (Tareas por PBI)

### Sprint 1 — Fundamentos e Inteligencia Artificial (`PBI-01` · 13 SP)
- **T1.1 (3 SP):** Preparación del dataset y evaluación inicial (`TrashBusters` vs `TrashNet` 2,527 imágenes) — `preparar_datos.py`.
- **T1.2 (5 SP):** Implementación de `training/train.py`, `training/evaluate.py` y `training/config.json` para *fine-tuning* de `microsoft/resnet-50`.
- **T1.3 (3 SP):** Módulo `src/preprocess.py` (RGB, normalización 224×224) y `src/model.py` (`EcoClasificaModel`).
- **T1.4 (2 SP):** Módulo `src/postprocess.py` (barras de probabilidad y recomendaciones ecológicas para 6 categorías).

### Sprint 2 — API REST, Seguridad, Clean Code y CI/CD (`PBI-02`, `PBI-03`, `PBI-04` · 18 SP)
- **T2.1 (5 SP — `PBI-02`):** Creación de `src/fastapi_app.py`, `src/routes.py` y `src/api.py` con `/health`, `/classes`, `/classify`, `/predict` y `/classify/base64`.
- **T2.2 (5 SP — `PBI-03`):** Validaciones de seguridad (tamaño `<=10 MB` HTTP `413`, lista blanca MIME/extensión, *magic bytes* con Pillow `verify()`, resolución `10×10` a `8192×8192`).
- **T2.3 (5 SP — `PBI-04`):** Eliminación de *magic numbers* (`UPPER_CASE` en `src/ecoclasifica.py`), pruebas TDD (`tests/test_*.py`) y `.coveragerc`.
- **T2.4 (3 SP — `PBI-04`):** Workflow `.github/workflows/ci.yml` en Ubuntu con matriz Python `3.10`/`3.11` + `flake8` + scripts `.bat`.

### Sprint 3 — Interfaz Web Moderna React 19 y Vinculación de Modelo (`PBI-05` · 16 SP)
- **T3.1 (3 SP):** Inicialización de `frontend/` con Vite 8, React 19, TypeScript 6, Tailwind CSS v4 y TanStack Query.
- **T3.2 (5 SP):** Diseño *Glassmorphism* en `App.tsx`, carga por botón, *Drag & Drop*, pegado con `Ctrl + V` y haz óptico animado.
- **T3.3 (5 SP):** `ResultCard.tsx`, `TypewriterText.tsx` y normalizador `classifyApi.ts` con desglose de 6 clases.
- **T3.4 (3 SP):** Generación del checkpoint en Google Drive (`ecoclasifica-resnet50`), prueba de inferencia local y script `iniciar.bat`.

### Sprint 4 — Docker, Cámara Móvil + TTA, ATDD y Documentación Integral (`PBI-06`, `PBI-07` · 21 SP)
- **T4.1 (5 SP — `PBI-06`):** `Dockerfile`, `docker-compose.yml` (puerto `8000:8000`, `healthcheck`), `.dockerignore`, `requirements-docker.txt` (PyTorch CPU-only ligero) y montaje de `frontend/dist` en `GET /ui`.
- **T4.2 (3 SP — `PBI-06`):** Publicación y verificación de portabilidad en Docker Hub (`yury1289/ecoclasifica:latest`) + Guía Docker 100% por CLI.
- **T4.3 (5 SP — `PBI-07`):** Cámara móvil en vivo (`getUserMedia`, `SwitchCamera`, marco guía), sondeo `/health`, precarga `lifespan` en `fastapi_app.py` y **TTA de 3 vistas** en `src/model.py`.
- **T4.4 (5 SP — `PBI-07`):** Integración completa de `label_mapping.json` y `training_args.bin` desde Google Drive, corrección de `ResultCard.tsx`, pruebas ATDD (`tests/test_atdd_acceptance.py`), tests TTA (`TestModelTTA`) y tests Frontend (`frontend/tests/classification.test.mjs`).
- **T4.5 (3 SP):** Documentación SCRUM, wireframes SVG, experimentación, comparativas, matriz de observaciones del docente y decks HTML actualizados en `docs/`.

---

## 4. Registro de Ceremonias Scrum

### 4.1. Sprint Planning (Resumen por Sprint)
- **Sprint 1 Planning:** El PO definió el alcance mínimo viable: clasificar residuos en 6 clases sobre `ResNet-50`. El equipo acordó la arquitectura modular `src/preprocess.py` → `src/model.py` → `src/postprocess.py`.
- **Sprint 2 Planning:** Priorizado el paso a API REST profesional en FastAPI con validaciones anti-*spoofing* y automatización de calidad en GitHub Actions.
- **Sprint 3 Planning:** Se decidió reemplazar Gradio por una SPA React 19 para cumplir criterios exigentes de UX/UI y usabilidad.
- **Sprint 4 Planning:** Foco en portabilidad absoluta vía Docker CLI/Compose sin depender de entorno local, estabilización de cámara móvil (TTA) y cierre formal de evidencias de competencias.

### 4.2. Daily Scrums e Impedimentos Resueltos

| Fecha | Impedimento Detectado en Daily | Responsable de Desbloqueo | Solución Aplicada |
|---|---|---|---|
| **05 nov** | El linter `flake8` y el análisis del docente reportaron *magic numbers* y constantes huérfanas. | Bryan Cahuana & Yury Llanos | Refactorización *Extract Constant* (`UPPER_CASE`) y pruebas TDD unitarias verificando tipos y valores. |
| **10 nov** | El checkpoint entrenado (`model.safetensors`, 94.3 MB) superaba el tamaño recomendado para Git. | Marco Bonifacio & Benjamin Salazar | Se subió la carpeta oficial a Google Drive (`1v9zZShmKc6Dfl13cTGgOZC4fCWb2Fxu7`) y se excluyó `models/` en `.gitignore`. |
| **26 nov** | El frontend compilado (`frontend/dist`) debía funcionar sin servidor Vite ni conflictos de CORS en producción. | Yury Llanos & Jerson Baca | FastAPI sirve `frontend/dist` en `/ui` con `baseURL: ''` en Axios; además `models/` se empaqueta dentro de `yury1289/ecoclasifica:latest`. |
| **27 nov** | Al capturar desde cámara de celular, los reflejos del plástico/vidrio provocaban variabilidad y el arranque en frío demoraba. | Benjamin Salazar | Se añadió `lifespan` (precarga + *warm-up*), marco guía de recorte y **TTA de 3 vistas** en `src/model.py`. |
| **03 dic** | `pip install -r requirements.txt` en Docker descargaba ~2.5 GB de librerías NVIDIA CUDA innecesarias para CPU y `label_mapping.json` en local estaba incompleto frente al de Drive. | Yury Llanos & Marco Bonifacio | Se integraron todos los archivos exactos del Drive en `models/ecoclasifica-resnet50/`, se creó `requirements-docker.txt` (CPU-only) y se añadió `HEALTHCHECK` nativo al `Dockerfile`. |

### 4.3. Sprint Reviews y Retrospectivas (Resumen Consolidado)

- **Sprint Review (Demos incrementales):**
  - *Review S1–S2:* Demostración de inferencia CLI/Gradio, endpoints Swagger `/docs`, validaciones HTTP 400/413 y cobertura >= 60% en GitHub Actions.
  - *Review S3:* Demostración de la interfaz React 19 *Glassmorphism*, pegado con `Ctrl + V` y barras de las 6 clases.
  - *Review S4 (Final):* Demostración en vivo 100% por **comandos Docker CLI / Compose** en el puerto `8000:8000`, cámara móvil en vivo en `/ui`, Swagger en `/docs`, `healthcheck` en `/health` y trazabilidad completa de competencias.
- **Sprint Retrospective (Acciones de Mejora — Start / Stop / Continue):**
  - **Keep / Continue:** Mantener ramas `feature/*` por PBI con Pull Requests revisados, ejecución automática de `flake8` + `unittest` + `node --test` y caché en memoria del modelo.
  - **Stop:** Dejar de incluir librerías GPU/CUDA y paquetes de desarrollo (`gradio`, `dask`, `polars`) dentro del `Dockerfile` de producción; evitar constantes sin uso al pie de archivos.
  - **Start:** Incorporar pruebas de aceptación ATDD (`Given/When/Then`) ligadas a cada PBI, unificar la documentación en `docs/` y practicar la operación de Docker exclusivamente desde terminal.

---

## 5. Definition of Ready (DoR) y Definition of Done (DoD)

- **Definition of Ready (DoR):** Un PBI está listo para entrar a un Sprint si tiene Historia de Usuario clara (`Como/Quiero/Para`), criterios de aceptación verificables (`Given/When/Then`), wireframe o contrato de interfaz definido, estimación en Story Points y rama destino asignada.
- **Definition of Done (DoD):** Un PBI se da por terminado únicamente si cumple: (1) código limpio en su rama `feature/*`, (2) `flake8` con 0 errores, (3) pruebas TDD y ATDD aprobadas, (4) cobertura >= 60%, (5) build de frontend actualizado si aplica, (6) fusionado a ramas principales (`main`, `develop`/`dev`, `master`), (7) ejecutable en contenedor Docker (`:8000`), y (8) documentado en `docs/` y `README.md`.

---

## 6. Matriz Resumen del Product Backlog

| PBI | Rama Remota | Sprint | SP | Responsable | Pruebas Asociadas | Wireframe / Evidencia |
|---|---|---|---:|---|---|---|
| `PBI-01` | `origin/master` | S1 | 13 | Marco Bonifacio | `test_model.py`, `test_preprocess.py`, `test_postprocess.py` | `EXPERIMENTACION_Y_METRICAS_IA.md` |
| `PBI-02` | `origin/feature/backend-fastapi` | S2 | 5 | Yury Llanos / Jerson Baca | `test_fastapi.py`, `test_api.py`, `ATDD-01`, `ATDD-02` | `wf_03_resultados_y_recomendacion.svg` |
| `PBI-03` | `origin/feature/optimizacion-backend` | S2 | 5 | Yury Llanos | `test_fastapi.py`, `ATDD-03` | `wf_01_carga_e_inicio.svg` |
| `PBI-04` | `origin/feature/devops-ci-cd` / `develop` | S2 | 8 | Bryan Cahuana / Jerson Baca | `test_ecoclasifica.py`, `ATDD-05`, `.github/workflows/ci.yml` | `.coveragerc` + `ci.yml` |
| `PBI-05` | `origin/feature/frontend-ui` | S3 | 16 | Benjamin Salazar | `TDD-FE-01`, `TDD-FE-02`, `ATDD-FE-01` | `wf_01` y `wf_03` |
| `PBI-06` | `origin/feature/semana15-despliegue-docker` | S4 | 8 | Yury Llanos | `ATDD-04`, `ATDD-FE-03`, `Dockerfile HEALTHCHECK` | `Guia_Docker_CLI_Exposicion.html` |
| `PBI-07` | `origin/feature/camara-movil` | S4 | 13 | Benjamin Salazar / Yury Llanos | `TestModelTTA`, `ATDD-FE-02` | `wf_02_camara_guiada_y_escaneo.svg` |
