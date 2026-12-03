# Gestión del Proyecto, Product Backlog (PBIs), Wireframes, DoD y Sostenibilidad — EcoClasifica

Documento de evidencia para la **Competencia b (Gestión de Proyectos)** y los requisitos **a**, **c**, **d** y **e** de la Consigna de Medición de Competencias (*Sprint Review — Product Increment*).

---

## 1. Diseño del Proyecto y Estructura del Equipo DEV

| Rol | Integrante | Responsabilidades Principales |
|---|---|---|
| **Ingeniero ML / IA** | Marco Antonio Bonifacio Ruiz | Preparación de datos, *fine-tuning* de `microsoft/resnet-50`, evaluación métrica y checkpoint `models/ecoclasifica-resnet50/`. |
| **Desarrollador Backend & Docker** | Yury Yohan Llanos Luna | API REST con FastAPI, validaciones de seguridad (HTTP 400/413), integración SPA en `/ui`, `Dockerfile`, `docker-compose.yml` y Docker Hub (`yury1289/ecoclasifica:latest`). |
| **Desarrollador Frontend** | Benjamin Salazar Arenas | Interfaz SPA en React 19 + TypeScript + Vite + Tailwind CSS v4 (Glassmorphism, cámara móvil con recorte guiado, `Ctrl + V`, `TypewriterText`) y bundle `frontend/dist/`. |
| **Ingeniero DevOps / CI-CD & QA** | Bryan Alexander Cahuana Mendoza | Pipeline CI/CD en GitHub Actions (`.github/workflows/ci.yml`), TDD (`unittest` + `coverage`), refactorización *Clean Code* y scripts `.bat`. |
| **Desarrollador Fullstack** | Jerson Alejandro Baca Medina | Capa controladora (`src/routes.py`, `src/api.py`), integración de contratos JSON UI-Backend, pruebas ATDD y consolidación documental. |

---

## 2. Planificación de la Gestión por Sprints

El proyecto se ejecutó bajo el marco ágil **Scrum** combinado con **Gitflow** en **4 Sprints** iterativos e incrementales:

| Sprint | Periodo / Hito | Objetivo del Sprint | PBIs Entregados | Estado |
|---|---|---|---|---|
| **Sprint 1** | Semanas 1–5 (Unidad I–II) | Entrenamiento base del modelo ResNet-50, preprocesamiento y postprocesamiento. | `PBI-01` | Completado |
| **Sprint 2** | Semanas 6–10 (Unidad II–III) | Exposición del modelo vía API REST FastAPI, validaciones de seguridad y calidad TDD/CI. | `PBI-02`, `PBI-03`, `PBI-04` | Completado |
| **Sprint 3** | Semanas 11–14 (Unidad III–IV) | Construcción de la interfaz gráfica moderna en React 19, Glassmorphism e integración con la API. | `PBI-05` | Completado |
| **Sprint 4** | Semanas 15–16 (Unidad IV / Sprint Review) | Contenerización Docker + Compose, Docker Hub, cámara móvil guiada, TTA, `lifespan`, ATDD y cierre documental. | `PBI-06`, `PBI-07` | Completado |

### Gestión de Riesgos Aplicada
- **Peso elevado del modelo (`94.3 MB`):** Se excluyó `models/` en `.gitignore` y se distribuyó empaquetado dentro de la imagen oficial `yury1289/ecoclasifica:latest` en Docker Hub.
- **Latencia de arranque en frío:** Se mitigó con precarga `lifespan` en `src/fastapi_app.py`, caché singleton `_MODEL_CACHE` en `src/model.py` y `@lru_cache` en `src/preprocess.py`.
- **Bloqueo de cámara móvil sin HTTPS:** Se documentó el acceso por `localhost` en PC y túnel HTTPS (`cloudflared`) para pruebas desde teléfono móvil.

---

## 3. Product Backlog (PBIs), Historias de Usuario, Ramas Remotas y Wireframes

| ID PBI | Título del PBI | Rama Remota en GitHub | Wireframe Asociado | Estado |
|---|---|---|---|---|
| **PBI-01** | Entrenamiento y pipeline de inferencia ResNet-50 | [`origin/master`](https://github.com/MarcoBonifacio/Proyecto_Entrenamiento_IA/tree/master) | [wf_03_resultados_y_recomendacion.svg](./wireframes/wf_03_resultados_y_recomendacion.svg) | Terminado |
| **PBI-02** | API REST FastAPI y endpoints de clasificación | [`origin/feature/backend-fastapi`](https://github.com/MarcoBonifacio/Proyecto_Entrenamiento_IA/tree/feature/backend-fastapi) | [wf_03_resultados_y_recomendacion.svg](./wireframes/wf_03_resultados_y_recomendacion.svg) | Terminado |
| **PBI-03** | Blindaje de validaciones HTTP 400/413 y *magic bytes* | [`origin/feature/optimizacion-backend`](https://github.com/MarcoBonifacio/Proyecto_Entrenamiento_IA/tree/feature/optimizacion-backend) | [wf_01_carga_e_inicio.svg](./wireframes/wf_01_carga_e_inicio.svg) | Terminado |
| **PBI-04** | Refactorización *Clean Code*, TDD y pipeline CI/CD | [`origin/feature/devops-ci-cd`](https://github.com/MarcoBonifacio/Proyecto_Entrenamiento_IA/tree/feature/devops-ci-cd) | — (Infraestructura QA) | Terminado |
| **PBI-05** | Interfaz web React 19 Glassmorphism y pegado `Ctrl + V` | [`origin/feature/frontend-ui`](https://github.com/MarcoBonifacio/Proyecto_Entrenamiento_IA/tree/feature/frontend-ui) | [wf_01_carga_e_inicio.svg](./wireframes/wf_01_carga_e_inicio.svg) y [wf_03](./wireframes/wf_03_resultados_y_recomendacion.svg) | Terminado |
| **PBI-06** | Contenerización Docker, Compose, `/ui` y Docker Hub | [`origin/feature/semana15-despliegue-docker`](https://github.com/MarcoBonifacio/Proyecto_Entrenamiento_IA/tree/feature/semana15-despliegue-docker) | [wf_01_carga_e_inicio.svg](./wireframes/wf_01_carga_e_inicio.svg) | Terminado |
| **PBI-07** | Cámara móvil guiada, *warm-up* `lifespan` y TTA de 3 vistas | [`origin/feature/camara-movil`](https://github.com/MarcoBonifacio/Proyecto_Entrenamiento_IA/tree/feature/camara-movil) | [wf_02_camara_guiada_y_escaneo.svg](./wireframes/wf_02_camara_guiada_y_escaneo.svg) | Terminado |

---

### Detalle de Historias de Usuario y Criterios de Aceptación (BDD / ATDD)

#### PBI-01 — Entrenamiento e Inferencia del Modelo ResNet-50
- **Historia de Usuario:** *Como ciudadano o estudiante, quiero que el sistema analice la foto de un residuo sólido con un modelo de IA entrenado en 6 clases para conocer automáticamente su categoría de reciclaje.*
- **Rama remota:** `origin/master` (con mejoras posteriores en `main`).
- **Criterios de Aceptación:**
  - `Given` una imagen RGB válida de un residuo sólido, `When` se ejecuta `EcoClasificaModel.predict()`, `Then` retorna la categoría ganadora entre 6 clases (`Cartón`, `Vidrio`, `Metal`, `Papel`, `Plástico`, `Basura general`), su confianza en `[0, 1]` y la distribución ordenada.
- **Pruebas vinculadas:** `tests/test_model.py`, `tests/test_preprocess.py`, `tests/test_postprocess.py`.

#### PBI-02 — API REST FastAPI y Contratos JSON
- **Historia de Usuario:** *Como aplicación frontend o cliente externo, quiero consumir endpoints REST documentados (`/health`, `/classes`, `/classify`, `/predict`, `/classify/base64`) para integrar la clasificación de residuos.*
- **Rama remota:** `origin/feature/backend-fastapi`.
- **Criterios de Aceptación:**
  - `Given` el servicio FastAPI en ejecución, `When` se consulta `GET /health` y `GET /classes`, `Then` responde HTTP 200 con `status: "ok"` y las 6 categorías con su recomendación ecológica.
  - `Given` una imagen válida en `multipart/form-data` o Base64, `When` se envía a `POST /classify` o `POST /classify/base64`, `Then` devuelve HTTP 200 con `categoria`, `confianza`, `emoji`, `recomendacion` y `todas_las_predicciones`.
- **Pruebas vinculadas:** `tests/test_fastapi.py`, `ATDD-01` y `ATDD-02` (`tests/test_atdd_acceptance.py`).

#### PBI-03 — Validaciones de Seguridad y Manejo de Errores
- **Historia de Usuario:** *Como administrador del servicio, quiero que la API rechace archivos vacíos, excesivamente grandes, de tipo incorrecto o falsificados para evitar fallos o vulnerabilidades.*
- **Rama remota:** `origin/feature/optimizacion-backend`.
- **Criterios de Aceptación:**
  - `Given` un archivo vacío (`0 B`), >`10 MB`, extensión `.pdf`, texto renombrado a `.png` o dimensión `<10x10 px`, `When` se envía a `POST /classify`, `Then` el sistema responde HTTP `400` o `413` con un campo `detail` claro sin detener el servidor.
- **Pruebas vinculadas:** `tests/test_fastapi.py` y `ATDD-03` (`tests/test_atdd_acceptance.py`).

#### PBI-04 — Código Limpio, Refactorización TDD y Pipeline CI/CD
- **Historia de Usuario:** *Como equipo de desarrollo, queremos un pipeline automático en GitHub Actions que verifique pruebas unitarias, cobertura mínima y estilo PEP8 en cada cambio para garantizar calidad continua.*
- **Rama remota:** `origin/feature/devops-ci-cd` y `origin/develop`.
- **Criterios de Aceptación:**
  - `Given` un `push` o `pull_request` hacia `main` o `develop`, `When` se ejecuta `.github/workflows/ci.yml`, `Then` corren las suites Python (`unittest`), se verifica cobertura `>=60%`, pasa `flake8 --max-line-length=120` con 0 errores y corren las pruebas del frontend.
- **Pruebas vinculadas:** `tests/test_ecoclasifica.py`, `ATDD-05`, `.coveragerc`.

#### PBI-05 — Interfaz Web SPA en React 19 (Glassmorphism)
- **Historia de Usuario:** *Como usuario final, quiero una interfaz web intuitiva donde pueda subir, arrastrar o pegar (`Ctrl + V`) una imagen y ver el resultado con barras de probabilidad y consejo de reciclaje.*
- **Rama remota:** `origin/feature/frontend-ui`.
- **Criterios de Aceptación:**
  - `Given` la aplicación abierta en el navegador, `When` el usuario carga o pega una imagen válida, `Then` observa el haz de escaneo animado, el progreso porcentual y la tarjeta de resultado con emoji, desglose de 6 clases y recomendación *typewriter*.
- **Pruebas vinculadas:** `TDD-FE-01`, `TDD-FE-02`, `ATDD-FE-01`, `ATDD-FE-02` (`frontend/tests/classification.test.mjs`).

#### PBI-06 — Despliegue Portable con Docker, Compose y Docker Hub
- **Historia de Usuario:** *Como evaluador o integrante del equipo, quiero levantar toda la aplicación (UI + API + modelo entrenado) con un solo comando Docker en el puerto `8000` sin instalar dependencias manuales.*
- **Rama remota:** `origin/feature/semana15-despliegue-docker`.
- **Criterios de Aceptación:**
  - `Given` Docker instalado, `When` se ejecuta `docker compose up -d` o `docker run -d --name ecoclasifica -p 8000:8000 yury1289/ecoclasifica:latest`, `Then` `GET /ui`, `GET /docs` y `GET /health` (`modelo_afinado_disponible: true`) responden HTTP 200.
- **Pruebas vinculadas:** `ATDD-04`, `ATDD-FE-03`, `healthcheck` en `docker-compose.yml`.

#### PBI-07 — Cámara Móvil Guiada, Precarga `lifespan` y TTA de 3 Vistas
- **Historia de Usuario:** *Como usuario con cámara web o celular, quiero capturar directamente el residuo dentro de un marco guía y obtener una predicción más estable sin esperar carga inicial lenta.*
- **Rama remota:** `origin/feature/camara-movil`.
- **Criterios de Aceptación:**
  - `Given` el usuario abre la cámara desde la UI, `When` alterna cámara frontal/trasera y captura la foto, `Then` `App.tsx` recorta el cuadro guía en JPG, lo envía a `/classify`, y `EcoClasificaModel.predict()` promedia 3 vistas TTA tras haber precargado los pesos en `lifespan`.
- **Pruebas vinculadas:** `TestModelTTA` (`tests/test_model.py`), `ATDD-FE-02` (`frontend/tests/classification.test.mjs`).

---

## 4. Definition of Done (DoD) y Verificación

Un ítem del Product Backlog se considera **Terminado (Done)** únicamente cuando cumple los 8 criterios:

1. Código implementado en su rama `feature/*` respetando principios *Clean Code* (sin *magic numbers*, nombres descriptivos, funciones acotadas y manejo explícito de excepciones).
2. Linter sin errores (`flake8 src/ --max-line-length=120` = 0 errores).
3. Pruebas unitarias TDD y pruebas de aceptación ATDD aprobadas al 100% (`unittest` + `node --test`).
4. Cobertura de código verificada sobre el umbral configurado en `.coveragerc` (`>= 60%`).
5. Integración en ramas principales (`main`, `develop`/`dev`, `master`) y sincronización con el repositorio remoto.
6. Build de producción del frontend (`frontend/dist/`) compilado y servido correctamente en `/ui`.
7. Imagen Docker reconstruida, verificada en puerto `8000:8000` y publicada en `yury1289/ecoclasifica:latest`.
8. Documentación técnica, wireframes y evidencias actualizadas en `README.md` y `docs/`.

---

## 5. Criterios de Sostenibilidad del Proyecto

| Dimensión de Sostenibilidad | Cómo lo aborda EcoClasifica |
|---|---|
| **Sostenibilidad Ambiental** | Contribuye directamente al **ODS 12 (Producción y consumo responsables)** y **ODS 11 (Ciudades sostenibles)** reduciendo la contaminación cruzada en puntos limpios y educando al ciudadano con recomendaciones prácticas (lavar, aplastar, retirar cintas y tapas). |
| **Sostenibilidad Técnica y Energética** | Se seleccionó `ResNet-50` ejecutado en **CPU** (evitando consumo eléctrico continuo de GPUs en la nube), con caché en memoria (`_MODEL_CACHE` y `@lru_cache`), precarga `lifespan` e imagen base ligera `python:3.11-slim`. |
| **Sostenibilidad Económica y Social** | Arquitectura 100% basada en herramientas *open-source* sin costos de licencias por predicción ni dependencia de APIs de pago, replicable gratuitamente en municipalidades, colegios y universidades mediante Docker Hub. |
