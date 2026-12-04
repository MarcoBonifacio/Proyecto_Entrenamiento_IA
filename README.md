# EcoClasifica — Clasificación Inteligente de Residuos

Proyecto Final — Construcción de Software — **Universidad Continental** (Proyecto final, Semana 16).

**Equipo DEV**

- **Bryan Alexander Cahuana Mendoza** — DevOps / CI-CD
- **Marco Antonio Bonifacio Ruiz** — Ingeniero ML / IA
- **Jerson Alejandro Baca Medina** — Desarrollador Fullstack
- **Yury Yohan Llanos Luna** — Desarrollador Backend
- **Benjamin Salazar Arenas** — Desarrollador Frontend

---

## 1. Presentación general

| Elemento | Descripción |
|---|---|
| **Nombre** | EcoClasifica (Hecho con la ayuda de la Inteligencia Artificial IA)|
| **Problemática** | Reconocer el material de un residuo para separarlo correctamente es difícil para la ciudadanía. La separación errónea genera contaminación cruzada en puntos limpios y reduce el aprovechamiento de materiales reciclables. |
| **Objetivo** | Clasificar automáticamente un residuo sólido a partir de una fotografía en 6 categorías y entregar una recomendación de disposición, mediante un modelo ResNet-50 servido por una API REST y una interfaz web. |
| **Público objetivo** | Ciudadanos y estudiantes que desean reciclar correctamente, puntos limpios, instituciones educativas y proyectos de educación ambiental. |

### Stack tecnológico

- **IA / ML:** PyTorch, Torchvision, Hugging Face Transformers (`microsoft/resnet-50`), Pillow, scikit-learn.
- **Backend:** Python 3.11, FastAPI, Uvicorn, python-multipart, Pydantic.
- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS v4, TanStack Query, Axios.
- **DevOps:** Docker, Docker Compose, GitHub Actions (tests, cobertura y lint).

---

## 2. Funcionamiento y arquitectura

```mermaid
flowchart LR
    U[Usuario / Navegador] -->|imagen| UI[Interfaz React<br/>/ui]
    UI -->|POST /classify| API[FastAPI + Uvicorn :8000]
    API --> V[Validaciones]
    V --> P[Preprocesamiento<br/>RGB, 224x224, normalización]
    P --> M[ResNet-50 fine-tuned<br/>models/ecoclasifica-resnet50]
    M --> R[Post-proceso:<br/>categoría, confianza, recomendación]
    R --> API
```

### Endpoints de FastAPI

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/` | Información general de la API y enlaces útiles |
| GET | `/health` | Estado del servicio, versión, disponibilidad del modelo afinado y *uptime* |
| GET | `/classes` | Las 6 categorías con emoji y consejo de reciclaje |
| POST | `/classify` | Clasifica una imagen enviada como `multipart/form-data` (campo `file`) |
| POST | `/predict` | Alias de `/classify` |
| POST | `/classify/base64` | Clasifica una imagen en base64 (`{"image_base64": "..."}`) |
| GET | `/ui` | Interfaz web (si existe `frontend/dist`) |
| GET | `/docs`, `/redoc` | Documentación OpenAPI (Swagger / ReDoc) |

### Validaciones

1. Archivo no vacío y tamaño máximo de **10 MB** (HTTP 413 si se excede; 15 MB de cadena para base64).
2. Tipo MIME permitido: `image/jpeg`, `image/png`, `image/webp`, `image/bmp`.
3. Extensión permitida: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`.
4. Inspección de *magic bytes* e integridad con Pillow (evita archivos suplantados).
5. Dimensiones entre **10×10** y **8192×8192** píxeles (protección contra bombas de descompresión).
6. Base64 estricto (`validate=True`). Los errores de validación devuelven HTTP 400/413 con un `detail` descriptivo.

### Interfaz

SPA en React 19 + TypeScript + Tailwind CSS v4 con diseño *Glassmorphism*: subir archivo, arrastrar y soltar, **cámara móvil en vivo con cambio frontal/trasera y marco de recorte guiado**, pegado rápido con `Ctrl + V`, sondeo de disponibilidad en `/health`, escáner animado, barra de inferencia y recomendación con efecto *typewriter*. En Docker y en producción, la API sirve el build de `frontend/dist` y la interfaz queda en `http://localhost:8000/ui`.

### Flujo de inferencia

1. Al arrancar el servidor (`lifespan` en `src/fastapi_app.py`), se precargan los pesos de ResNet-50 en memoria con un *warm-up* para evitar latencia en la primera petición.
2. El cliente envía la imagen a `POST /classify`.
3. La API valida el archivo (tamaño, MIME, extensión, *magic bytes* y resolución) y lo convierte a RGB.
4. Para entradas `PIL.Image` en producción, `EcoClasificaModel` aplica **Test-Time Augmentation (TTA)** generando 3 vistas complementarias (original RGB, espejo horizontal y realce suave de nitidez/contraste) y promedia las probabilidades *softmax*; para rutas/arreglos usa `load_and_preprocess_image()` con el `AutoImageProcessor` cacheado (`224×224`, normalización ImageNet).
5. El post-proceso (`normalize_category`) normaliza inglés/español y devuelve categoría, confianza, emoji, recomendación y las probabilidades ordenadas de las 6 clases.

Ejemplo de respuesta:

```json
{
  "error": false,
  "categoria": "Metal",
  "confianza": 0.92,
  "emoji": "🥫",
  "recomendacion": "RECICLABLE - Enjuaga latas y enlatados antes de reciclar...",
  "todas_las_predicciones": {"Metal": 0.92, "Plástico": 0.03},
  "modelo_afinado": true
}
```

### Configuración por variables de entorno (sin rutas absolutas)

| Variable | Valor por defecto | Uso |
|---|---|---|
| `ECOCLASIFICA_MODEL_PATH` | `<raíz del proyecto>/models/ecoclasifica-resnet50` | Carpeta con los archivos del modelo |
| `ECOCLASIFICA_FRONTEND_DIST` | `<raíz del proyecto>/frontend/dist` | Build de la interfaz web |

En el contenedor se fijan a `/app/models/ecoclasifica-resnet50` y `/app/frontend/dist`.

---

## 3. Componente de IA

- **Modelo:** ResNet-50 (`microsoft/resnet-50`, preentrenado en ImageNet-1k) **fine-tuned** en CPU sobre **TrashNet** (2 527 imágenes, partición 80/20, tras evaluar inicialmente `TrashBusters/combinedd`) durante 5 épocas, complementado con **TTA de 3 vistas** en inferencia.
- **Justificación técnica:** ResNet-50 ofrece un buen equilibrio entre precisión y costo de inferencia en CPU; sus conexiones residuales permiten entrenar redes profundas de forma estable, y el *transfer learning* aprovecha características visuales ya aprendidas, lo que es clave con un dataset pequeño.
- **Entrada:** imagen RGB redimensionada a **224×224** y normalizada (media `[0.485, 0.456, 0.406]`, desviación `[0.229, 0.224, 0.225]`).
- **Salida:** probabilidades para **6 clases**:

| ID | Etiqueta del modelo | Categoría |
|---|---|---|
| 0 | `cardboard` | Cartón |
| 1 | `glass` | Vidrio |
| 2 | `metal` | Metal |
| 3 | `paper` | Papel |
| 4 | `plastic` | Plástico |
| 5 | `trash` | Basura general |

- **Archivos del modelo** (`models/ecoclasifica-resnet50/`): `model.safetensors` (~94.3 MB), `config.json`, `label_mapping.json`, `preprocessor_config.json` y `training_metrics.json`, sincronizados inicialmente desde el entrenamiento del equipo en Google Drive (<https://drive.google.com/drive/folders/1v9zZShmKc6Dfl13cTGgOZC4fCWb2Fxu7>) y reentrenados en 2 etapas (**EXP-07**) sobre 3,720 imágenes reales multi-fondo balanceadas de `TrashBusters/combined` (620 por clase).
- **Gestión de los pesos del modelo (Git vs. Drive vs. Docker Hub):** Para mantener el repositorio Git ligero y evitar superar el límite de archivos pesados de GitHub, las carpetas `models/` y `data/` están excluidas en `.gitignore`. Sin embargo, **los archivos completos del modelo reentrenado ya vienen empaquetados dentro de la imagen oficial publicada en Docker Hub (`yury1289/ecoclasifica:latest`)**, por lo que cualquier integrante del equipo o evaluador puede ejecutar el sistema completo sin descargar pesos aparte.
- **Métricas actuales (EXP-07, split `test` real = 372 imágenes multi-fondo):** Accuracy = **85.22 %**, F1 macro = **0.8522**, Confianza media Top-1 = **82.69 %** (frente al baseline de 50.27 % en escenas reales y 58.42 % / 62.06 % iniciales en TrashNet).

### Limitaciones actuales

- Clasifica por tipo de material visual, no por estado de suciedad orgánica ni por reglas locales específicas de cada municipio.
- No hay umbral de rechazo *Out-of-Distribution*: siempre devuelve una de las 6 clases aunque el objeto fotografiado no sea un residuo ni pertenezca al dominio reciclable.
- Si falta el modelo afinado en una ejecución local fuera de Docker, el backend recurre automáticamente a ResNet-50 base con cabeza sin entrenar y descarga pesos de Hugging Face (requiere internet); el campo `modelo_afinado_disponible` de `/health` lo indica.

---

## 4. Implementación de Docker

Esta sección cubre los 5 puntos requeridos en el apartado **4. Implementación de Docker** de la consigna de la Semana 15:

### 4.1. Presentación y explicación del `Dockerfile`

El archivo `Dockerfile` empaqueta en una sola unidad portable el backend FastAPI, la interfaz web React compilada y el modelo ResNet-50 afinado:

1. **Imagen base (`FROM python:3.11-slim`):** Utiliza una distribución ligera de Debian con Python 3.11 para minimizar el tamaño y la superficie de ataque del contenedor.
2. **Variables de entorno (`ENV`):**
   - `PYTHONDONTWRITEBYTECODE=1` y `PYTHONUNBUFFERED=1`: evitan archivos `.pyc` y habilitan logs en tiempo real.
   - `ECOCLASIFICA_MODEL_PATH=/app/models/ecoclasifica-resnet50`: ruta interna del checkpoint afinado.
   - `ECOCLASIFICA_FRONTEND_DIST=/app/frontend/dist`: ruta interna del build de producción de React servido en `/ui`.
3. **Dependencias del sistema (`RUN apt-get ...`):** Instala `libgl1` y `libglib2.0-0` (necesarias para Pillow/Torchvision) y limpia la caché de `apt`.
4. **Dependencias de Python CPU-only (`COPY requirements-docker.txt .` + `RUN pip install ...`):** Usa un manifiesto ligero exclusivo de producción con PyTorch CPU (`download.pytorch.org/whl/cpu`) evitando ~2.5 GB de paquetes NVIDIA CUDA innecesarios, y se instala antes del código para aprovechar la caché de capas de Docker.
5. **Integración de componentes (`COPY`):**
   - `COPY src/ ./src/`: lógica de negocio y API REST FastAPI.
   - `COPY frontend/dist/ ./frontend/dist/`: interfaz gráfica compilada (SPA React + Vite).
   - `COPY models/ecoclasifica-resnet50/ ./models/ecoclasifica-resnet50/`: los 5 archivos del modelo entrenado desde Google Drive.
6. **Puerto, Healthcheck nativo y comando de arranque (`EXPOSE 8000` + `HEALTHCHECK` + `CMD`):** Expone el puerto `8000`, incluye `HEALTHCHECK` nativo (`start-period=40s`) para `docker ps` y ejecuta `uvicorn src.fastapi_app:app --host 0.0.0.0 --port 8000`.

### 4.2. Construcción de la imagen Docker

Desde la raíz del proyecto (`Proyecto_Entrenamiento_IA`), la imagen se construye directamente con el nombre oficial del repositorio en Docker Hub (`yury1289/ecoclasifica:latest`):

```powershell
docker build -t yury1289/ecoclasifica:latest .
```

Para publicar la imagen en Docker Hub:

```powershell
docker login -u yury1289
docker push yury1289/ecoclasifica:latest
```

### 4.3. Ejecución y ciclo de vida del contenedor (100 % CLI + Túnel HTTPS integrado)

Cualquier integrante del equipo o el docente puede descargar y ejecutar el contenedor directamente desde Docker Hub en Windows (`PowerShell` o `cmd.exe`), sin instalar Python, Node ni `cloudflared.exe` en su PC (también puede simplemente abrir [iniciar_docker.bat](iniciar_docker.bat)):

```powershell
docker pull yury1289/ecoclasifica:latest
docker run -d --name ecoclasifica -p 8000:8000 --restart unless-stopped yury1289/ecoclasifica:latest
docker logs -f ecoclasifica
```

- La imagen ya incluye el binario `cloudflared` y abre automáticamente un **túnel HTTPS público (`https://*.trycloudflare.com/ui`)** visible en los logs (`docker logs -f ecoclasifica`), ideal para probar la cámara desde celular sin instalar nada adicional.
- Si deseas ejecutarlo **solo en local / sin túnel** (por ejemplo sin conexión a internet), desactívalo con `-e ENABLE_TUNNEL=false`:
  ```powershell
  docker run -d --name ecoclasifica -p 8000:8000 -e ENABLE_TUNNEL=false yury1289/ecoclasifica:latest
  ```
- *(Si el puerto `8000` ya está ocupado en tu PC, usa un puerto alterno como `-p 8080:8000` y abre `http://localhost:8080/ui`.)*

Comandos completos de monitoreo y ciclo de vida del contenedor (consulta también la guía detallada en [docs/GUIA_USO_DOCKER_CLI_PASO_A_PASO.md](docs/GUIA_USO_DOCKER_CLI_PASO_A_PASO.md)):

```powershell
docker ps --filter "name=ecoclasifica"
docker logs -f ecoclasifica
docker inspect --format "{{.State.Health.Status}}" ecoclasifica
docker stats --no-stream ecoclasifica
docker pause ecoclasifica
docker unpause ecoclasifica
docker stop ecoclasifica
docker start ecoclasifica
docker restart ecoclasifica
docker rm -f ecoclasifica
docker rmi yury1289/ecoclasifica:latest
```

### 4.4. Demostración del funcionamiento del sistema desde el contenedor

Con el contenedor activo en el puerto `8000`, el sistema completo se demuestra en tiempo real desde:

- **Interfaz gráfica web (React SPA):** <http://localhost:8000/ui> (soporta subida o arrastre de **imágenes y videos grabados `MP4`/`WEBM`/`MOV`**, pegado `Ctrl + V` y **cámara en vivo con modo automático comercial configurable `1–120 s`**, mostrando categoría, porcentaje de confianza, desglose de las 6 clases y recomendación ecológica).
- **Documentación interactiva Swagger (OpenAPI):** <http://localhost:8000/docs> (permite probar en vivo `GET /health`, `GET /classes`, `POST /classify` y `POST /classify/base64`).
- **Verificación de estado (Health Check):** <http://localhost:8000/health> → devuelve `{"status": "ok", "servicio": "EcoClasifica API", "modelo_afinado_disponible": true, ...}`.

También se puede verificar desde PowerShell:

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/classes
curl.exe -X POST -F "file=@C:\ruta\a\residuo.jpg" http://localhost:8000/classify
```

### 4.5. Uso de Docker Compose

El proyecto incluye el archivo `docker-compose.yml` para automatizar y estandarizar el despliegue declarativo del servicio `ecoclasifica` sin tener que recordar parámetros manuales de `docker run`:

- **¿Por qué corresponde usar Docker Compose en EcoClasifica?**
  1. **Configuración declarativa en un solo archivo:** Define el nombre del contenedor (`ecoclasifica`), el mapeo de puertos (`"8000:8000"`), las variables de entorno (`ECOCLASIFICA_MODEL_PATH` y `ECOCLASIFICA_FRONTEND_DIST`) y la política de reinicio automático (`restart: unless-stopped`).
  2. **Monitoreo de salud integrado (`healthcheck`):** Verifica periódicamente desde dentro del contenedor que `http://localhost:8000/health` responda HTTP 200, reportando el estado `(healthy)` en `docker compose ps`.
  3. **Portabilidad con Docker Hub (`yury1289/ecoclasifica:latest`):** Usa `image: ${DOCKER_IMAGE:-yury1289/ecoclasifica:latest}`, lo que permite tanto descargar la imagen lista desde Docker Hub como reconstruirla localmente con `--build`.

#### Comandos con Docker Compose (`cmd.exe` o PowerShell, desde la carpeta del proyecto)

```bat
REM 1. Descargar la imagen publicada en Docker Hub y levantar el servicio en segundo plano
docker compose pull
docker compose up -d

REM 2. Verificar estado del servicio y healthcheck (Up / healthy)
docker compose ps

REM 3. Ver logs en tiempo real
docker compose logs -f

REM 4. Detener y eliminar el contenedor y la red creada por Compose
docker compose down
```

*(Si se realizaron cambios locales en el código o modelo y se desea reconstruir la imagen con Compose: `docker compose up -d --build`).*

---

## 5. Instalación y desarrollo local sin Docker

Si algún integrante desea ejecutar el proyecto directamente con Python en su máquina y obtener los pesos afinados sin reentrenar desde cero, puede extraer la carpeta `models/ecoclasifica-resnet50` desde la imagen de Docker Hub:

```bat
docker pull yury1289/ecoclasifica:latest
docker create --name temp_eco yury1289/ecoclasifica:latest
docker cp temp_eco:/app/models/ecoclasifica-resnet50 ./models/ecoclasifica-resnet50
docker rm temp_eco
```

Luego, crear el entorno virtual y levantar el servidor FastAPI (que también servirá `/ui` gracias a `frontend/dist`):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn src.fastapi_app:app --host 0.0.0.0 --port 8000 --reload
```

- **Frontend en desarrollo (Vite):** `cd frontend; npm install; npm run dev` (<http://localhost:5173>).
- **Pruebas TDD, ATDD (Backend), Frontend y Linter:**
  ```powershell
  python -m unittest discover -s tests -p "test_*.py" -v
  python -m flake8 src/ --max-line-length=120
  cd frontend; npm.cmd test
  ```
- **Entrenamiento desde cero en 2 etapas (opcional):**
  ```powershell
  python training/train.py --init_from microsoft/resnet-50 --dataset_dir ./data/combined_real --finetune_epochs 3
  ```

## 6. Estructura del repositorio

```text
Proyecto_Entrenamiento_IA/
├── Dockerfile                      # Imagen de producción (FastAPI + React build + ResNet-50)
├── docker-compose.yml              # Orquestación del contenedor en el puerto 8000:8000
├── .dockerignore                   # Exclusión de archivos temporales y pesados en el contexto de build
├── requirements-docker.txt         # Dependencias estrictas CPU-only para imagen Docker ligera
├── requirements.txt                # Dependencias de Python (FastAPI, Uvicorn, PyTorch, Transformers, Pillow)
├── src/                            # Backend y lógica de negocio (fastapi_app.py, routes.py, model.py, preprocess.py, postprocess.py, ecoclasifica.py)
├── frontend/                       # SPA en React 19 + TypeScript + Vite (dist/ en /ui + tests/classification.test.mjs)
├── models/ecoclasifica-resnet50/   # Pesos afinados (incluidos en yury1289/ecoclasifica:latest)
├── training/                       # Scripts de entrenamiento y evaluación (train.py, evaluate.py, config.json)
├── tests/                          # Suites TDD y ATDD (test_ecoclasifica.py, test_fastapi.py, test_atdd_acceptance.py, etc.)
├── docs/                           # Documentación de gestión, wireframes SVG, experimentación, comparativas y mejoras
└── .github/workflows/ci.yml        # Pipeline CI/CD en GitHub Actions (Python 3.10/3.11 + Node 22 + flake8)
```

## 7. Documentación de Sprint Review y Medición de Competencias (`docs/`)

| Documento | Contenido y Competencia / Requisito Cubierto |
|---|---|
| [Índice Maestro de Documentación (`docs/README.md`)](docs/README.md) | Guía central de lectura y exposición con todos los documentos, diagramas, wireframes, PDF y presentaciones HTML. |
| [Marco de Trabajo SCRUM](docs/SCRUM_PROYECTO_ECOCLASIFICA.md) | Roles Scrum, 4 Sprints, estimación Fibonacci (68 SP), Burndown, ceremonias (*Planning, Daily, Review, Retrospective*), DoR y DoD (**Competencia b**). |
| [Presentación Interactiva Actualizada (HTML)](docs/EcoClasifica_Presentacion_Actualizada.html) | Deck completo de 22 diapositivas actualizado con SCRUM, modelo Drive, TTA, cámara móvil, Docker CPU y pruebas ATDD. |
| [Guía Práctica Docker por Comandos CLI (HTML)](docs/Guia_Docker_CLI_Exposicion.html) | Guía interactiva de 12 diapositivas para manejar y explicar Docker 100% por terminal (`cmd.exe`/PowerShell) sin Docker Desktop GUI, con guion de 90s, Plan B y 10 preguntas. |
| [Guía Paso a Paso de Docker por Comandos CLI (Markdown)](docs/GUIA_USO_DOCKER_CLI_PASO_A_PASO.md) | Manual paso a paso explicando cada comando y flag (`pull`, `build`, `run`, `ps`, `logs`, `inspect`, `stats`, `exec`, `pause/unpause`, `stop/start/restart`, `rm -f`, `rmi`, `prune`, `push` y `docker compose`). |
| [Product Backlog, Gestión y Sostenibilidad](docs/PRODUCT_BACKLOG_Y_GESTION.md) | PBIs (`PBI-01` a `PBI-07`) vinculados a ramas remotas, Historias de Usuario, **Definition of Done (DoD)** y **Sostenibilidad** (Requisitos `a`, `c`, `d`, `e` y Competencia `b`). |
| [Wireframes de Interfaz (`docs/wireframes/`)](docs/wireframes/wf_01_carga_e_inicio.svg) | Bocetos SVG de las 3 pantallas principales: [Carga e Inicio](docs/wireframes/wf_01_carga_e_inicio.svg), [Cámara Guiada y Escaneo TTA](docs/wireframes/wf_02_camara_guiada_y_escaneo.svg) y [Resultados y Errores](docs/wireframes/wf_03_resultados_y_recomendacion.svg) (Requisito `a`). |
| [Experimentación y Métricas de IA](docs/EXPERIMENTACION_Y_METRICAS_IA.md) | 7 experimentos (`EXP-01` a `EXP-07`), comparativo TrashNet vs. `TrashBusters/combined`, auditoría del modelo y [diagrama de experimentos](docs/matriz_confusion_y_experimentos.svg) (Requisito `f` y Competencia `a`). |
| [Justificación Tecnológica y Alternativas](docs/JUSTIFICACION_TECNOLOGICA_Y_ALTERNATIVAS.md) | Matrices comparativas de ResNet-50, FastAPI, React 19, Docker, Scrum+Gitflow y TDD/ATDD frente a sus alternativas (Requisito `j` y Competencia `c`). |
| [Observaciones del Docente y Mejoras](docs/MEJORAS_Y_OBSERVACIONES_DOCENTE.md) | Trazabilidad completa de retroalimentaciones recibidas, acciones correctivas y resultados en el incremento final (Requisito `k` y Consideración `f`). |
| [Manual Técnico Detallado (PDF)](docs/Manual_Tecnico_Detallado_EcoClasifica.pdf) | Manual técnico imprimible consolidado en PDF dentro de `docs/`. |


