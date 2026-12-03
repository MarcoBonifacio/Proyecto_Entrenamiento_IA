# Justificación Tecnológica y Comparativa con Alternativas — EcoClasifica

Documento de evidencia para la **Competencia c (Uso de herramientas modernas)** y el **Requisito j** (*justificación de la selección de técnicas, metodologías y herramientas utilizadas, comparándolas con otras alternativas*).

---

## 1. Modelo de Inteligencia Artificial

| Criterio | **Microsoft ResNet-50 (Elegido)** | MobileNetV2 | EfficientNet-B0 | ViT-Base (`google/vit-base-patch16-224`) | VGG16 |
|---|---|---|---|---|---|
| **Parámetros / Peso** | ~25.6M (~94.3 MB `safetensors`) | ~3.5M (~14 MB) | ~5.3M (~21 MB) | ~86M (~340 MB) | ~138M (~528 MB) |
| **Inferencia en CPU** | Rápida (150–300 ms) | Muy rápida | Media | Lenta en CPU sin GPU | Lenta y pesada |
| **Capacidad de extracción visual** | Alta (bloques residuales 50 capas) | Moderada (convoluciones separables) | Alta (requiere más ajuste fino) | Muy alta, pero exige datasets grandes | Alta, pero propensa a sobreajuste |
| **Ecosistema Hugging Face** | Nativo (`ResNetForImageClassification`) | Menor soporte directo HF | Soporte variable | Nativo, muy pesado para Docker | Obsoleto para contenedores ligeros |

**Justificación:** `microsoft/resnet-50` ofrece el mejor equilibrio entre capacidad representacional sobre texturas de materiales (metal, vidrio, plástico, cartón, papel) y viabilidad de ejecución en **CPU estándar** dentro de un contenedor Docker universitario, gracias a sus conexiones residuales y *transfer learning* desde ImageNet-1k.

---

## 2. Framework de Backend y API REST

| Criterio | **FastAPI + Uvicorn (Elegido)** | Flask | Django REST Framework (DRF) |
|---|---|---|---|
| **Rendimiento / ASGI** | Asíncrono nativo (ASGI) con Uvicorn | Síncrono por defecto (WSGI) | Síncrono pesado (ORM/Admin innecesarios) |
| **Validación de contratos** | Pydantic integrado con tipos Python | Manual o con Marshmallow | Serializers acoplados a modelos DB |
| **Documentación automática** | Swagger UI (`/docs`) y ReDoc (`/redoc`) automáticos | Requiere librerías externas | Requiere `drf-spectacular` |
| **Curva y ligereza** | Ideal para microservicios de ML | Simple, pero sin tipado ni OpenAPI nativo | Excesivo para un servicio sin base de datos relacional |

**Justificación:** FastAPI permite definir esquemas estrictos de entrada/salida, precargar el modelo en el evento `lifespan`, montar el build estático de React en `/ui` y exponer documentación OpenAPI interactiva en `/docs` sin configuración adicional.

---

## 3. Interfaz Gráfica de Usuario (Frontend)

| Criterio | **React 19 + TypeScript + Vite + Tailwind v4 (Elegido)** | Gradio (usado en v1) | Vue 3 | Angular |
|---|---|---|---|---|
| **Control UX/UI** | Total (Glassmorphism, cámara guiada `getUserMedia`, `Ctrl+V`, *typewriter*) | Limitado a widgets predefinidos | Alto | Alto, pero más verboso |
| **Tipado y mantenibilidad** | TypeScript `~6.0.3` estricto | Solo Python | Opcional | TypeScript obligatorio |
| **Peso del build de producción** | ~1.01 MB estáticos servidos por FastAPI (`/ui`) | Requiere servidor Gradio aparte (`:7860`) | Ligero (~1 MB) | Más pesado |
| **Integración en Docker único** | Se sirve como estático desde FastAPI en `:8000/ui` | Obliga a exponer 2 puertos o proxy | Similar a React | Mayor complejidad de build |

**Justificación:** La migración desde Gradio hacia React 19 + Vite permitió diseñar una experiencia *Glassmorphism* responsiva para móvil y escritorio, implementar recorte guiado de cámara en tiempo real y servir toda la aplicación en un único puerto (`8000`).

---

## 4. Despliegue y Portabilidad

| Criterio | **Docker + Docker Compose + Docker Hub (Elegido)** | Instalación manual (`venv` + `npm`) | Máquina Virtual (OVA / VirtualBox) |
|---|---|---|---|
| **Portabilidad multi-equipo** | Idéntica en Windows/Linux/macOS | Falla por versiones de Python, Node o DLLs | Portátil pero pesada (10–20 GB) |
| **Inclusión de pesos (`94.3 MB`)** | Empaquetados en `yury1289/ecoclasifica:latest` | Requiere descarga manual aparte | Incluida, pero muy lenta de distribuir |
| **Monitoreo de salud** | `healthcheck` nativo en `docker-compose.yml` | Sin supervisión automática | Requiere configuración de SO completo |

**Justificación:** Docker garantiza que el docente y cualquier integrante del equipo ejecuten exactamente el mismo entorno (`python:3.11-slim` + `libgl1` + modelo afinado + SPA React) con un solo comando (`docker compose up -d`).

---

## 5. Metodología de Gestión y Flujo de Versionado

| Criterio | **Scrum + Gitflow (`main`/`develop`/`master`/`feature/*`) (Elegido)** | Modelo en Cascada | Desarrollo Ad-hoc en una sola rama |
|---|---|---|---|
| **Adaptación a feedback docente** | Alta: cada Sprint incorpora mejoras del docente (ej. TTA y cámara en Sprint 4) | Rígida: cambios tardíos son costosos | Desordenada y propensa a conflictos |
| **Trazabilidad por PBI** | 1 rama remota por cada PBI con PRs revisados | Sin trazabilidad incremental | Imposible auditar aportes individuales |

---

## 6. Pruebas y Automatización de Calidad (CI/CD)

| Criterio | **TDD + ATDD + GitHub Actions + Flake8 + Coverage (Elegido)** | Pruebas manuales únicamente | Jenkins auto-hospedado |
|---|---|---|---|
| **Prevención de regresiones** | Automática en cada `push` y `pull_request` (Python 3.10/3.11 + Node 22) | Propensa a errores humanos | Requiere servidor dedicado 24/7 |
| **Validación de requisitos** | TDD valida unidades internas; ATDD valida criterios `Given/When/Then` | No verifica criterios de negocio automáticamente | Similar a Actions, pero mayor costo operativo |
| **Calidad de código** | `flake8` (0 errores PEP8) y `coverage --fail-under=60` | Sin métricas objetivas | Configurable con plugins |
