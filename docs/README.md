# Centro Documental del Proyecto EcoClasifica (`docs/`)

Esta carpeta centraliza **toda la documentación técnica, ágil (SCRUM), experimental, de arquitectura y material interactivo de exposición** requerida para el *Sprint Review* y la Medición de Competencias (*Construcción de Software — Universidad Continental*).

---

## 1. Presentaciones Interactivas en HTML (Exposición y Guía CLI)

| Archivo | Propósito | Cómo abrir |
|---|---|---|
| **[EcoClasifica_Presentacion_Actualizada.html](./EcoClasifica_Presentacion_Actualizada.html)** | Presentación interactiva completa del proyecto actualizado (22 diapositivas): SCRUM, PBIs, Rúbrica (20 pts), Competencias (`a`, `b`, `c`), Cámara móvil + TTA + modelo Drive, Comparativas tecnológicas, Docker optimizado y Mejoras. | Doble clic en el navegador (funciona 100% offline). |
| **[Guia_Docker_CLI_Exposicion.html](./Guia_Docker_CLI_Exposicion.html)** | Guía interactiva de **Docker 100% por Comandos (`cmd.exe` / PowerShell)** sin usar la interfaz gráfica de Docker Desktop (12 diapositivas): conceptos, `build`, `run`, `logs`, `inspect`, `compose`, Docker Hub, guion de demo en 90s, Plan B y banco de 10 preguntas del docente. | Doble clic en el navegador (o botón Copiar en cada comando). |
| **[Manual_Tecnico_Detallado_EcoClasifica.pdf](./Manual_Tecnico_Detallado_EcoClasifica.pdf)** | Documento técnico imprimible en PDF con el detalle de módulos, versiones, validaciones y ramas. | Visor PDF / navegador. |

---

## 2. Documentación Ágil, Técnica y de Competencias (Markdown + SVG)

| Documento | Qué contiene | Competencia / Requisito que cubre |
|---|---|---|
| **[GUIA_USO_DOCKER_CLI_PASO_A_PASO.md](./GUIA_USO_DOCKER_CLI_PASO_A_PASO.md)** | Manual paso a paso de **Docker por terminal (CLI)** usando `yury1289/ecoclasifica:latest`: explicación detallada de cada comando y flag (`pull`, `build`, `run`, `ps`, `logs`, `inspect`, `stats`, `exec`, `pause/unpause`, `stop/start/restart`, `rm -f`, `rmi`, `prune`, `push` y `docker compose`). | **Competencia c** (Despliegue y portabilidad Docker CLI). |
| **[SCRUM_PROYECTO_ECOCLASIFICA.md](./SCRUM_PROYECTO_ECOCLASIFICA.md)** | Roles Scrum (PO, SM, Devs), Visión del Producto, 4 Sprints, estimación Fibonacci (68 SP), tabla tipo Burndown, actas de ceremonias (*Planning, Daily, Review, Retrospective*), DoR y DoD. | **Competencia b** (Gestión de proyectos) y requisitos **a, c, d, e**. |
| **[PRODUCT_BACKLOG_Y_GESTION.md](./PRODUCT_BACKLOG_Y_GESTION.md)** | Product Backlog (`PBI-01` a `PBI-07`) vinculado a ramas remotas de GitHub, Historias de Usuario detalladas, Criterios de Aceptación (`Given/When/Then`), checklist DoD y **Criterios de Sostenibilidad** (ODS 12). | Requisitos **a, b, c** y **Competencia b**. |
| **[wireframes/](./wireframes/wf_01_carga_e_inicio.svg)** | 3 wireframes vectoriales SVG: [WF-01 Carga e Inicio](./wireframes/wf_01_carga_e_inicio.svg), [WF-02 Cámara Guiada y Escaneo TTA](./wireframes/wf_02_camara_guiada_y_escaneo.svg) y [WF-03 Resultados y Errores](./wireframes/wf_03_resultados_y_recomendacion.svg). | Requisito **a**. |
| **[EXPERIMENTACION_Y_METRICAS_IA.md](./EXPERIMENTACION_Y_METRICAS_IA.md)** | Auditoría de los 5 archivos del modelo en Google Drive (`training_args.bin`, `model.safetensors`, `label_mapping.json`), 5 experimentos (`EXP-01` a `EXP-05`), interpretación de logits y [diagrama SVG](./matriz_confusion_y_experimentos.svg). | **Competencia a** (Experimentación) y requisito **f**. |
| **[JUSTIFICACION_TECNOLOGICA_Y_ALTERNATIVAS.md](./JUSTIFICACION_TECNOLOGICA_Y_ALTERNATIVAS.md)** | Matrices comparativas justificando ResNet-50, FastAPI, React 19, Docker + Compose, Scrum + Gitflow y TDD/ATDD frente a sus alternativas. | **Competencia c** (Herramientas modernas) y requisito **j**. |
| **[MEJORAS_Y_OBSERVACIONES_DOCENTE.md](./MEJORAS_Y_OBSERVACIONES_DOCENTE.md)** | Trazabilidad completa de las 9 observaciones/mejoras aplicadas durante el semestre, con archivos, ramas y resultados verificados. | Requisito **k** y **Consideración f**. |

---

## 3. Enlace al Entrenamiento Oficial en Google Drive

- **Carpeta Google Drive (`ecoclasifica-resnet50`):** https://drive.google.com/drive/folders/1v9zZShmKc6Dfl13cTGgOZC4fCWb2Fxu7
- **Archivos vinculados localmente en `models/ecoclasifica-resnet50/` y dentro de Docker Hub (`yury1289/ecoclasifica:latest`):**
  `model.safetensors` (`94.3 MB`), `config.json` (`973 B`), `preprocessor_config.json` (`374 B`), `label_mapping.json` (`518 B`) y `training_args.bin` (`5.2 KB`).
