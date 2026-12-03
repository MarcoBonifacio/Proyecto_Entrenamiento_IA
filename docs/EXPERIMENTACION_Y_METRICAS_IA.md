# Experimentación, Entrenamiento e Interpretación de Resultados de IA — EcoClasifica

Documento de evidencia para la **Competencia a (Experimentación)** y el **Requisito f** (*proceso de entrenamiento del modelo de IA, experimentos realizados, métricas obtenidas y análisis e interpretación de los resultados*).

---

## 1. Aclaración Metodológica del Dataset (TrashBusters vs. TrashNet)

Durante la planificación inicial del semestre (`plan-ecoclasifica.txt` y los docstrings originales de `training/train.py`) se evaluó utilizar el dataset remoto `TrashBusters/combinedd` (29,849 imágenes). Sin embargo, al diseñar los experimentos reproducibles en CPU dentro del plazo académico, se enfrentaron dos restricciones prácticas: tiempo de descarga/cómputo en CPU sin GPU dedicada y heterogeneidad extrema de etiquetas.

Por ello, en `training/config.json` se consolidó el entrenamiento efectivo mediante `dataset_name: "imagefolder"` sobre el dataset curado **TrashNet (2,527 imágenes distribuidas en 6 clases: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`)**, con semilla fija `seed: 42` y partición estratificada (`80%` entrenamiento / `20%` evaluación).

---

## 2. Diseño Experimental y Comparativa de Experimentos

Se ejecutaron **4 configuraciones experimentales** incrementales para medir el impacto del *fine-tuning*, el preprocesamiento y el *Test-Time Augmentation* (TTA):

| ID Exp. | Configuración Experimental | Parámetros Clave | Resultado Observado | Diagnóstico Técnico |
|---|---|---|---|---|
| **EXP-01** | **Baseline sin entrenar** (`microsoft/resnet-50` base + cabeza aleatoria de 6 clases) | `num_labels=6`, `ignore_mismatched_sizes=True`, 0 épocas | ~16.7% (clasificación equivalente al azar en 6 clases) | La capa `classifier.1.weight` (`6×2048`) tiene pesos aleatorios sin calibrar hacia residuos. |
| **EXP-02** | **Fine-Tuning en CPU (5 épocas)** | `lr=5e-5`, `batch_size=16`, `weight_decay=0.01`, `warmup_ratio=0.1`, `fp16=false`, `seed=42` | **Accuracy: 58.42%** · **F1 Macro: 0.4709** | Mejora de +41.7 pp sobre el baseline. Se evidencia **compresión de logits** en `classifier.1.weight` por pocas épocas en CPU. |
| **EXP-03** | **Alineación de Preprocesamiento en Inferencia** (`src/preprocess.py`) | Eliminación del doble `img.resize((224,224))` + carga local cacheada de `preprocessor_config.json` (`@lru_cache`) | Preservación fiel de relación de aspecto (`Resize` lado corto + `CenterCrop 224×224`) | Elimina la distorsión geométrica que existía entre `train.py` e inferencia en producción. |
| **EXP-04** | **Inferencia con TTA de 3 vistas + Recorte Guiado + `lifespan`** (PR #6) | `_build_tta_images`: original RGB + espejo horizontal + nitidez `1.25` / contraste `1.10`; promedio Softmax `mean(dim=0)` | Mayor estabilidad en capturas reales de cámara y arranque caliente inmediato (`lifespan`, 0.7s carga inicial y 0.21s inferencias siguientes) | Reduce la varianza ante brillos de plástico/vidrio y evita picos erráticos de una sola vista. |
| **EXP-05** | **Optimización de Contenedor CPU-only (`requirements-docker.txt`)** | PyTorch CPU index (`download.pytorch.org/whl/cpu`) + `HEALTHCHECK` nativo en `Dockerfile` | Eliminación de ~2.5 GB de librerías CUDA/NVIDIA innecesarias en servidor CPU | Mismo comportamiento matemático del modelo con imagen mucho más ligera, rápida de subir/descargar en Docker Hub. |
| **EXP-06** | **Reentrenamiento Completo en 2 Etapas sobre TrashNet (2,527 imágenes reales, split 80/10/10 estratificado)** | Etapa 1: 60 épocas cabeza (`head_lr=3e-3`) sobre features aumentadas (`RandomResizedCrop`, `Flip`, `Rotation 20°`, `ColorJitter`, `Perspective`); Etapa 2: 4 épocas `stages.3` (`1.5e-4`) + cabeza (`6e-4`); `CrossEntropyLoss` con pesos balanceados + `label_smoothing=0.05` (`1133.72s` CPU) | **Test Accuracy: 85.77%** (vs. 62.06% baseline) · **Test F1 Macro: 0.8343** (vs. 0.5172 baseline) · **Confianza media Top-1: 78.97%** (vs. 28.94%) · **Eval Accuracy: 89.33% / F1: 0.8873** | Elimina la compresión de logits y rescata la clase minoritaria `trash` (F1 de `0.0000` → `0.6667` en test y `0.8462` en eval). Además, la UI ahora soporta **detección automática por intervalo tanto en cámara en vivo como en videos grabados (`MP4/WEBM/MOV`) e imágenes**. |
| **EXP-07** | **Entrenamiento Multi-Fondo Real sobre `TrashBusters/combined` (3,720 imágenes balanceadas: 620/clase, split 80/10/10) con `BatchNorm2d` congelado** | Inicio limpio desde `microsoft/resnet-50`; Etapa 1: 60 épocas cabeza (`3e-3`); Etapa 2: 3 épocas `stages.3` (`5e-5`) + cabeza (`2e-4`) manteniendo todas las capas `BatchNorm2d` en `.eval()` (`1377.08s` CPU) | **Test Accuracy: 85.22%** (vs. **50.27%** del modelo previo sobre escenas reales) · **Test F1 Macro: 0.8522** (vs. `0.4871`) · **Confianza media Top-1: 82.69%** · F1 por clase: `cardboard 0.9244`, `trash 0.9032`, `glass 0.8730`, `paper 0.8462`, `metal 0.8226`, `plastic 0.7438` | Corrige el sesgo de fondo blanco de TrashNet y evita la degradación de estadísticas `BatchNorm2d` con lotes pequeños (`batch_size=16`). Etapa 2 supera directamente a Etapa 1 (`0.8384` vs `0.8370` en `eval`) y generaliza a escenas reales multi-objeto y fondos de color. |

*(Diagrama visual en [matriz_confusion_y_experimentos.svg](./matriz_confusion_y_experimentos.svg)).*

---

## 3. Auditoría e Integración del Modelo Entrenado desde Google Drive (`models/ecoclasifica-resnet50/`)

Se verificó e integró el entrenamiento publicado por el equipo en Google Drive (`https://drive.google.com/drive/folders/1v9zZShmKc6Dfl13cTGgOZC4fCWb2Fxu7`), comprobando los 5 artefactos exactos en `models/ecoclasifica-resnet50/`:

- `model.safetensors` (`94,335,752` bytes / ~94.3 MB, SHA-256 `7F93B3...14C3A`): pesos completos de ResNet-50 afinado (idéntico al checkpoint verificado en producción).
- `config.json` (`973` bytes): arquitectura `ResNetForImageClassification`, `id2label` y `label2id` de las 6 categorías (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`), `transformers_version: "5.22.2"`.
- `preprocessor_config.json` (`374` bytes): normalización ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`, `224×224`).
- `label_mapping.json` (`518` bytes): actualizado desde Drive con la estructura completa (`id2label`, `label2id`, `label_names` y `label_names_es`: `['Cartón', 'Vidrio', 'Metal', 'Papel', 'Plástico', 'Basura general']`).
- `training_args.bin` (`5,265` bytes): artefacto binario de `TrainingArguments` integrado desde Drive, cuya inspección confirma los hiperparámetros reales ejecutados en el entrenamiento: `num_train_epochs=5`, `per_device_train_batch_size=16`, `learning_rate=5e-5`, `lr_scheduler_type=linear`, `optim=adamw_torch_fused`, `weight_decay=0.0`, `warmup_steps=0`, `seed=42`, `eval_strategy=epoch`, `save_strategy=epoch`, `load_best_model_at_end=True` y `metric_for_best_model=loss`.

---

## 4. Análisis e Interpretación de Resultados

1. **Comportamiento de Logits y Confianza (`classifier.1.weight`):**
   - Con `learning_rate = 5e-5` durante 5 épocas en CPU, las capas convolucionales residuales conservan sus filtros de ImageNet-1k, pero la cabeza lineal nueva (`6×2048`) desarrolla pesos con diferencias moderadas entre clases.
   - Al aplicar `Softmax(z)`, esto se traduce en **probabilidades distribuidas** (ej. 35%–55% en la clase líder y 10%–20% en categorías visualmente afines) cuando la foto presenta fondos complejos o iluminación irregular.
2. **Patrones de Acierto y Confusión por Categoría:**
   - **Fortalezas (`Papel`, `Cartón`, `Metal`):** Texturas fibrosas y brillos metálicos marcados suelen separarse bien si el objeto está centrado.
   - **Confusiones frecuentes (`Plástico` vs. `Vidrio`):** Ambos comparten transparencias y reflejos especulares; por ello en el **EXP-04** se introdujo una tercera vista TTA con realce de nitidez (`1.25`) y contraste (`1.10`) más el marco guía en la cámara.
   - **Debilidad principal (`Basura general` / `trash`):** Es la clase minoritaria y más heterogénea en TrashNet, lo que reduce el **F1 Macro (0.4709)** respecto al **Accuracy global (58.42%)**.
3. **Impacto del Pre-calentamiento (`lifespan`) y Caché:**
   - Sin precarga, la primera petición HTTP tardaba varios segundos cargando `94.3 MB` desde disco. Con `lifespan` en `src/fastapi_app.py` y `_MODEL_CACHE` en `src/model.py`, las inferencias posteriores se ejecutan directamente en RAM sobre CPU.

---

## 5. Limitaciones Actuales y Líneas Futuras de Experimentación

- **Entrenamiento limitado en CPU (5 épocas):** Escalar a 20–25 épocas en GPU con *two-stage fine-tuning* (entrenar primero solo la cabeza con `lr=1e-3` y luego descongelar las últimas etapas con `lr=5e-5`).
- **Sesgo de fondo limpio:** Incorporar *Data Augmentation* (`RandomResizedCrop`, `ColorJitter`, `RandomRotation`) y mezclar muestras de `TrashBusters/combinedd` con fondos reales de calle/hogar.
- **Estado de contaminación del residuo:** El modelo clasifica material visual, no suciedad orgánica (ej. caja de pizza con grasa).
- **Ausencia de rechazo *Out-of-Distribution*:** `Softmax` siempre distribuye el 100% entre las 6 clases; en una versión futura se aplicará umbral de rechazo cuando la confianza máxima sea inferior a `CONFIDENCE_THRESHOLD (0.60)`.
