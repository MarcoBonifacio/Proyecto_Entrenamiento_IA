# Guía Paso a Paso de Docker por Terminal (CLI) — EcoClasifica

Esta guía explica cómo operar **Docker 100% por comandos** (`PowerShell` o `cmd.exe`) sin utilizar la interfaz gráfica de Docker Desktop, empleando exclusivamente la imagen oficial **`yury1289/ecoclasifica:latest`**.

---

## 1. Requisitos previos y verificación inicial

Antes de descargar o arrancar un contenedor, comprueba que el CLI y el motor (daemon Linux) de Docker estén activos y verifica que no exista ningún contenedor o imagen vieja ocupando el nombre `ecoclasifica` o el puerto `8000`:

```powershell
docker --version
docker compose version
docker info --format "{{.ServerVersion}} ({{.OSType}}/{{.Architecture}})"
docker images
docker ps -a
```

### ¿Qué hace cada comando?
| Comando / Flag | Qué hace exactamente |
|---|---|
| `docker --version` | Muestra la versión instalada del cliente CLI de Docker. |
| `docker compose version` | Confirma que Docker Compose v2 está habilitado como subcomando oficial. |
| `docker info --format ...` | Consulta al daemon en segundo plano e imprime su versión, sistema operativo (`linux`) y arquitectura (`x86_64`). |
| `docker images` | Lista las imágenes descargadas o construidas localmente, su `TAG`, `IMAGE ID` y tamaño en disco. |
| `docker ps -a` | Lista todos los contenedores (en ejecución y detenidos) junto con su estado, puertos y nombre asignado. |

---

## 2. Descargar la imagen oficial desde Docker Hub

Para obtener la imagen compilada (con Python 3.11, PyTorch CPU-only, FastAPI, la interfaz React compilada y los pesos ResNet-50 integrados) en cualquier máquina:

```powershell
docker pull yury1289/ecoclasifica:latest
```

### ¿Qué hace cada parte?
- **`docker pull`**: se conecta al registro público Docker Hub (`docker.io`) y descarga todas las capas faltantes de la imagen.
- **`yury1289/ecoclasifica`**: identificador del repositorio en Docker Hub (`usuario/nombre_imagen`).
- **`:latest`**: etiqueta (*tag*) que apunta a la última versión publicada.

---

## 3. Construir la imagen localmente desde el `Dockerfile`

Si modificaste código fuente en `src/`, el frontend en `frontend/dist/` o el modelo en `models/ecoclasifica-resnet50/`, reconstruye la imagen desde la raíz `Proyecto_Entrenamiento_IA`:

```powershell
docker build -t yury1289/ecoclasifica:latest .
docker history yury1289/ecoclasifica:latest
```

### ¿Qué hace cada comando y componente?
| Elemento | Qué hace exactamente |
|---|---|
| `docker build` | Lee el archivo `Dockerfile` instrucción por instrucción y empaqueta la imagen resultante. |
| `-t yury1289/ecoclasifica:latest` | Asigna el nombre oficial de repositorio y etiqueta (`tag`) directamente a la imagen construida. |
| `.` (punto final) | Define el contexto de construcción (carpeta actual) que Docker envía al daemon, filtrado por `.dockerignore`. |
| `.dockerignore` | Excluye archivos innecesarios (`venv/`, `node_modules/`, `.git/`, `docs/`, cachés) para acelerar el build y reducir peso. |
| `requirements-docker.txt` | Instala PyTorch CPU-only y dependencias estrictas de ejecución, evitando ~2.5 GB de librerías CUDA de GPU. |
| `docker history yury1289/ecoclasifica:latest` | Muestra cada capa construida, el comando `Dockerfile` que la originó y cuánto espacio ocupa. |

---

## 4. Crear e iniciar el contenedor

- **Arranque estándar en el puerto `8000` (incluye Túnel HTTPS Cloudflare integrado):**
  ```powershell
  docker run -d --name ecoclasifica -p 8000:8000 --restart unless-stopped yury1289/ecoclasifica:latest
  docker logs -f ecoclasifica
  ```
- **Arranque solo local / offline (desactivando el túnel HTTPS):**
  ```powershell
  docker run -d --name ecoclasifica -p 8000:8000 -e ENABLE_TUNNEL=false --restart unless-stopped yury1289/ecoclasifica:latest
  ```
- **Arranque en puerto alterno (`8080`, si el `8000` está ocupado):**
  ```powershell
  docker run -d --name ecoclasifica -p 8080:8000 --restart unless-stopped yury1289/ecoclasifica:latest
  ```

Una vez activo, abre en tu navegador:
- Interfaz web local: `http://localhost:8000/ui` (o `8080/ui`)
- Enlace público HTTPS automático (para cámara en celular o compartir al docente): el banner `Publico HTTPS : https://...trycloudflare.com/ui` que imprime `docker logs -f ecoclasifica`
- Documentación interactiva Swagger: `http://localhost:8000/docs`
- Endpoint de salud JSON: `http://localhost:8000/health`

*(Si prefieres doble clic sin escribir comandos ni instalar Python/Node/`cloudflared.exe`, también puedes ejecutar `iniciar_docker.bat`.)*

### ¿Qué hace cada flag de `docker run`?
| Flag / Argumento | Qué hace exactamente |
|---|---|
| `docker run` | Crea un contenedor nuevo a partir de una imagen y ejecuta su proceso principal (`uvicorn`). |
| `-d` (`--detach`) | Ejecuta el contenedor en segundo plano para dejar libre tu terminal. |
| `--name ecoclasifica` | Asigna un nombre legible al contenedor para referenciarlo sin usar su ID hexadecimal. |
| `-p 8000:8000` | Publica y enlaza `<puerto_host>:<puerto_contenedor>`, redirigiendo el tráfico de tu PC al puerto `8000` donde escucha Uvicorn. |
| `--restart unless-stopped` | Reinicia el contenedor automáticamente si falla o si se reinicia Docker/PC, salvo que lo detengas manualmente con `docker stop`. |
| `yury1289/ecoclasifica:latest` | Imagen base desde la cual se instancia el contenedor. |

---

## 5. Monitoreo, salud (`healthy`), logs, recursos e inspección interna

```powershell
# 1. Ver contenedores activos y estado del HEALTHCHECK (Up ... (healthy))
docker ps

# 2. Ver logs en tiempo real de Uvicorn y precarga del modelo (Ctrl+C sale de la vista sin apagar el contenedor)
docker logs -f ecoclasifica

# 3. Ver solo las últimas 15 líneas de logs sin quedarse bloqueado
docker logs -n 15 ecoclasifica

# 4. Consultar exactamente el valor del estado HEALTHCHECK
docker inspect --format "{{.State.Health.Status}}" ecoclasifica

# 5. Medir consumo real de CPU y memoria RAM en ese instante
docker stats --no-stream ecoclasifica

# 6. Probar el endpoint /health desde PowerShell
Invoke-RestMethod http://localhost:8000/health

# 7. Ejecutar un comando Linux dentro del contenedor para verificar archivos empaquetados
docker exec -it ecoclasifica ls -la /app/models/ecoclasifica-resnet50
```

### ¿Qué hace cada comando y flag?
- **`docker ps`**: muestra contenedores actualmente corriendo; en la columna `STATUS` aparecerá `(health: starting)` al iniciar y `(healthy)` cuando el `HEALTHCHECK` responda HTTP `200`.
- **`docker logs -f`**: `-f` (*follow*) mantiene abierta la transmisión de salida estándar/error del contenedor.
- **`docker logs -n 15`**: `-n` (*tail*) imprime solo las últimas `15` líneas.
- **`docker inspect --format ...`**: lee metadatos JSON del contenedor y extrae solo la propiedad `.State.Health.Status`.
- **`docker stats --no-stream`**: obtiene una instantánea (`--no-stream`) del uso de CPU %, RAM, red y I/O de disco.
- **`docker exec -it`**: abre un subproceso interactivo (`-i` stdin abierto + `-t` pseudo-TTY) dentro del sistema de archivos aislado del contenedor (`ls -la`, `bash`/`sh`, etc.).

---

## 6. Pausar, reanudar, detener, iniciar y reiniciar

```powershell
# Congelar procesos en memoria RAM (pausa) y reanudar
docker pause ecoclasifica
docker unpause ecoclasifica

# Apagar el servicio limpiamente (detiene Uvicorn, conserva el contenedor)
docker stop ecoclasifica

# Volver a encender el mismo contenedor ya existente
docker start ecoclasifica

# Reiniciar el contenedor (detener + iniciar)
docker restart ecoclasifica
```

### Diferencia clave entre `pause` y `stop`
| Acción | Qué hace | ¿Se conserva en memoria RAM? | ¿Cuándo usarla? |
|---|---|---|---|
| `docker pause` / `docker unpause` | Usa *cgroups freezer* de Linux para suspender todos los hilos del contenedor y reanudarlos exactamente en el mismo punto. | **Sí** | Cuando quieres congelar temporalmente consumo de CPU durante pruebas sin descargar el modelo de RAM. |
| `docker stop` / `docker start` | Envía `SIGTERM` a Uvicorn para cerrar el proceso limpiamente; el contenedor queda en estado `Exited` en `docker ps -a`. | **No** | Cuando terminas de trabajar o deseas liberar RAM manteniendo la configuración del contenedor lista para arrancarlo otra vez. |
| `docker restart` | Ejecuta un `stop` seguido de un `start` sobre el mismo contenedor. | **Se recarga** | Tras cambiar condiciones externas o querer recargar desde cero `lifespan`. |

---

## 7. Actualizar a una versión nueva publicada en Docker Hub

Cuando se publica una actualización de `yury1289/ecoclasifica:latest`:

```powershell
docker rm -f ecoclasifica
docker pull yury1289/ecoclasifica:latest
docker run -d --name ecoclasifica -p 8000:8000 --restart unless-stopped yury1289/ecoclasifica:latest
```

---

## 8. Eliminar contenedores, eliminar imágenes y liberar espacio

```powershell
# Eliminar un contenedor que ya está detenido
docker rm ecoclasifica

# Detener (si sigue corriendo) y eliminar el contenedor en un solo paso (-f = force)
docker rm -f ecoclasifica

# Ver cuánto espacio ocupan imágenes, contenedores y caché de build
docker system df

# Eliminar capas huérfanas (<none>) que quedaron de reconstrucciones anteriores (-f omite confirmación)
docker image prune -f

# Eliminar la imagen oficial descargada o construida (requiere haber eliminado antes sus contenedores)
docker rmi yury1289/ecoclasifica:latest
```

> **Nota sobre alias duplicado en tu máquina:** Si alguna vez construiste con una etiqueta local adicional `ecoclasifica:latest` que comparte el mismo `IMAGE ID` que `yury1289/ecoclasifica:latest`, puedes quitar solo el alias local sin borrar las capas reales ejecutando:
> ```powershell
> docker rmi ecoclasifica:latest
> ```

---

## 9. Publicar una nueva imagen a Docker Hub (para el mantenedor)

```powershell
docker login -u yury1289
docker push yury1289/ecoclasifica:latest
```

- **`docker login -u yury1289`**: autentica la sesión CLI con tu cuenta de Docker Hub.
- **`docker push`**: sube únicamente las capas nuevas o modificadas hacia `docker.io/yury1289/ecoclasifica:latest` e imprime el `digest: sha256:...` oficial.

---

## 10. Flujo equivalente con Docker Compose

Estando ubicado en la carpeta `Proyecto_Entrenamiento_IA` (donde vive `docker-compose.yml`), puedes operar todo de manera declarativa sin repetir flags:

```powershell
# Validar sintaxis del archivo docker-compose.yml sin ejecutar nada
docker compose config

# Descargar la imagen declarada (yury1289/ecoclasifica:latest) desde Docker Hub
docker compose pull

# Levantar el servicio en segundo plano usando la imagen existente o descargada
docker compose up -d

# Levantar en un puerto distinto desde PowerShell usando la variable HOST_PORT
$env:HOST_PORT=8080; docker compose up -d

# Reconstruir la imagen localmente desde el Dockerfile y levantar inmediatamente
docker compose up -d --build

# Ver estado, ver logs en vivo, pausar/detener o reiniciar el servicio
docker compose ps
docker compose logs -f
docker compose stop
docker compose start
docker compose restart

# Detener y eliminar el contenedor + la red creada por Compose
docker compose down
```

---

## 11. Tabla resumen de referencia rápida

| Objetivo | Comando exacto |
|---|---|
| Verificar motor e imágenes | `docker info --format "{{.ServerVersion}}"` / `docker images` / `docker ps -a` |
| Descargar imagen oficial | `docker pull yury1289/ecoclasifica:latest` |
| Construir imagen local | `docker build -t yury1289/ecoclasifica:latest .` |
| Iniciar contenedor en `8000` | `docker run -d --name ecoclasifica -p 8000:8000 --restart unless-stopped yury1289/ecoclasifica:latest` |
| Ver logs y estado `healthy` | `docker ps` / `docker logs -n 15 ecoclasifica` / `docker inspect --format "{{.State.Health.Status}}" ecoclasifica` |
| Ver RAM/CPU y archivos internos | `docker stats --no-stream ecoclasifica` / `docker exec -it ecoclasifica ls -la /app/models/ecoclasifica-resnet50` |
| Pausar y reanudar | `docker pause ecoclasifica` / `docker unpause ecoclasifica` |
| Detener, iniciar y reiniciar | `docker stop ecoclasifica` / `docker start ecoclasifica` / `docker restart ecoclasifica` |
| Eliminar contenedor | `docker rm -f ecoclasifica` |
| Limpiar capas y borrar imagen | `docker image prune -f` / `docker rmi yury1289/ecoclasifica:latest` |

---

## 12. Solución rápida de problemas frecuentes

1. **`Bind for 0.0.0.0:8000 failed: port is already allocated`**
   Otro proceso (como Uvicorn local o un contenedor previo) ocupa el puerto `8000`.
   - Ver qué proceso usa el puerto: `netstat -ano | findstr :8000`
   - O levantar el contenedor en `8080`: `docker run -d --name ecoclasifica -p 8080:8000 yury1289/ecoclasifica:latest`
2. **`The container name "/ecoclasifica" is already in use`**
   Quedó un contenedor previo (incluso detenido). Elimínalo antes de crear uno nuevo:
   ```powershell
   docker rm -f ecoclasifica
   ```
3. **El estado aparece como `(health: starting)` al recién iniciar**
   Es normal durante los primeros segundos mientras `lifespan` carga en memoria los `94.3 MB` de ResNet-50 y ejecuta el warm-up; el `HEALTHCHECK` pasa automáticamente a `(healthy)` al responder `/health`.
