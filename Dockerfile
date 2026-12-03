FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ECOCLASIFICA_MODEL_PATH=/app/models/ecoclasifica-resnet50 \
    ECOCLASIFICA_FRONTEND_DIST=/app/frontend/dist \
    ENABLE_TUNNEL=true

# Dependencias de sistema (OpenCV/Pillow/torchvision)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencias Python optimizadas para CPU en producción (capa cacheable)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Binario oficial cloudflared para túnel HTTPS opcional/automático sin instalar nada en el host
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', '/usr/local/bin/cloudflared')" \
    && chmod +x /usr/local/bin/cloudflared \
    && cloudflared --version

# Código fuente y punto de entrada
COPY src/ ./src/
COPY docker_entrypoint.py ./docker_entrypoint.py

# Interfaz web (build de producción de React/Vite)
COPY frontend/dist/ ./frontend/dist/

# Archivos del modelo ResNet-50 afinado
COPY models/ecoclasifica-resnet50/ ./models/ecoclasifica-resnet50/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["python", "/app/docker_entrypoint.py"]
