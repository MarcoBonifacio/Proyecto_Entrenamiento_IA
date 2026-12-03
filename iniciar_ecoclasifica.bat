@echo off
setlocal
cd /d "%~dp0"

echo ========================================================
echo   EcoClasifica - Arranque local + Tunel HTTPS Cloudflare
echo ========================================================

REM 1. Verificar si existe cloudflared.exe en la raiz; si no, descargarlo
if not exist "cloudflared.exe" (
    echo [1/5] Descargando cloudflared.exe...
    curl.exe -L -o "cloudflared.exe" "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    if errorlevel 1 (
        echo Reintentando descarga con PowerShell...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-WebRequest -Uri 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe' -OutFile 'cloudflared.exe'"
    )
    if not exist "cloudflared.exe" (
        echo ERROR: No se pudo descargar cloudflared.exe.
        pause
        exit /b 1
    )
) else (
    echo [1/5] cloudflared.exe ya existe en la raiz.
)

REM 2. Liberar el puerto 8000 si esta ocupado
echo [2/5] Verificando y liberando el puerto 8000 si esta ocupado...
for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000" ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)

REM 3. Compilar el frontend
echo [3/5] Compilando frontend...
cd frontend && call npm run build && cd ..
if errorlevel 1 (
    echo ERROR: Fallo la compilacion del frontend.
    pause
    exit /b 1
)

REM 4. Iniciar backend en nueva ventana detectando entorno virtual o Python del sistema
echo [4/5] Iniciando backend en el puerto 8000...
if exist "venv\Scripts\activate.bat" (
    start "API EcoClasifica" cmd /k "call venv\Scripts\activate.bat && python -m uvicorn src.fastapi_app:app --host 127.0.0.1 --port 8000 --loop asyncio"
) else if exist ".venv\Scripts\activate.bat" (
    start "API EcoClasifica" cmd /k "call .venv\Scripts\activate.bat && python -m uvicorn src.fastapi_app:app --host 127.0.0.1 --port 8000 --loop asyncio"
) else if exist "..\venv\Scripts\activate.bat" (
    start "API EcoClasifica" cmd /k "call ..\venv\Scripts\activate.bat && python -m uvicorn src.fastapi_app:app --host 127.0.0.1 --port 8000 --loop asyncio"
) else (
    start "API EcoClasifica" cmd /k "python -m uvicorn src.fastapi_app:app --host 127.0.0.1 --port 8000 --loop asyncio"
)

REM 5. Esperar 18 segundos y abrir tunel HTTPS en otra ventana
echo [5/5] Esperando 18 segundos a que cargue el modelo...
timeout /t 18 /nobreak >nul
echo Abriendo Tunel Cloudflare...
start "Tunel Cloudflare" cmd /k "cloudflared.exe tunnel --url http://127.0.0.1:8000"

echo Proceso iniciado. Copia la URL https://*.trycloudflare.com/ui de la ventana "Tunel Cloudflare".
