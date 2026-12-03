@echo off
setlocal
cd /d "%~dp0"

echo ======================================================================
echo   EcoClasifica - Inicio Rapido 100%% Docker (Sin Python / Node / EXE)
echo ======================================================================

docker info >nul 2>&1
if errorlevel 1 (
    echo ERROR: Docker Desktop o el motor de Docker no esta iniciado.
    echo Abre Docker Desktop, espera unos segundos y vuelve a ejecutar este archivo.
    pause
    exit /b 1
)

echo [1/3] Limpiando contenedor previo (si existe)...
docker rm -f ecoclasifica >nul 2>&1

echo [2/3] Descargando ultima version oficial (yury1289/ecoclasifica:latest)...
docker pull yury1289/ecoclasifica:latest
if errorlevel 1 (
    echo Aviso: no se pudo consultar Docker Hub, intentando con imagen local...
)

echo [3/3] Iniciando contenedor con API, UI y Tunel HTTPS integrado...
docker run -d --name ecoclasifica -p 8000:8000 --restart unless-stopped yury1289/ecoclasifica:latest
if errorlevel 1 (
    echo ERROR: No se pudo iniciar el contenedor (verifica si el puerto 8000 esta ocupado).
    pause
    exit /b 1
)

echo.
echo Contenedor iniciado! Esperando enlace HTTPS de Cloudflare y estado listo...
echo (Cuando veas "Publico HTTPS : https://...trycloudflare.com/ui", abre ese link)
echo (Pulsa Ctrl+C para cerrar esta ventana cuando quieras; Docker seguira corriendo)
echo.
docker logs -f ecoclasifica
