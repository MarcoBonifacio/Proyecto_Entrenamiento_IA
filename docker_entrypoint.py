"""Punto de entrada del contenedor Docker de EcoClasifica.

Inicia FastAPI/Uvicorn en el puerto 8000 y, si ENABLE_TUNNEL está activo,
abre automáticamente un túnel HTTPS rápido con Cloudflare (*.trycloudflare.com)
imprimiendo la URL pública en los logs sin bloquear el modo local offline.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

HEALTH_URL = "http://127.0.0.1:8000/health"
TUNNEL_URL_PATTERN = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
TRUTHY_VALUES = {"1", "true", "yes", "si", "on"}


def _wait_for_health(timeout_sec: int = 45) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(HEALTH_URL, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def _run_tunnel(stop_event: threading.Event, proc_holder: dict[str, subprocess.Popen[str] | None]) -> None:
    cloudflared_bin = shutil.which("cloudflared")
    if not cloudflared_bin:
        print("[EcoClasifica] Aviso: 'cloudflared' no está instalado; solo modo local.", flush=True)
        return

    if not _wait_for_health(45):
        print("[EcoClasifica] Aviso: /health no respondió a tiempo; omitiendo túnel HTTPS.", flush=True)
        return

    if stop_event.is_set():
        return

    print("[EcoClasifica] Abriendo túnel HTTPS automático con Cloudflare...", flush=True)
    try:
        tunnel_proc = subprocess.Popen(
            [cloudflared_bin, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        proc_holder["tunnel"] = tunnel_proc
    except Exception as exc:
        print(
            f"[EcoClasifica] Aviso: no se pudo iniciar cloudflared ({exc}). "
            "Disponible en localhost:8000.",
            flush=True,
        )
        return

    announced = False
    if tunnel_proc.stdout is not None:
        for line in tunnel_proc.stdout:
            if stop_event.is_set():
                break
            match = TUNNEL_URL_PATTERN.search(line)
            if match and not announced:
                announced = True
                public_url = match.group(0)
                print(
                    "\n"
                    "======================================================================\n"
                    "  EcoClasifica LISTO (Docker + Tunel HTTPS Cloudflare)\n"
                    "  - Local         : http://localhost:8000/ui\n"
                    f"  - Publico HTTPS : {public_url}/ui\n"
                    f"  - Swagger API   : {public_url}/docs\n"
                    "======================================================================\n",
                    flush=True,
                )

    rc = tunnel_proc.wait()
    if not stop_event.is_set() and not announced:
        print(
            f"[EcoClasifica] Túnel Cloudflare terminó (código {rc}). "
            "La API sigue disponible localmente en http://localhost:8000/ui",
            flush=True,
        )


def main() -> int:
    uvicorn_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.fastapi_app:app",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--loop",
        "asyncio",
    ]
    api_proc = subprocess.Popen(uvicorn_cmd)
    proc_holder: dict[str, subprocess.Popen[str] | None] = {"tunnel": None}
    stop_event = threading.Event()

    def _shutdown(signum: int, _frame: object) -> None:
        stop_event.set()
        tunnel_proc = proc_holder.get("tunnel")
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        if api_proc.poll() is None:
            api_proc.terminate()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    enable_tunnel = os.environ.get("ENABLE_TUNNEL", "true").strip().lower() in TRUTHY_VALUES
    if enable_tunnel:
        threading.Thread(target=_run_tunnel, args=(stop_event, proc_holder), daemon=True).start()
    else:
        print(
            "[EcoClasifica] Túnel desactivado (ENABLE_TUNNEL=false). "
            "Disponible en http://localhost:8000/ui",
            flush=True,
        )

    return api_proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
