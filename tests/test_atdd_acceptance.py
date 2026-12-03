"""Pruebas de Aceptación (ATDD) para EcoClasifica.

Cada caso de prueba representa un criterio de aceptación en formato
Given / When / Then asociado a los ítems del Product Backlog (PBI-01 a PBI-07).
"""

from __future__ import annotations

import base64
import io
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from src.ecoclasifica import classify_residue
from src.fastapi_app import TAMANO_MAXIMO_BYTES, app


class TestATDDAcceptanceScenarios(unittest.TestCase):
    """Suite ATDD basada en historias de usuario y criterios de aceptación."""

    @classmethod
    def setUpClass(cls) -> None:
        # Se instancia TestClient directamente para pruebas rápidas sin disparar el warm-up de red.
        cls.client = TestClient(app)

    @staticmethod
    def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (224, 224)) -> bytes:
        img = Image.new("RGB", size, color=(64, 160, 96))
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return buf.getvalue()

    def test_atdd_01_pbi02_health_and_classes_catalog(self) -> None:
        """
        Scenario: ATDD-01 (PBI-02) Consulta de estado del servicio y catálogo de 6 clases
        Given el servidor FastAPI de EcoClasifica está desplegado
        When el usuario o la interfaz consulta GET /health y GET /classes
        Then ambos responden HTTP 200 con status 'ok' y las 6 categorías en español con recomendaciones.
        """
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        health_json = health.json()
        self.assertEqual(health_json["status"], "ok")
        self.assertIn("modelo_afinado_disponible", health_json)

        classes = self.client.get("/classes")
        self.assertEqual(classes.status_code, 200)
        classes_json = classes.json()
        self.assertEqual(classes_json["total_clases"], 6)
        for item in classes_json["clases"]:
            self.assertTrue(item["categoria"])
            self.assertTrue(item["consejo"])

    @patch("src.fastapi_app.classify_image_api")
    def test_atdd_02_pbi02_pbi07_classify_multipart_and_base64(
        self, mock_classify: MagicMock
    ) -> None:
        """
        Scenario: ATDD-02 (PBI-02 / PBI-07) Clasificación de residuo válida vía multipart y Base64
        Given una fotografía válida de un residuo (PNG o Base64)
        When el usuario la envía a POST /classify y POST /classify/base64
        Then el sistema responde HTTP 200 con categoría en español, confianza, emoji y recomendación.
        """
        mock_classify.return_value = {
            "error": False,
            "categoria": "Plástico",
            "confianza": 0.91,
            "emoji": "♻️",
            "recomendacion": "RECICLABLE — Enjuaga el envase y deposita en el contenedor amarillo.",
            "todas_las_predicciones": {
                "Plástico": 0.91,
                "Vidrio": 0.03,
                "Metal": 0.02,
                "Cartón": 0.02,
                "Papel": 0.01,
                "Basura general": 0.01,
            },
            "modelo_afinado": True,
        }

        img_bytes = self._make_image_bytes("PNG")
        resp_multipart = self.client.post(
            "/classify",
            files={"file": ("botella.png", img_bytes, "image/png")},
        )
        self.assertEqual(resp_multipart.status_code, 200)
        data = resp_multipart.json()
        self.assertFalse(data["error"])
        self.assertEqual(data["categoria"], "Plástico")
        self.assertEqual(len(data["todas_las_predicciones"]), 6)
        self.assertIn("RECICLABLE", data["recomendacion"])

        b64_payload = base64.b64encode(img_bytes).decode("utf-8")
        resp_b64 = self.client.post(
            "/classify/base64",
            json={"image_base64": f"data:image/png;base64,{b64_payload}"},
        )
        self.assertEqual(resp_b64.status_code, 200)
        self.assertEqual(resp_b64.json()["categoria"], "Plástico")

    def test_atdd_03_pbi03_security_rejections_on_invalid_uploads(self) -> None:
        """
        Scenario: ATDD-03 (PBI-03) Rechazo seguro de archivos vacíos, pesados, falsificados o diminutos
        Given entradas maliciosas o inválidas (0 B, >10 MB, .pdf, texto disfrazado de .png, 5x5 px)
        When se envían a POST /classify
        Then la API responde HTTP 400 o HTTP 413 con un campo 'detail' descriptivo sin caer el servicio.
        """
        empty_resp = self.client.post(
            "/classify",
            files={"file": ("vacio.png", b"", "image/png")},
        )
        self.assertEqual(empty_resp.status_code, 400)
        self.assertIn("detail", empty_resp.json())

        heavy_resp = self.client.post(
            "/classify",
            files={"file": ("pesado.png", b"A" * (TAMANO_MAXIMO_BYTES + 1), "image/png")},
        )
        self.assertEqual(heavy_resp.status_code, 413)
        self.assertIn("detail", heavy_resp.json())

        pdf_resp = self.client.post(
            "/classify",
            files={"file": ("archivo.pdf", self._make_image_bytes(), "image/png")},
        )
        self.assertEqual(pdf_resp.status_code, 400)

        spoof_resp = self.client.post(
            "/classify",
            files={"file": ("falso.png", b"no soy imagen" * 10, "image/png")},
        )
        self.assertEqual(spoof_resp.status_code, 400)

        tiny_resp = self.client.post(
            "/classify",
            files={"file": ("tiny.png", self._make_image_bytes(size=(5, 5)), "image/png")},
        )
        self.assertEqual(tiny_resp.status_code, 400)

    def test_atdd_04_pbi05_pbi06_spa_served_at_ui_route(self) -> None:
        """
        Scenario: ATDD-04 (PBI-05 / PBI-06) La interfaz web compilada se sirve en GET /ui
        Given el bundle de producción frontend/dist/index.html existe en el proyecto
        When el usuario navega a GET /ui
        Then el servidor responde HTTP 200 con contenido HTML de la aplicación EcoClasifica.
        """
        resp = self.client.get("/ui")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers.get("content-type", ""))
        self.assertIn('<div id="root"></div>', resp.text)
        self.assertIn("/assets/index-", resp.text)

    def test_atdd_05_pbi04_low_resolution_business_rule_penalizes_confidence(self) -> None:
        """
        Scenario: ATDD-05 (PBI-04) Regla de negocio penaliza confianza ante imágenes menores a 128 px
        Given una descripción válida de residuo plástico y dimensiones de 64x64 píxeles
        When se evalúa classify_residue
        Then normaliza la categoría a 'plastic' y aplica el factor de penalización por baja resolución.
        """
        high_res = classify_residue("Botella de plastico", image_size=(224, 224))
        low_res = classify_residue("Botella de plastico", image_size=(64, 64))
        self.assertEqual(high_res["category"], "plastic")
        self.assertEqual(low_res["category"], "plastic")
        self.assertLess(low_res["confidence"], high_res["confidence"])


if __name__ == "__main__":
    unittest.main()
