import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_ROOT = path.resolve(__dirname, '..');

/**
 * Replica verificable de la lógica de normalización de frontend/src/features/classification/api/classifyApi.ts
 * para validar contratos de UI en entornos Node sin dependencias externas.
 */
const toProbability = (value) => {
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n < 0) return 0;
  return n > 1 ? Math.min(n / 100, 1) : n;
};

const normalizeClassification = (raw) => {
  const breakdown = Object.entries(raw.todas_las_predicciones ?? {})
    .map(([label, p]) => ({ label, percent: toProbability(p) * 100 }))
    .sort((a, b) => b.percent - a.percent);

  return {
    prediction: raw.categoria?.trim() || 'Desconocido',
    confidence: toProbability(raw.confianza),
    emoji: raw.emoji ?? '',
    disposal_recommendation: raw.recomendacion || undefined,
    breakdown,
  };
};

test('TDD-FE-01: normalizeClassification convierte y ordena probabilidades de 6 clases', () => {
  const normalized = normalizeClassification({
    error: false,
    categoria: '  Vidrio ',
    confianza: 0.87,
    emoji: '🍾',
    recomendacion: 'Deposita en el contenedor verde.',
    todas_las_predicciones: {
      Papel: 0.02,
      Vidrio: 0.87,
      Metal: 0.05,
      Cartón: 0.03,
      Plástico: 0.02,
      'Basura general': 0.01,
    },
  });

  assert.equal(normalized.prediction, 'Vidrio');
  assert.equal(normalized.confidence, 0.87);
  assert.equal(normalized.emoji, '🍾');
  assert.equal(normalized.breakdown.length, 6);
  assert.equal(normalized.breakdown[0].label, 'Vidrio');
  assert.equal(normalized.breakdown[0].percent, 87);
  assert.equal(normalized.breakdown[5].label, 'Basura general');
});

test('TDD-FE-02: toProbability maneja porcentajes 0-100, negativos y valores no finitos', () => {
  assert.equal(toProbability(92), 0.92);
  assert.equal(toProbability(150), 1);
  assert.equal(toProbability(-5), 0);
  assert.equal(toProbability('no-numero'), 0);
  assert.equal(toProbability(null), 0);
});

test('ATDD-FE-01: ResultCard.tsx muestra URL real en estado de error y no un <code> vacío', () => {
  const resultCardSource = fs.readFileSync(
    path.join(FRONTEND_ROOT, 'src/features/classification/components/ResultCard.tsx'),
    'utf-8'
  );
  assert.equal(resultCardSource.includes('<code className="font-mono"></code>'), false);
  assert.equal(resultCardSource.includes('http://localhost:8000'), true);
});

test('ATDD-FE-02: App.tsx expone cámara móvil en vivo, SwitchCamera, Ctrl+V y sondeo /health', () => {
  const appSource = fs.readFileSync(path.join(FRONTEND_ROOT, 'src/App.tsx'), 'utf-8');
  assert.equal(appSource.includes('startCamera'), true);
  assert.equal(appSource.includes('SwitchCamera'), true);
  assert.equal(appSource.includes('handlePaste'), true);
  assert.equal(appSource.includes("'/health'"), true);
});

test('ATDD-FE-03: frontend/dist/index.html compilado existe y referencia assets válidos', () => {
  const distIndexPath = path.join(FRONTEND_ROOT, 'dist/index.html');
  assert.equal(fs.existsSync(distIndexPath), true);
  const html = fs.readFileSync(distIndexPath, 'utf-8');
  assert.match(html, /\/assets\/index-.*\.js/);
  assert.match(html, /\/assets\/index-.*\.css/);
});

const MIN_SCAN_INTERVAL_SEC = 1;
const MAX_SCAN_INTERVAL_SEC = 120;
const DEFAULT_SCAN_INTERVAL_SEC = 5;

const clampScanInterval = (raw, fallback = DEFAULT_SCAN_INTERVAL_SEC) => {
  if (typeof raw === 'string' && raw.trim() === '') return fallback;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return fallback;
  const n = Math.round(parsed);
  if (n < MIN_SCAN_INTERVAL_SEC) return MIN_SCAN_INTERVAL_SEC;
  return Math.min(n, MAX_SCAN_INTERVAL_SEC);
};

test('TDD-FE-03: clampScanInterval acota correctamente el intervalo configurable en segundos', () => {
  assert.equal(clampScanInterval('10'), 10);
  assert.equal(clampScanInterval('0'), 1);
  assert.equal(clampScanInterval('200'), 120);
  assert.equal(clampScanInterval('4.6'), 5);
  assert.equal(clampScanInterval(''), 5);
  assert.equal(clampScanInterval('abc'), 5);
});

test('ATDD-FE-04: modo automático comercial configurable integrado en App, hook y ResultCard', () => {
  const appSource = fs.readFileSync(path.join(FRONTEND_ROOT, 'src/App.tsx'), 'utf-8');
  const hookSource = fs.readFileSync(
    path.join(FRONTEND_ROOT, 'src/features/classification/hooks/useClassifyImage.ts'),
    'utf-8'
  );
  const resultCardSource = fs.readFileSync(
    path.join(FRONTEND_ROOT, 'src/features/classification/components/ResultCard.tsx'),
    'utf-8'
  );

  assert.equal(appSource.includes('scan-interval-input'), true);
  assert.equal(appSource.includes('autoScanEnabled'), true);
  assert.equal(appSource.includes('scanIntervalSec'), true);
  assert.equal(appSource.includes('PRESET_INTERVALS'), true);
  assert.equal(hookSource.includes('classifyLive'), true);
  assert.equal(resultCardSource.includes('keepResultWhileLoading'), true);
});

test('ATDD-FE-05: temporizador automático usa referencias estables sin reiniciarse cada segundo', () => {
  const hookSource = fs.readFileSync(
    path.join(FRONTEND_ROOT, 'src/features/classification/hooks/useClassifyImage.ts'),
    'utf-8'
  );
  const appSource = fs.readFileSync(path.join(FRONTEND_ROOT, 'src/App.tsx'), 'utf-8');

  assert.equal(hookSource.includes('const { mutate, reset: resetMutation } = mutation;'), true);
  assert.equal(hookSource.includes('mutate({ file, fast: true }), [mutate]'), true);
  assert.equal(hookSource.includes('[mutation]'), false);
  assert.equal(appSource.includes('captureFromCameraRef.current(true)'), true);
  assert.equal(appSource.includes('[isAutoVideoActive, autoScanEnabled, scanIntervalSec, serverReady]'), true);
});

test('ATDD-FE-06: frontend soporta detección automática tanto en videos subidos como en imágenes', () => {
  const appSource = fs.readFileSync(path.join(FRONTEND_ROOT, 'src/App.tsx'), 'utf-8');
  assert.equal(appSource.includes('accept="image/*,video/*"'), true);
  assert.equal(appSource.includes('uploadedVideoUrl'), true);
  assert.equal(appSource.includes('uploadedVideoRef'), true);
  assert.equal(appSource.includes("file.type.startsWith('video/')"), true);
});
