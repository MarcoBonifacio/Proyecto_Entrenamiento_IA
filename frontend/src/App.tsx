import { useState, useEffect, useCallback, useRef } from 'react';
import { ResultCard } from './features/classification/components/ResultCard';
import { useClassifyImage } from './features/classification/hooks/useClassifyImage';
import { apiClient } from './services/apiConfig';
import {
  Leaf,
  Upload,
  Camera,
  RotateCcw,
  X,
  SwitchCamera,
  Loader2,
  CheckCircle2,
  Scan,
  Timer,
  Play,
  Pause,
  Activity,
} from 'lucide-react';

const MIN_SCAN_INTERVAL_SEC = 1;
const MAX_SCAN_INTERVAL_SEC = 120;
const DEFAULT_SCAN_INTERVAL_SEC = 5;
const PRESET_INTERVALS = [3, 5, 10, 15];

const clampScanInterval = (raw: string | number, fallback = DEFAULT_SCAN_INTERVAL_SEC): number => {
  if (typeof raw === 'string' && raw.trim() === '') return fallback;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return fallback;
  const n = Math.round(parsed);
  if (n < MIN_SCAN_INTERVAL_SEC) return MIN_SCAN_INTERVAL_SEC;
  return Math.min(n, MAX_SCAN_INTERVAL_SEC);
};

export default function App() {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [uploadedVideoUrl, setUploadedVideoUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  // Estado de disponibilidad del motor IA en el backend
  const [serverReady, setServerReady] = useState(false);

  // Estados para cámara en vivo, video subido y modo automático comercial
  const [isCameraOpen, setIsCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [autoScanEnabled, setAutoScanEnabled] = useState(true);
  const [scanIntervalSec, setScanIntervalSec] = useState<number>(DEFAULT_SCAN_INTERVAL_SEC);
  const [intervalInput, setIntervalInput] = useState<string>(String(DEFAULT_SCAN_INTERVAL_SEC));
  const [countdownSec, setCountdownSec] = useState<number>(DEFAULT_SCAN_INTERVAL_SEC);
  const [scanCount, setScanCount] = useState<number>(0);
  const [lastScanTime, setLastScanTime] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const uploadedVideoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const {
    classify,
    classifyLive,
    result,
    isLoading,
    isError,
    progress,
    statusMessage,
    reset,
  } = useClassifyImage();

  const isLoadingRef = useRef(isLoading);
  const serverReadyRef = useRef(serverReady);
  const remainingRef = useRef(scanIntervalSec);

  useEffect(() => {
    isLoadingRef.current = isLoading;
  }, [isLoading]);

  useEffect(() => {
    serverReadyRef.current = serverReady;
  }, [serverReady]);

  // Verificar /health al abrir la aplicación hasta que los pesos estén cargados
  useEffect(() => {
    let active = true;
    let timer: number;

    const checkServer = async () => {
      try {
        const res = await apiClient.get('/health', { timeout: 3000 });
        if (active && res.data?.status === 'ok') {
          setServerReady(true);
          return;
        }
      } catch {
        // El servidor aún está cargando los pesos en memoria
      }
      if (active) {
        timer = window.setTimeout(checkServer, 1500);
      }
    };

    checkServer();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, []);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setIsCameraOpen(false);
  }, []);

  const startCamera = useCallback(
    async (targetFacingMode: 'environment' | 'user' = facingMode) => {
      setCameraError(null);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setCameraError(
          'Tu navegador bloqueó la cámara. Asegúrate de abrir la página por HTTPS o localhost.'
        );
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: targetFacingMode },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        });

        streamRef.current = stream;
        setUploadedVideoUrl((prevUrl) => {
          if (prevUrl) URL.revokeObjectURL(prevUrl);
          return null;
        });
        setPreviewUrl((prevUrl) => {
          if (prevUrl) URL.revokeObjectURL(prevUrl);
          return null;
        });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => {});
        }
        setIsCameraOpen(true);
      } catch {
        setCameraError(
          'No se pudo acceder a la cámara. Revisa los permisos del navegador o cierra otras apps que la estén usando.'
        );
        setIsCameraOpen(false);
      }
    },
    [facingMode]
  );

  useEffect(() => {
    if (isCameraOpen && videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => {});
    }
  }, [isCameraOpen]);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const processFile = useCallback(
    (file: File) => {
      if (file.type.startsWith('video/')) {
        stopCamera();
        setPreviewUrl((prevUrl) => {
          if (prevUrl) URL.revokeObjectURL(prevUrl);
          return null;
        });
        setUploadedVideoUrl((prevUrl) => {
          if (prevUrl) URL.revokeObjectURL(prevUrl);
          return URL.createObjectURL(file);
        });
        setScanCount(0);
        setLastScanTime(null);
        return;
      }

      if (!file.type.startsWith('image/')) return;
      stopCamera();
      setUploadedVideoUrl((prevUrl) => {
        if (prevUrl) URL.revokeObjectURL(prevUrl);
        return null;
      });
      setPreviewUrl((prevUrl) => {
        if (prevUrl) URL.revokeObjectURL(prevUrl);
        return URL.createObjectURL(file);
      });
      classify(file);
    },
    [classify, stopCamera]
  );

  // Captura fotograma desde cámara en vivo (68% central) o video subido (80% central)
  const captureFromCamera = useCallback(
    (liveMode: boolean): boolean => {
      const isCameraSource = Boolean(videoRef.current);
      const video = videoRef.current || uploadedVideoRef.current;
      if (!video || video.readyState < 2 || video.videoWidth === 0) return false;

      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;

      // Recorte cuadrado centrado para que el residuo llene el encuadre sin ruido periférico
      const cropRatio = isCameraSource ? 0.68 : 0.8;
      const cropSize = Math.floor(Math.min(vw, vh) * cropRatio);
      const sx = Math.floor((vw - cropSize) / 2);
      const sy = Math.floor((vh - cropSize) / 2);

      const canvas = document.createElement('canvas');
      canvas.width = 448;
      canvas.height = 448;

      const ctx = canvas.getContext('2d');
      if (!ctx) return false;

      // Ligero aumento de contraste (1.08) para resaltar bordes de botellas transparentes y plástico blanco
      ctx.filter = 'contrast(1.08) saturate(1.05)';
      ctx.drawImage(video, sx, sy, cropSize, cropSize, 0, 0, 448, 448);

      canvas.toBlob(
        (blob) => {
          if (!blob) return;
          const file = new File([blob], `captura-${Date.now()}.jpg`, {
            type: 'image/jpeg',
          });
          if (liveMode) {
            classifyLive(file);
            setScanCount((c) => c + 1);
            setLastScanTime(new Date().toLocaleTimeString('es-PE', { hour12: false }));
          } else {
            processFile(file);
          }
        },
        'image/jpeg',
        0.95
      );
      return true;
    },
    [classifyLive, processFile]
  );

  const captureFromCameraRef = useRef(captureFromCamera);
  useEffect(() => {
    captureFromCameraRef.current = captureFromCamera;
  }, [captureFromCamera]);

  const handleManualCameraCapture = () => {
    captureFromCameraRef.current(true);
    remainingRef.current = scanIntervalSec;
    setCountdownSec(scanIntervalSec);
  };

  const handleIntervalInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const val = e.target.value;
    setIntervalInput(val);
    const parsed = Number(val);
    if (val.trim() !== '' && Number.isFinite(parsed) && parsed >= MIN_SCAN_INTERVAL_SEC) {
      setScanIntervalSec(clampScanInterval(val, scanIntervalSec));
    }
  };

  const handleIntervalInputBlur = () => {
    const normalized = clampScanInterval(intervalInput, scanIntervalSec);
    setScanIntervalSec(normalized);
    setIntervalInput(String(normalized));
  };

  const handleSelectPreset = (seconds: number) => {
    setScanIntervalSec(seconds);
    setIntervalInput(String(seconds));
  };

  const isAutoVideoActive = isCameraOpen || Boolean(uploadedVideoUrl);

  useEffect(() => {
    if (!isAutoVideoActive || !autoScanEnabled || !serverReady) {
      setCountdownSec(scanIntervalSec);
      return;
    }

    remainingRef.current = scanIntervalSec;
    setCountdownSec(scanIntervalSec);

    const id = window.setInterval(() => {
      if (isLoadingRef.current || !serverReadyRef.current) return;
      remainingRef.current -= 1;
      if (remainingRef.current <= 0) {
        const captured = captureFromCameraRef.current(true);
        if (captured) {
          remainingRef.current = scanIntervalSec;
          setCountdownSec(scanIntervalSec);
        } else {
          remainingRef.current = 1;
          setCountdownSec(1);
        }
      } else {
        setCountdownSec(remainingRef.current);
      }
    }, 1000);

    return () => window.clearInterval(id);
  }, [isAutoVideoActive, autoScanEnabled, scanIntervalSec, serverReady]);

  const handleSwitchCamera = () => {
    const nextMode = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(nextMode);
    startCamera(nextMode);
  };

  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      if (!serverReady) return;
      const items = e.clipboardData?.items;
      if (!items) return;

      for (let i = 0; i < items.length; i++) {
        if (items[i].type.startsWith('image/')) {
          const file = items[i].getAsFile();
          if (file) {
            e.preventDefault();
            processFile(file);
            break;
          }
        }
      }
    };

    window.addEventListener('paste', handlePaste);
    return () => window.removeEventListener('paste', handlePaste);
  }, [processFile, serverReady]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0]);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (!serverReady) return;
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  const handleClear = () => {
    stopCamera();
    setCameraError(null);
    setScanCount(0);
    setLastScanTime(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (uploadedVideoUrl) URL.revokeObjectURL(uploadedVideoUrl);
    setPreviewUrl(null);
    setUploadedVideoUrl(null);
    reset();
  };

  useEffect(() => {
    return () => {
      if (uploadedVideoUrl) URL.revokeObjectURL(uploadedVideoUrl);
    };
  }, [uploadedVideoUrl]);

  return (
    <main
      className="relative min-h-screen p-4 md:p-8 flex flex-col items-center justify-center bg-cover bg-center bg-no-repeat"
      style={{
        backgroundImage: "url('/bg-eco.jpg')",
      }}
    >
      <div className="absolute inset-0 bg-[#0A3323]/15 pointer-events-none" />

      <div className="relative z-10 max-w-5xl w-full bg-white/40 backdrop-blur-xl rounded-3xl p-6 md:p-8 border border-white/65 shadow-2xl">
        {/* Encabezado Superior Integrado */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-6 mb-6 border-b border-white/50">
          <div className="flex items-center gap-2.5">
            <div className="bg-[#0A3323] p-2 rounded-xl text-[#F7F4D5] shadow-sm">
              <Leaf className="w-6 h-6" />
            </div>
            <div>
              <h1 className="text-2xl md:text-3xl font-extrabold text-[#0A3323] tracking-tight leading-none">
                EcoClasifica
              </h1>
              <p className="text-xs md:text-sm text-[#0A3323]/80 mt-1">
                Visión Artificial y Transfer Learning (ResNet-50) para clasificación de residuos
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2 self-start sm:self-auto">
            <span
              className={`text-xs font-semibold flex items-center gap-1.5 px-3 py-1.5 rounded-xl border ${
                serverReady
                  ? 'bg-emerald-500/15 text-[#0A3323] border-emerald-600/30'
                  : 'bg-amber-500/20 text-amber-950 border-amber-600/30'
              }`}
            >
              {serverReady ? (
                <>
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700" /> Motor IA listo
                </>
              ) : (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-700" /> Cargando modelo...
                </>
              )}
            </span>

            {(previewUrl || uploadedVideoUrl || isCameraOpen) && (
              <button
                onClick={handleClear}
                className="text-xs font-semibold flex items-center gap-1.5 text-[#0A3323] bg-white/60 hover:bg-white/85 px-3 py-1.5 rounded-xl border border-white/70 transition-all cursor-pointer shadow-2xs"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Nueva consulta
              </button>
            )}
          </div>
        </div>

        {/* Cuerpo Interior: Dos Columnas dentro del mismo cuadro */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-stretch">
          {/* Columna Izquierda: Carga y Vista Previa */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            className={`bg-white/45 backdrop-blur-md rounded-2xl p-5 border transition-all flex flex-col justify-between ${
              isDragging
                ? 'border-[#0A3323] ring-2 ring-[#0A3323]/30 bg-white/65'
                : 'border-white/60'
            }`}
          >
            <div>
              <h2 className="text-lg font-bold text-[#0A3323] mb-4">
                Sube imagen/video o activa la cámara
              </h2>

              <div className="grid grid-cols-2 gap-3 mb-4">
                <label className={!serverReady ? 'pointer-events-none opacity-55' : ''}>
                  <input
                    type="file"
                    accept="image/*,video/*"
                    disabled={!serverReady}
                    onChange={handleFileChange}
                    className="hidden"
                  />
                  <span className="w-full flex items-center justify-center gap-2 bg-[#0A3323] text-white py-3 px-4 rounded-xl font-semibold text-sm cursor-pointer hover:bg-[#072519] transition-all shadow-sm">
                    <Upload className="w-4 h-4" /> Subir Imagen / Video
                  </span>
                </label>

                <button
                  type="button"
                  disabled={!serverReady}
                  onClick={() => (isCameraOpen ? stopCamera() : startCamera())}
                  className="w-full flex items-center justify-center gap-2 bg-white/75 text-[#0A3323] border border-white/80 py-3 px-4 rounded-xl font-semibold text-sm cursor-pointer hover:bg-white transition-all shadow-2xs disabled:opacity-55 disabled:cursor-not-allowed"
                >
                  {isCameraOpen ? (
                    <>
                      <X className="w-4 h-4" /> Cerrar Cámara
                    </>
                  ) : (
                    <>
                      <Camera className="w-4 h-4" /> Usar Cámara
                    </>
                  )}
                </button>
              </div>

              {cameraError && (
                <p className="text-xs text-red-700 bg-red-100/80 border border-red-300 rounded-xl p-2.5 mb-3">
                  {cameraError}
                </p>
              )}

              {/* Panel de Configuración de Detección Automática (Modo Comercial) */}
              <div className="mb-3 rounded-xl border border-white/70 bg-white/55 p-3 shadow-2xs space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-[#0A3323]">
                    <Timer className="w-4 h-4 text-[#0A3323]" />
                    <span>Detección automática (Modo comercial)</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setAutoScanEnabled((prev) => !prev)}
                    className={`text-[11px] font-bold px-2.5 py-1 rounded-full border transition-all cursor-pointer ${
                      autoScanEnabled
                        ? 'bg-emerald-600 text-white border-emerald-700'
                        : 'bg-amber-100 text-amber-950 border-amber-300'
                    }`}
                  >
                    {autoScanEnabled ? 'Activo' : 'Pausado'}
                  </button>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <label htmlFor="scan-interval-input" className="text-xs font-semibold text-[#0A3323]/85">
                      Cada (seg):
                    </label>
                    <input
                      id="scan-interval-input"
                      type="number"
                      min={MIN_SCAN_INTERVAL_SEC}
                      max={MAX_SCAN_INTERVAL_SEC}
                      step={1}
                      value={intervalInput}
                      onChange={handleIntervalInputChange}
                      onBlur={handleIntervalInputBlur}
                      className="w-16 rounded-lg border border-[#0A3323]/25 bg-white/90 px-2 py-1 text-xs font-bold text-[#0A3323] focus:outline-none focus:ring-2 focus:ring-[#0A3323]/40"
                    />
                  </div>

                  <div className="flex items-center gap-1">
                    {PRESET_INTERVALS.map((sec) => (
                      <button
                        key={sec}
                        type="button"
                        onClick={() => handleSelectPreset(sec)}
                        className={`px-2 py-1 text-[11px] font-bold rounded-lg border transition-all cursor-pointer ${
                          scanIntervalSec === sec
                            ? 'bg-[#0A3323] text-white border-[#0A3323]'
                            : 'bg-white/75 text-[#0A3323] border-white hover:bg-white'
                        }`}
                      >
                        {sec}s
                      </button>
                    ))}
                  </div>
                </div>

                <p className="text-[11px] text-[#0A3323]/75 leading-snug">
                  Procesa automáticamente el objeto enfocado cada {scanIntervalSec} s sin pulsar botones.
                </p>
              </div>
            </div>

            {/* Área de cámara en vivo, video subido, vista previa o placeholder */}
            <div className="flex-1 min-h-[240px] rounded-xl border border-white/60 bg-white/30 flex items-center justify-center p-3 overflow-hidden">
              {isAutoVideoActive ? (
                <div className="relative w-full h-full flex flex-col items-center justify-center gap-3">
                  {/* Contenedor de video con HUD comercial compartido (cámara en vivo o video subido) */}
                  <div className="relative w-full max-h-64 rounded-lg overflow-hidden shadow-sm bg-black flex items-center justify-center">
                    {isCameraOpen ? (
                      <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className="w-full max-h-64 object-cover"
                      />
                    ) : (
                      <video
                        ref={uploadedVideoRef}
                        src={uploadedVideoUrl ?? undefined}
                        controls
                        autoPlay
                        loop
                        muted
                        playsInline
                        onLoadedData={() => {
                          if (autoScanEnabled && serverReady && !isLoadingRef.current) {
                            captureFromCameraRef.current(true);
                            remainingRef.current = scanIntervalSec;
                            setCountdownSec(scanIntervalSec);
                          }
                        }}
                        className="w-full max-h-64 object-contain bg-black"
                      />
                    )}

                    {/* HUD superior sobre video */}
                    <div className="absolute top-2 inset-x-2 flex items-center justify-between gap-2 pointer-events-none z-10">
                      <span
                        className={`text-[10px] font-bold px-2.5 py-1 rounded-full flex items-center gap-1.5 backdrop-blur-md border ${
                          autoScanEnabled
                            ? 'bg-[#0A3323]/85 text-[#d9f99d] border-emerald-400/40'
                            : 'bg-amber-950/80 text-amber-200 border-amber-400/40'
                        }`}
                      >
                        <span
                          className={`w-2 h-2 rounded-full ${
                            autoScanEnabled ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                          }`}
                        />
                        {autoScanEnabled
                          ? `${isCameraOpen ? 'AUTO' : 'VIDEO AUTO'} · cada ${scanIntervalSec}s`
                          : 'PAUSADO'}
                      </span>

                      <span className="text-[10px] font-bold px-2.5 py-1 rounded-full bg-[#0A3323]/85 text-[#F7F4D5] border border-white/20 backdrop-blur-md flex items-center gap-1">
                        {isLoading ? (
                          <>
                            <Loader2 className="w-3 h-3 animate-spin" /> Analizando...
                          </>
                        ) : autoScanEnabled ? (
                          `Siguiente en ${countdownSec}s`
                        ) : (
                          'Manual'
                        )}
                      </span>
                    </div>

                    {/* Visor guía centrado (cámara) o haz de escaneo (video/cámara) */}
                    {isCameraOpen ? (
                      <div className="absolute inset-0 pointer-events-none flex flex-col items-center justify-center">
                        <div className="relative w-44 h-44 border-2 border-dashed border-[#d9f99d] rounded-2xl shadow-[0_0_0_9999px_rgba(10,51,35,0.35)] flex items-end justify-center pb-2 overflow-hidden">
                          {isLoading && (
                            <div className="absolute inset-x-0 h-12 pointer-events-none animate-scan-beam flex flex-col justify-end">
                              <div className="w-full h-10 bg-gradient-to-t from-[#839958]/45 via-[#839958]/15 to-transparent blur-[2px]" />
                              <div className="w-full h-[2px] bg-gradient-to-r from-transparent via-[#d9f99d] to-transparent shadow-[0_0_14px_3px_rgba(131,153,88,0.9)]" />
                            </div>
                          )}
                          <span className="relative z-10 text-[10px] font-semibold bg-[#0A3323]/85 text-[#F7F4D5] px-2 py-0.5 rounded-full flex items-center gap-1">
                            <Scan className="w-3 h-3" /> Centra el residuo aquí
                          </span>
                        </div>
                      </div>
                    ) : (
                      isLoading && (
                        <div className="absolute inset-x-3 h-12 pointer-events-none animate-scan-beam flex flex-col justify-end z-10">
                          <div className="w-full h-10 bg-gradient-to-t from-[#839958]/45 via-[#839958]/15 to-transparent blur-[2px]" />
                          <div className="w-full h-[2px] bg-gradient-to-r from-transparent via-[#d9f99d] to-transparent shadow-[0_0_14px_3px_rgba(131,153,88,0.9)]" />
                        </div>
                      )
                    )}
                  </div>

                  {scanCount > 0 && (
                    <div className="w-full flex items-center justify-between text-[11px] font-semibold text-[#0A3323] bg-white/65 border border-white/80 rounded-xl px-3 py-1.5">
                      <span className="flex items-center gap-1.5">
                        <Activity className="w-3.5 h-3.5 text-emerald-700" />
                        Escaneos: <span className="font-bold">{scanCount}</span>
                      </span>
                      {lastScanTime && (
                        <span className="text-[#0A3323]/75">
                          Último: <span className="font-bold">{lastScanTime}</span>
                        </span>
                      )}
                    </div>
                  )}

                  <div className="flex items-center gap-2 w-full">
                    <button
                      type="button"
                      onClick={() => setAutoScanEnabled((prev) => !prev)}
                      className={`flex items-center justify-center gap-1.5 py-2.5 px-3 rounded-xl font-semibold text-xs cursor-pointer transition-all shadow-2xs border ${
                        autoScanEnabled
                          ? 'bg-amber-100 text-amber-950 border-amber-300 hover:bg-amber-200/80'
                          : 'bg-emerald-600 text-white border-emerald-700 hover:bg-emerald-700'
                      }`}
                    >
                      {autoScanEnabled ? (
                        <>
                          <Pause className="w-3.5 h-3.5" /> Pausar Auto
                        </>
                      ) : (
                        <>
                          <Play className="w-3.5 h-3.5" /> Activar Auto
                        </>
                      )}
                    </button>

                    <button
                      type="button"
                      onClick={handleManualCameraCapture}
                      disabled={isLoading}
                      className="flex-1 flex items-center justify-center gap-2 bg-[#0A3323] text-white py-2.5 px-4 rounded-xl font-semibold text-sm cursor-pointer hover:bg-[#072519] transition-all shadow-sm disabled:opacity-55 disabled:cursor-not-allowed"
                    >
                      <Camera className="w-4 h-4" />{' '}
                      {isCameraOpen ? 'Escanear ahora' : 'Escanear fotograma ahora'}
                    </button>

                    {isCameraOpen && (
                      <button
                        type="button"
                        onClick={handleSwitchCamera}
                        title="Cambiar cámara"
                        className="p-2.5 bg-white/80 text-[#0A3323] rounded-xl border border-white hover:bg-white cursor-pointer"
                      >
                        <SwitchCamera className="w-4 h-4" />
                      </button>
                    )}
                  </div>
                </div>
              ) : previewUrl ? (
                <div className="relative flex items-center justify-center w-full h-full">
                  <img
                    src={previewUrl}
                    alt="Vista previa del residuo"
                    className={`max-h-60 max-w-full object-contain rounded-lg shadow-sm transition-all duration-300 ${
                      isLoading ? 'brightness-90 scale-[0.99]' : ''
                    }`}
                  />
                  {isLoading && (
                    <div className="absolute inset-x-3 h-14 pointer-events-none animate-scan-beam flex flex-col justify-end">
                      <div className="w-full h-12 bg-gradient-to-t from-[#839958]/40 via-[#839958]/12 to-transparent blur-[2px]" />
                      <div className="w-full h-[2px] bg-gradient-to-r from-transparent via-[#d9f99d] to-transparent shadow-[0_0_16px_3px_rgba(131,153,88,0.9)]" />
                    </div>
                  )}
                </div>
              ) : (
                <div className="text-center text-[#0A3323]/65 space-y-2 p-4">
                  <Camera className="w-10 h-10 mx-auto opacity-50" />
                  <p className="text-sm font-medium">
                    Sube un video/foto, arrastra o pega (
                    <kbd className="px-1.5 py-0.5 text-xs bg-white/70 rounded border border-[#0A3323]/20 font-mono">
                      Ctrl + V
                    </kbd>
                    )
                  </p>
                  <p className="text-xs opacity-75">Soporta JPG, PNG, WEBP y videos MP4, WEBM, MOV</p>
                </div>
              )}
            </div>
          </div>

          {/* Columna Derecha: Progreso, Material y Recomendación */}
          <ResultCard
            result={result}
            isLoading={isLoading}
            isError={isError}
            progress={progress}
            statusMessage={statusMessage}
            keepResultWhileLoading={isAutoVideoActive && autoScanEnabled}
          />
        </div>
      </div>
    </main>
  );
}
