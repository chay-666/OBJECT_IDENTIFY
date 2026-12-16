import React, { useRef, useState, useEffect } from "react";
import {
  Camera,
  Square,
  Play,
  Pause,
  FlipHorizontal,
  Maximize,
  Download,
  AlertCircle,
  Tag,
  RefreshCw,
  Smartphone,
  CheckCircle,
} from "lucide-react";
import { apiService } from "../services/api";

const CLASS_COLORS = [
  "#d4af37", // Metallic Gold
  "#f59e0b", // Radiant Amber
  "#f3cf59", // Bright Gold
  "#fbbf24", // Electric Amber
  "#e5c158", // Warm Champagne
  "#b8962e", // Deep Burnished Gold
  "#d97706", // Burnt Amber
  "#c8beaa", // Sand Beige
  "#ebe5d8", // Almond Beige
  "#f7f4ed", // Warm Cream
];

const CameraDetectionView = () => {
  const videoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const offscreenCanvasRef = useRef(null);
  const containerRef = useRef(null);
  const mobileInputRef = useRef(null);

  const [isStreaming, setIsStreaming] = useState(false);
  const [isPaused, setIsPaused] = useState(false);
  const [fps, setFps] = useState(0);
  const [latency, setLatency] = useState(0);
  const [detections, setDetections] = useState([]);
  const [errorMessage, setErrorMessage] = useState(null);
  const [mirrorView, setMirrorView] = useState(false);
  const [facingMode, setFacingMode] = useState("environment"); // "environment" (rear camera) or "user" (front)
  const [profile, setProfile] = useState("fast");
  const [modelType, setModelType] = useState("proposed-tiny-weather");
  const [weatherMode, setWeatherMode] = useState("auto");
  const [microCount, setMicroCount] = useState(0);
  const [tinyCount, setTinyCount] = useState(0);
  const [smallCount, setSmallCount] = useState(0);
  const [showMobileHelp, setShowMobileHelp] = useState(false);

  // Mobile snap state (fallback)
  const [mobileSnapLoading, setMobileSnapLoading] = useState(false);
  const [mobileSnapResult, setMobileSnapResult] = useState(null);

  const isDetectingRef = useRef(false);
  const activeDetectionsRef = useRef([]);
  const streamRef = useRef(null);
  const animFrameIdRef = useRef(null);
  const lastInferenceTimeRef = useRef(0);
  const fpsCounterRef = useRef({ frames: 0, lastTime: null });

  const startCamera = async (overrideFacingMode) => {
    setErrorMessage(null);
    const targetFacing = overrideFacingMode || facingMode;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const isHttp = window.location.protocol === "http:";
      const isLocalHost = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
      
      if (isHttp && !isLocalHost) {
        setErrorMessage(
          "Mobile browsers block live camera over HTTP on local network (Insecure Context). See the Mobile Camera Guide below for the 1-minute fix, or use the 'Mobile Camera Snap' button."
        );
        setShowMobileHelp(true);
      } else {
        setErrorMessage(
          "Camera API is unavailable on this browser. Please use a modern browser (Chrome, Edge, Safari)."
        );
      }
      setIsStreaming(false);
      return;
    }

    // Try starting camera with graceful constraint fallbacks
    const constraintAttempts = [
      {
        video: {
          facingMode: { ideal: targetFacing },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      },
      {
        video: {
          facingMode: { ideal: targetFacing },
        },
        audio: false,
      },
      {
        video: true,
        audio: false,
      },
    ];

    let stream = null;
    let lastErr = null;
    const sleep = (ms) => new Promise(r => setTimeout(r, ms));

    for (const constraints of constraintAttempts) {
      try {
        stream = await navigator.mediaDevices.getUserMedia(constraints);
        if (stream) break;
      } catch (err) {
        lastErr = err;
        await sleep(300); // Wait 300ms for hardware driver to recover from failed constraint
      }
    }

    if (!stream) {
      console.error("All camera constraints failed:", lastErr);
      if (lastErr?.name === "NotAllowedError" || lastErr?.name === "PermissionDeniedError") {
        setErrorMessage(
          "Camera permission was denied. Tap the tune/lock icon in your browser address bar to allow camera access, then refresh."
        );
      } else if (lastErr?.name === "NotFoundError" || lastErr?.name === "DevicesNotFoundError") {
        setErrorMessage("No camera device found on this device.");
      } else if (lastErr?.name === "NotReadableError" || lastErr?.name === "TrackStartError") {
        setErrorMessage(
          "Camera is currently in use by another application or tab. Please close other programs using the camera and try again."
        );
      } else {
        setErrorMessage(
          `Camera access failed (${lastErr?.name || "Unknown Error"}). Use 'Mobile Camera Snap' below or follow the Mobile Guide.`
        );
        setShowMobileHelp(true);
      }
      setIsStreaming(false);
      return;
    }

    streamRef.current = stream;

    if (videoRef.current) {
      videoRef.current.srcObject = stream;
      setIsStreaming(true);
      setIsPaused(false);
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (animFrameIdRef.current) {
      cancelAnimationFrame(animFrameIdRef.current);
    }
    setIsStreaming(false);
    setIsPaused(false);
    setDetections([]);
    setMicroCount(0);
    setTinyCount(0);
    setSmallCount(0);
    activeDetectionsRef.current = [];
    isDetectingRef.current = false;

    if (overlayCanvasRef.current) {
      const ctx = overlayCanvasRef.current.getContext("2d");
      ctx.clearRect(
        0,
        0,
        overlayCanvasRef.current.width,
        overlayCanvasRef.current.height,
      );
    }
  };

  const switchCameraFacing = async () => {
    const nextFacing = facingMode === "environment" ? "user" : "environment";
    setFacingMode(nextFacing);
    setMirrorView(nextFacing === "user");
    if (isStreaming) {
      stopCamera();
      await startCamera(nextFacing);
    }
  };

  const togglePause = () => {
    if (!videoRef.current) return;
    if (isPaused) {
      videoRef.current.play();
      setIsPaused(false);
    } else {
      videoRef.current.pause();
      setIsPaused(true);
    }
  };

  const captureFrame = () => {
    if (!videoRef.current || !isStreaming) return;
    const canvas = document.createElement("canvas");
    canvas.width = videoRef.current.videoWidth || 640;
    canvas.height = videoRef.current.videoHeight || 480;
    const ctx = canvas.getContext("2d");

    if (mirrorView) {
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);

    const imgB64 = canvas.toDataURL("image/jpeg", 0.9);
    const a = document.createElement("a");
    a.href = imgB64;
    a.download = `capture_${Date.now()}.jpg`;
    a.click();
  };

  const toggleFullscreen = () => {
    if (!containerRef.current) return;
    if (!document.fullscreenElement) {
      containerRef.current
        .requestFullscreen()
        .catch((err) => console.warn(err));
    } else {
      document.exitFullscreen();
    }
  };

  // Mobile direct photo snap handler
  const handleMobilePhotoSelect = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setMobileSnapLoading(true);
    setErrorMessage(null);
    setMobileSnapResult(null);

    try {
      const data = await apiService.detectImage(file, {
        enhancementMode: "auto",
        weatherCondition: weatherMode,
        useTiling: true,
        confThresh: 0.15,
        iouThresh: 0.45,
        profile,
      });
      setMobileSnapResult(data);
    } catch (err) {
      console.error("Mobile photo detection failed:", err);
      setErrorMessage(err.message || "Detection failed on captured photo.");
    } finally {
      setMobileSnapLoading(false);
    }
  };

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);

  useEffect(() => {
    activeDetectionsRef.current = detections;
  }, [detections]);

  // Smooth Canvas Overlay (60 FPS)
  useEffect(() => {
    if (!isStreaming) return;
    let active = true;

    const drawOverlay = () => {
      if (!overlayCanvasRef.current || !videoRef.current) return;

      const video = videoRef.current;
      const canvas = overlayCanvasRef.current;
      const ctx = canvas.getContext("2d");

      if (video.videoWidth > 0 && video.videoHeight > 0) {
        if (
          canvas.width !== video.videoWidth ||
          canvas.height !== video.videoHeight
        ) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        if (activeDetectionsRef.current.length > 0) {
          activeDetectionsRef.current.forEach((det) => {
            let [x1, y1, x2, y2] = det.bbox_xyxy;

            if (mirrorView) {
              const origX1 = x1;
              x1 = canvas.width - x2;
              x2 = canvas.width - origX1;
            }

            const width = x2 - x1;
            const height = y2 - y1;
            const color = CLASS_COLORS[det.class_id % CLASS_COLORS.length];

            // Bounding box
            ctx.save();
            ctx.strokeStyle = color;
            ctx.lineWidth = 2.5;
            ctx.fillStyle = color + "15";
            ctx.beginPath();
            ctx.rect(x1, y1, width, height);
            ctx.fill();
            ctx.stroke();

            // Label tag with micro/tiny indicator
            const sizeTag = det.size_category === "micro" ? " [<16px]" : det.size_category === "tiny" ? " [TINY]" : "";
            const labelText = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%${sizeTag}`;
            ctx.font = "700 12px Inter, sans-serif";
            const textMetrics = ctx.measureText(labelText);
            const tagHeight = 20;
            const tagWidth = textMetrics.width + 10;
            const tagY = y1 >= tagHeight + 4 ? y1 - tagHeight - 2 : y1 + 2;

            ctx.fillStyle = "rgba(9, 9, 12, 0.92)";
            ctx.fillRect(x1, tagY, tagWidth, tagHeight);

            ctx.strokeStyle = color;
            ctx.lineWidth = 1;
            ctx.strokeRect(x1, tagY, tagWidth, tagHeight);

            ctx.fillStyle = "#f7f4ed";
            ctx.fillText(labelText, x1 + 5, tagY + 14);

            ctx.restore();
          });
        }
      }

      const now = performance.now();
      if (fpsCounterRef.current.lastTime == null) {
        fpsCounterRef.current.lastTime = now;
      }
      fpsCounterRef.current.frames++;
      if (now - fpsCounterRef.current.lastTime >= 1000) {
        setFps(
          Math.round(
            (fpsCounterRef.current.frames * 1000) /
              (now - fpsCounterRef.current.lastTime),
          ),
        );
        fpsCounterRef.current.frames = 0;
        fpsCounterRef.current.lastTime = now;
      }
    };

    const renderLoop = () => {
      if (!active) return;
      drawOverlay();
      animFrameIdRef.current = requestAnimationFrame(renderLoop);
    };
    animFrameIdRef.current = requestAnimationFrame(renderLoop);
    return () => {
      active = false;
      if (animFrameIdRef.current) cancelAnimationFrame(animFrameIdRef.current);
    };
  }, [isStreaming, mirrorView]);

  // Inference Loop (12 FPS)
  useEffect(() => {
    if (!isStreaming || isPaused) return;

    let isSubscribed = true;
    const intervalMs = 1000 / 12;

    const performInference = async () => {
      if (!isSubscribed || isDetectingRef.current || !videoRef.current) return;

      const now = performance.now();
      if (now - lastInferenceTimeRef.current < intervalMs) return;

      const video = videoRef.current;
      if (video.readyState < 2 || video.videoWidth === 0) return;

      isDetectingRef.current = true;
      lastInferenceTimeRef.current = now;

      try {
        if (!offscreenCanvasRef.current) {
          offscreenCanvasRef.current = document.createElement("canvas");
        }
        const canvas = offscreenCanvasRef.current;
        const targetW = 640;
        const targetH = Math.round(
          (targetW / video.videoWidth) * video.videoHeight,
        );
        canvas.width = targetW;
        canvas.height = targetH;

        const ctx = canvas.getContext("2d");
        ctx.drawImage(video, 0, 0, targetW, targetH);

        const b64 = canvas.toDataURL("image/jpeg", 0.6);
        const tStart = performance.now();
        const enableTinyTiling = profile === "micro_object" || profile === "tiny_object";

        const data = await apiService.detectFrame(b64, {
          enhancementMode: "auto",
          weatherCondition: weatherMode,
          useTiling: enableTinyTiling,
          confThresh: enableTinyTiling ? 0.09 : 0.15,
          returnAnnotated: false,
          profile,
          modelType,
        });

        if (isSubscribed && data && data.detections) {
          if (data.size_counts) {
            setMicroCount(data.size_counts.micro || 0);
            setTinyCount(data.size_counts.tiny || 0);
            setSmallCount(data.size_counts.small || 0);
          }
          const scaleX = video.videoWidth / targetW;
          const scaleY = video.videoHeight / targetH;

          const scaledDetections = data.detections.map((d) => ({
            ...d,
            bbox_xyxy: [
              d.bbox_xyxy[0] * scaleX,
              d.bbox_xyxy[1] * scaleY,
              d.bbox_xyxy[2] * scaleX,
              d.bbox_xyxy[3] * scaleY,
            ],
          }));

          setDetections(scaledDetections);
          setLatency(Math.round(performance.now() - tStart));
        }
      } catch {
        lastInferenceTimeRef.current = performance.now() + 1500;
      } finally {
        isDetectingRef.current = false;
      }
    };

    const intervalTimer = setInterval(performInference, 80);

    return () => {
      isSubscribed = false;
      clearInterval(intervalTimer);
    };
  }, [isStreaming, isPaused, modelType, weatherMode, profile]);

  const uniqueDetectionsMap = new Map();
  detections.forEach((d) => {
    if (!uniqueDetectionsMap.has(d.class_name)) {
      uniqueDetectionsMap.set(d.class_name, {
        ...d,
        count: 1,
        maxConfidence: d.confidence,
      });
    } else {
      const existing = uniqueDetectionsMap.get(d.class_name);
      existing.count += 1;
      if (d.confidence > existing.maxConfidence) {
        existing.maxConfidence = d.confidence;
        existing.confidence = d.confidence;
      }
    }
  });
  const uniqueObjects = Array.from(uniqueDetectionsMap.values());

  return (
    <div
      style={{
        maxWidth: "1000px",
        margin: "0 auto",
        padding: "0 16px",
        display: "flex",
        flexDirection: "column",
        gap: "16px",
      }}
    >
      {/* Hidden File Input for Native Mobile Camera Snapping */}
      <input
        ref={mobileInputRef}
        type="file"
        accept="image/*"
        capture="environment"
        style={{ display: "none" }}
        onChange={handleMobilePhotoSelect}
      />

      {/* Error Alert */}
      {errorMessage && (
        <div
          style={{
            backgroundColor: "rgba(239, 68, 68, 0.1)",
            border: "1px solid rgba(239, 68, 68, 0.2)",
            padding: "14px 18px",
            borderRadius: "10px",
            color: "#dc2626",
            fontSize: "0.88rem",
            display: "flex",
            flexDirection: "column",
            gap: "8px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "8px", fontWeight: "600" }}>
            <AlertCircle size={20} />
            <span>{errorMessage}</span>
          </div>
        </div>
      )}

      {/* Mobile Browser Help Card (Collapsible) */}
      {showMobileHelp && (
        <div
          className="card"
          style={{
            padding: "16px 20px",
            backgroundColor: "var(--black-card)",
            border: "1px solid var(--gold-border)",
            borderRadius: "10px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "10px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <Smartphone size={20} color="var(--gold-primary)" />
              <h4 style={{ margin: 0, fontSize: "0.95rem", color: "var(--beige-primary)", fontWeight: "700" }}>
                How to Enable Live Mobile Camera over Wi-Fi
              </h4>
            </div>
            <button
              onClick={() => setShowMobileHelp(false)}
              style={{ background: "none", border: "none", color: "var(--beige-sand)", cursor: "pointer", fontSize: "0.8rem" }}
            >
              Dismiss
            </button>
          </div>
          <p style={{ fontSize: "0.82rem", color: "var(--beige-almond)", lineHeight: "1.5", margin: "0 0 10px 0" }}>
            Modern mobile browsers (Chrome/Edge/Brave) restrict WebRTC live streaming on HTTP local network IP addresses. Here are two instant solutions:
          </p>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "12px" }}>
            <div style={{ padding: "12px", backgroundColor: "var(--black-surface)", borderRadius: "8px", border: "1px solid var(--gold-border)" }}>
              <div style={{ fontWeight: "700", fontSize: "0.85rem", color: "var(--gold-bright)", marginBottom: "6px" }}>
                Option 1: Instant Camera Snap (Zero Setup)
              </div>
              <p style={{ fontSize: "0.78rem", color: "var(--beige-sand)", margin: "0 0 8px 0" }}>
                Use your phone's native camera to snap a photo and run AI object identification immediately.
              </p>
              <button
                onClick={() => mobileInputRef.current?.click()}
                className="btn btn-primary"
                style={{ width: "100%", padding: "6px 12px", fontSize: "0.8rem" }}
              >
                <Camera size={14} /> Open Phone Camera Snap
              </button>
            </div>
            <div style={{ padding: "12px", backgroundColor: "var(--black-surface)", borderRadius: "8px", border: "1px solid var(--beige-border)" }}>
              <div style={{ fontWeight: "700", fontSize: "0.85rem", color: "var(--amber-bright)", marginBottom: "6px" }}>
                Option 2: Enable Live Streaming in Chrome (30 Seconds)
              </div>
              <ol style={{ fontSize: "0.76rem", color: "var(--beige-almond)", margin: 0, paddingLeft: "16px", lineHeight: "1.4" }}>
                <li>On mobile Chrome, open: <code>chrome://flags</code></li>
                <li>Search for: <strong>Insecure origins treated as secure</strong></li>
                <li>Add your PC's URL: <code>{window.location.origin}</code></li>
                <li>Set dropdown to <strong>Enabled</strong> and tap <strong>Relaunch</strong>.</li>
              </ol>
            </div>
          </div>
        </div>
      )}

      {/* Main Viewport Frame */}
      <div
        ref={containerRef}
        className="card"
        style={{
          position: "relative",
          padding: "12px",
          overflow: "hidden",
          backgroundColor: "var(--black-card)",
          border: "1px solid var(--gold-border)",
          boxShadow: "0 16px 48px rgba(0, 0, 0, 0.7), 0 0 24px rgba(212, 175, 55, 0.08)",
          minHeight: "440px",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        {/* Profile & Weather Selectors */}
        <div
          style={{
            display: "flex",
            gap: "8px",
            marginBottom: "8px",
            width: "100%",
            justifyContent: "center",
            flexWrap: "wrap",
            zIndex: 10,
          }}
        >
          <select
            value={modelType}
            onChange={(e) => setModelType(e.target.value)}
            className="form-select"
            style={{
              padding: "5px 10px",
              borderRadius: "6px",
              border: "1px solid var(--gold-border)",
              background: "var(--black-surface)",
              fontSize: "0.78rem",
              fontWeight: "700",
              color: "var(--gold-bright)",
            }}
          >
            <option value="proposed-tiny-weather">🌟 Proposed Tiny-Weather</option>
            <option value="yolov8-ste">⚡ YOLOv8-STE</option>
            <option value="ia-yolo">🔬 IA-YOLO</option>
          </select>
          <select
            value={profile}
            onChange={(e) => setProfile(e.target.value)}
            className="form-select"
            style={{
              padding: "5px 10px",
              borderRadius: "6px",
              border: "1px solid var(--beige-border)",
              background: "var(--black-surface)",
              fontSize: "0.78rem",
              fontWeight: "600",
              color: "var(--beige-primary)",
            }}
          >
            <option value="fast">⚡ Fast (Real-Time)</option>
            <option value="micro_object">🔬 Micro Object (&lt;16px)</option>
            <option value="tiny_object">🔬 Tiny Object</option>
            <option value="balanced">⚖️ Balanced</option>
            <option value="max_recall">🎯 Max Recall</option>
            <option value="auto">🤖 Auto</option>
          </select>
          <select
            value={weatherMode}
            onChange={(e) => setWeatherMode(e.target.value)}
            className="form-select"
            style={{
              padding: "5px 10px",
              borderRadius: "6px",
              border: "1px solid var(--beige-border)",
              background: "var(--black-surface)",
              fontSize: "0.78rem",
              fontWeight: "600",
              color: "var(--beige-primary)",
            }}
          >
            <option value="auto">Auto Weather</option>
            <option value="normal">Normal / Clear</option>
            <option value="rain">Rain</option>
            <option value="fog">Fog</option>
            <option value="haze">Haze</option>
            <option value="sand">Sandstorm / Dust</option>
            <option value="snow">Snow</option>
            <option value="night">Night</option>
            <option value="low_light">Low Light</option>
            <option value="mixed">Mixed / Unseen Weather</option>
          </select>

          <button
            onClick={() => setShowMobileHelp(!showMobileHelp)}
            style={{
              padding: "4px 8px",
              borderRadius: "6px",
              border: "1px solid rgba(212, 175, 55, 0.4)",
              background: "rgba(212, 175, 55, 0.1)",
              color: "#9a7b1c",
              fontSize: "0.75rem",
              fontWeight: "600",
              cursor: "pointer",
              display: "flex",
              alignItems: "center",
              gap: "4px",
            }}
          >
            <Smartphone size={13} /> Mobile Guide
          </button>
        </div>

        <video
          ref={videoRef}
          style={{
            width: "100%",
            height: "auto",
            maxHeight: "600px",
            display: isStreaming ? "block" : "none",
            transform: mirrorView ? "scaleX(-1)" : "none",
            objectFit: "contain",
            borderRadius: "8px",
            boxShadow: "0 4px 20px rgba(0,0,0,0.08)",
          }}
          playsInline
          muted
          autoPlay
        />

        <canvas
          ref={overlayCanvasRef}
          style={{
            position: "absolute",
            top: "12px",
            left: "12px",
            width: "calc(100% - 24px)",
            height: "calc(100% - 24px)",
            pointerEvents: "none",
            display: isStreaming ? "block" : "none",
            borderRadius: "8px",
          }}
        />

        {/* Live Status Overlay */}
        {isStreaming && (
          <div
            style={{
              position: "absolute",
              top: "20px",
              left: "20px",
              backgroundColor: "rgba(18, 18, 20, 0.85)",
              backdropFilter: "blur(8px)",
              border: "1px solid rgba(255, 255, 255, 0.15)",
              borderRadius: "20px",
              padding: "4px 12px",
              display: "flex",
              alignItems: "center",
              gap: "8px",
              fontSize: "0.75rem",
              color: "var(--beige-primary)",
            }}
          >
            <span
              style={{
                width: "6px",
                height: "6px",
                borderRadius: "50%",
                backgroundColor: "#22c55e",
                display: "inline-block",
              }}
            />
            <span>LIVE</span>
            <span style={{ color: "rgba(255,255,255,0.4)" }}>•</span>
            <span>{facingMode === "environment" ? "Back Cam" : "Front Cam"}</span>
            <span style={{ color: "rgba(255,255,255,0.4)" }}>•</span>
            <span>{fps} FPS</span>
            <span style={{ color: "rgba(255,255,255,0.4)" }}>•</span>
            <span>{latency} ms</span>
            <span style={{ color: "rgba(255,255,255,0.4)" }}>•</span>
            {microCount > 0 && (
              <>
                <span style={{ color: "var(--amber-bright)", fontWeight: "700" }}>&lt;16px: {microCount}</span>
                <span style={{ color: "rgba(255,255,255,0.4)" }}>•</span>
              </>
            )}
            <span style={{ color: "var(--gold-bright)" }}>Tiny: {tinyCount}</span>
            <span style={{ color: "rgba(255,255,255,0.4)" }}>•</span>
            <span style={{ color: "var(--beige-almond)" }}>Small: {smallCount}</span>
          </div>
        )}

        {/* Inactive State Prompt */}
        {!isStreaming && (
          <div
            style={{
              padding: "40px 20px",
              textAlign: "center",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: "14px",
            }}
          >
            <div
              style={{
                width: "64px",
                height: "64px",
                borderRadius: "50%",
                backgroundColor: "var(--gold-light)",
                border: "1px solid var(--gold-border)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Camera size={28} color="var(--gold-primary)" />
            </div>
            <div>
              <h3
                style={{
                  fontSize: "1.15rem",
                  fontWeight: "700",
                  color: "var(--beige-primary)",
                  marginBottom: "4px",
                }}
              >
                Real-Time Camera Detection
              </h3>
              <p
                style={{
                  fontSize: "0.85rem",
                  color: "var(--beige-sand)",
                  maxWidth: "380px",
                }}
              >
                Detect 2,200+ everyday objects, people, electronics, and vehicles live using your camera.
              </p>
            </div>

            <div style={{ display: "flex", gap: "10px", flexWrap: "wrap", justifyContent: "center" }}>
              <button
                onClick={() => startCamera()}
                className="btn btn-primary"
                style={{ padding: "10px 22px", fontSize: "0.88rem" }}
              >
                <Play size={16} /> Start Live Camera
              </button>
              <button
                onClick={() => mobileInputRef.current?.click()}
                className="btn btn-secondary"
                style={{ padding: "10px 20px", fontSize: "0.88rem" }}
                disabled={mobileSnapLoading}
              >
                <Smartphone size={16} /> {mobileSnapLoading ? "Processing..." : "Take Photo with Phone"}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Camera Controls Bar */}
      {isStreaming && (
        <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
          <div
            className="card"
            style={{
              padding: "12px 18px",
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: "10px",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
              <button
                onClick={stopCamera}
                className="btn btn-danger"
                style={{ padding: "6px 14px", fontSize: "0.8rem" }}
              >
                <Square size={14} /> Stop
              </button>
              <button
                onClick={togglePause}
                className="btn btn-secondary"
                style={{ padding: "6px 12px", fontSize: "0.8rem" }}
              >
                {isPaused ? <Play size={14} /> : <Pause size={14} />}{" "}
                {isPaused ? "Resume" : "Pause"}
              </button>
              <button
                onClick={switchCameraFacing}
                className="btn btn-secondary"
                style={{ padding: "6px 12px", fontSize: "0.8rem" }}
                title="Switch between front and rear cameras"
              >
                <RefreshCw size={14} /> {facingMode === "environment" ? "Switch to Front" : "Switch to Back"}
              </button>
              <button
                onClick={captureFrame}
                className="btn btn-secondary"
                style={{ padding: "6px 12px", fontSize: "0.8rem" }}
              >
                <Download size={14} /> Capture
              </button>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <button
                onClick={() => setMirrorView(!mirrorView)}
                className={`btn ${mirrorView ? "btn-active" : "btn-outline"}`}
                style={{ padding: "6px 10px", fontSize: "0.75rem" }}
              >
                <FlipHorizontal size={14} /> Mirror
              </button>
              <button
                onClick={toggleFullscreen}
                className="btn btn-outline"
                style={{ padding: "6px 10px", fontSize: "0.75rem" }}
              >
                <Maximize size={14} /> Fullscreen
              </button>
            </div>
          </div>

          {/* Identified Objects Row */}
          {uniqueObjects.length > 0 && (
            <div className="card" style={{ padding: "14px 18px" }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  marginBottom: "10px",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                  <Tag size={16} color="var(--gold-primary)" />
                  <span
                    style={{
                      fontSize: "0.85rem",
                      fontWeight: "700",
                      color: "var(--beige-primary)",
                      textTransform: "uppercase",
                    }}
                  >
                    Identified Objects ({uniqueObjects.length})
                  </span>
                </div>
                <span
                  style={{
                    fontSize: "0.75rem",
                    color: "var(--amber-bright)",
                    fontWeight: "700",
                  }}
                >
                  Active Tracking
                </span>
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: "8px" }}>
                {uniqueObjects.map((det, i) => (
                  <div
                    key={i}
                    style={{
                      padding: "6px 12px",
                      borderRadius: "8px",
                      backgroundColor: "var(--black-surface)",
                      border: "1px solid var(--gold-border)",
                      boxShadow: "0 4px 12px rgba(0, 0, 0, 0.4)",
                      display: "flex",
                      alignItems: "center",
                      gap: "8px",
                      fontSize: "0.85rem",
                    }}
                  >
                    <span
                      style={{
                        width: "8px",
                        height: "8px",
                        borderRadius: "50%",
                        backgroundColor:
                          CLASS_COLORS[det.class_id % CLASS_COLORS.length],
                        boxShadow: `0 0 6px ${CLASS_COLORS[det.class_id % CLASS_COLORS.length]}`,
                      }}
                    />
                    <span
                      style={{
                        fontWeight: "700",
                        color: "var(--beige-primary)",
                        textTransform: "capitalize",
                      }}
                    >
                      {det.class_name} {det.count > 1 ? `× ${det.count}` : ""}
                    </span>
                    <span
                      style={{
                        color: "var(--gold-bright)",
                        fontWeight: "700",
                        backgroundColor: "var(--gold-light)",
                        border: "1px solid var(--gold-border)",
                        fontFamily: "var(--font-mono)",
                        padding: "1px 6px",
                        borderRadius: "4px",
                        fontSize: "0.75rem",
                      }}
                    >
                      {(det.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Mobile Snap Detection Result View */}
      {mobileSnapResult && (
        <div className="card" style={{ padding: "18px", backgroundColor: "var(--black-card)", borderColor: "var(--gold-border)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "14px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <CheckCircle size={20} color="var(--gold-primary)" />
              <h3 style={{ margin: 0, fontSize: "1.05rem", color: "var(--beige-primary)", fontWeight: "700" }}>
                Mobile Camera Detection Results ({mobileSnapResult.object_count} objects)
              </h3>
            </div>
            <button
              onClick={() => mobileInputRef.current?.click()}
              className="btn btn-primary"
              style={{ padding: "6px 14px", fontSize: "0.8rem" }}
            >
              <Camera size={14} /> Retake Photo
            </button>
          </div>

          {mobileSnapResult.annotated_image_b64 && (
            <div style={{ textAlign: "center", marginBottom: "16px" }}>
              <img
                src={mobileSnapResult.annotated_image_b64}
                alt="Mobile Camera Detection"
                style={{
                  maxWidth: "100%",
                  maxHeight: "500px",
                  borderRadius: "8px",
                  boxShadow: "0 8px 32px rgba(0,0,0,0.6)",
                  border: "1px solid var(--gold-border)",
                }}
              />
            </div>
          )}

          {mobileSnapResult.detections?.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: "8px" }}>
              {(() => {
                const snapMap = new Map();
                mobileSnapResult.detections.forEach((d) => {
                  if (!snapMap.has(d.class_name)) {
                    snapMap.set(d.class_name, {
                      ...d,
                      count: 1,
                      maxConfidence: d.confidence,
                    });
                  } else {
                    const existing = snapMap.get(d.class_name);
                    existing.count += 1;
                    if (d.confidence > existing.maxConfidence) {
                      existing.maxConfidence = d.confidence;
                      existing.confidence = d.confidence;
                    }
                  }
                });
                return Array.from(snapMap.values()).map((det, idx) => (
                  <div
                    key={idx}
                    style={{
                      padding: "6px 12px",
                      borderRadius: "8px",
                      backgroundColor: "var(--black-surface)",
                      border: "1px solid var(--gold-border)",
                      display: "flex",
                      alignItems: "center",
                      gap: "8px",
                    }}
                  >
                    <span
                      style={{
                        width: "8px",
                        height: "8px",
                        borderRadius: "50%",
                        backgroundColor: CLASS_COLORS[det.class_id % CLASS_COLORS.length],
                        boxShadow: `0 0 6px ${CLASS_COLORS[det.class_id % CLASS_COLORS.length]}`,
                      }}
                    />
                    <span style={{ fontWeight: "700", color: "var(--beige-primary)", textTransform: "capitalize" }}>
                      {det.class_name} {det.count > 1 ? `× ${det.count}` : ""}
                    </span>
                    <span
                      style={{
                        color: "var(--gold-bright)",
                        fontWeight: "700",
                        backgroundColor: "var(--gold-light)",
                        border: "1px solid var(--gold-border)",
                        fontFamily: "var(--font-mono)",
                        padding: "1px 6px",
                        borderRadius: "4px",
                        fontSize: "0.75rem",
                      }}
                    >
                      {(det.confidence * 100).toFixed(0)}%
                    </span>
                  </div>
                ));
              })()}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default CameraDetectionView;
