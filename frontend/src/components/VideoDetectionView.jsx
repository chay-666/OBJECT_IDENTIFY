import React, { useState, useRef, useEffect } from "react";
import {
  Upload,
  Play,
  Pause,
  AlertCircle,
  RefreshCw,
  Film,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import { apiService } from "../services/api";
import { historyStore } from "../services/historyStore";

const DEFAULTS_KEY = "aerovision_defaults_v2";

const loadSavedDefaults = () => {
  try {
    const raw = localStorage.getItem(DEFAULTS_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
};

const CLASS_COLORS = [
  "#d4af37",
  "#f59e0b",
  "#f3cf59",
  "#fbbf24",
  "#e5c158",
  "#b8962e",
  "#d97706",
  "#c8beaa",
  "#ebe5d8",
  "#f7f4ed",
];

const VideoDetectionView = () => {
  const savedDefaults = loadSavedDefaults();
  const [selectedVideo, setSelectedVideo] = useState(null);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);
  const [activeFrameIndex, setActiveFrameIndex] = useState(0);
  const [isPlayingFrames, setIsPlayingFrames] = useState(false);
  const [profile, setProfile] = useState('balanced');
  const [modelType, setModelType] = useState('proposed-tiny-weather');
  const [enhancementMode, setEnhancementMode] = useState(savedDefaults.enhancementMode ?? 'auto');
  const [weatherMode, setWeatherMode] = useState(savedDefaults.weatherMode ?? 'auto');
  const [useTiling, setUseTiling] = useState(false);

  const fileInputRef = useRef(null);
  const playIntervalRef = useRef(null);

  useEffect(() => {
    return () => {
      if (playIntervalRef.current) clearInterval(playIntervalRef.current);
    };
  }, []);

  const handleVideoFile = (file) => {
    if (file && file.type.startsWith("video/")) {
      setSelectedVideo(file);
      setVideoPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setActiveFrameIndex(0);
      setErrorMessage(null);
    } else {
      setErrorMessage(
        "Please select a valid video file (MP4, WEBM, MOV, or AVI).",
      );
    }
  };

  const runVideoAnalysis = async () => {
    if (!selectedVideo) return;
    setIsLoading(true);
    setErrorMessage(null);

    try {
      const data = await apiService.detectVideo(selectedVideo, {
        enhancementMode,
        weatherCondition: weatherMode,
        confThresh: savedDefaults.confThresh ?? 0.15,
        sampleStride: 5,
        maxFrames: 60,
        profile,
        useTiling,
        modelType,
      });
      setResult(data);
      setActiveFrameIndex(0);
      historyStore.addEntry({
        type: "video",
        weather: weatherMode,
        enhancement: enhancementMode,
        objectCount: data?.total_detections ?? 0,
        avgConfidence: 0,
        inferenceTimeMs: data?.total_time_ms ?? 0,
        model: modelType,
        detectionsSummary: data?.unique_classes_summary || {},
      });
    } catch (err) {
      console.error("Video detection error:", err);
      setErrorMessage(err.message || "Video analysis failed.");
    } finally {
      setIsLoading(false);
    }
  };

  const toggleFramePlayback = () => {
    if (isPlayingFrames) {
      clearInterval(playIntervalRef.current);
      setIsPlayingFrames(false);
    } else {
      if (!result || result.frames.length === 0) return;
      setIsPlayingFrames(true);
      playIntervalRef.current = setInterval(() => {
        setActiveFrameIndex((prev) => {
          if (prev >= result.frames.length - 1) {
            return 0;
          }
          return prev + 1;
        });
      }, 250);
    }
  };

  const activeFrame = result?.frames?.[activeFrameIndex];

  return (
    <div
      style={{
        maxWidth: "960px",
        margin: "0 auto",
        padding: "0 16px",
        display: "flex",
        flexDirection: "column",
        gap: "16px",
      }}
    >
      {/* Detection Controls */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '12px' }}>
        <div>
          <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--gold-primary)', textTransform: 'uppercase' }}>AI Model</label>
          <select value={modelType} onChange={e => setModelType(e.target.value)}
            className="form-select"
            style={{ width: '100%', padding: '6px 10px', borderRadius: '8px', border: '1px solid var(--gold-border)', background: 'var(--black-surface)', color: 'var(--gold-bright)', fontSize: '0.82rem', fontWeight: '600', marginTop: '4px' }}>
            <option value="proposed-tiny-weather">🌟 Proposed Tiny-Weather (SPD-Conv + P2)</option>
            <option value="yolov8-ste">⚡ YOLOv8-STE (EMA + Soft-NMS)</option>
            <option value="ia-yolo">🔬 IA-YOLO (Adaptive DIP)</option>
          </select>
        </div>
        <div>
          <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--beige-sand)', textTransform: 'uppercase' }}>Image Enhancer</label>
          <select value={enhancementMode} onChange={e => setEnhancementMode(e.target.value)}
            className="form-select"
            style={{ width: '100%', padding: '6px 10px', borderRadius: '8px', border: '1px solid var(--beige-border)', background: 'var(--black-surface)', color: 'var(--beige-primary)', fontSize: '0.82rem', marginTop: '4px' }}>
            <option value="auto">⚡ Auto Weather</option>
            <option value="micro_preserve">🔍 Micro Object (&lt;16px)</option>
            <option value="guided_dehaze">🌫️ Guided Dehaze</option>
            <option value="msrcr">☀️ MSRCR</option>
            <option value="clahe">🌓 YCrCb CLAHE</option>
            <option value="none">Off</option>
          </select>
        </div>
        <div>
          <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--beige-sand)', textTransform: 'uppercase' }}>Detection Profile</label>
          <select value={profile} onChange={e => setProfile(e.target.value)}
            className="form-select"
            style={{ width: '100%', padding: '6px 10px', borderRadius: '8px', border: '1px solid var(--beige-border)', background: 'var(--black-surface)', color: 'var(--beige-primary)', fontSize: '0.82rem', marginTop: '4px' }}>
            <option value="fast">⚡ Fast</option>
            <option value="micro_object">🔬 Micro Object (&lt;16px)</option>
            <option value="tiny_object">🔬 Tiny Object</option>
            <option value="balanced">⚖️ Balanced</option>
            <option value="max_recall">🎯 Max Recall</option>
            <option value="auto">🤖 Auto</option>
          </select>
        </div>
        <div>
          <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--beige-sand)', textTransform: 'uppercase' }}>Weather Mode</label>
          <select value={weatherMode} onChange={e => setWeatherMode(e.target.value)}
            className="form-select"
            style={{ width: '100%', padding: '6px 10px', borderRadius: '8px', border: '1px solid var(--beige-border)', background: 'var(--black-surface)', color: 'var(--beige-primary)', fontSize: '0.82rem', marginTop: '4px' }}>
            <option value="auto">Auto Detect</option>
            <option value="normal">Normal / Clear</option>
            <option value="rain">Rain</option>
            <option value="fog">Fog</option>
            <option value="haze">Haze</option>
            <option value="sand">Sandstorm / Dust</option>
            <option value="snow">Snow</option>
            <option value="night">Night</option>
            <option value="low_light">Low Light</option>
          </select>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
          <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--beige-sand)', textTransform: 'uppercase' }}>Tiling</label>
          <button onClick={() => setUseTiling(t => !t)}
            style={{ padding: '6px 12px', borderRadius: '8px', border: `1.5px solid ${useTiling ? 'var(--gold-primary)' : 'var(--beige-border)'}`, background: useTiling ? 'var(--gold-light)' : 'var(--black-surface)', color: useTiling ? 'var(--gold-bright)' : 'var(--beige-sand)', fontWeight: '700', fontSize: '0.8rem', cursor: 'pointer', marginTop: '4px' }}>
            {useTiling ? '✓ Tiling ON' : 'Tiling OFF'}
          </button>
        </div>
      </div>

      {/* Upload Bar */}
      <div
        className="card"
        style={{
          padding: "14px 18px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "12px",
          flexWrap: "wrap",
        }}
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={(e) => handleVideoFile(e.target.files[0])}
          accept="video/mp4,video/webm,video/quicktime,video/x-msvideo"
          style={{ display: "none" }}
        />

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            flex: "1 1 240px",
          }}
        >
          <button
            onClick={() => fileInputRef.current?.click()}
            className="btn btn-secondary"
          >
            <Upload size={16} />{" "}
            {selectedVideo ? "Change Video..." : "Choose Video File"}
          </button>
          {selectedVideo && (
            <span
              style={{
                fontSize: "0.85rem",
                color: "var(--text-secondary)",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              {selectedVideo.name}
            </span>
          )}
        </div>

        <button
          onClick={runVideoAnalysis}
          disabled={!selectedVideo || isLoading}
          className="btn btn-primary"
          style={{ minWidth: "150px" }}
        >
          {isLoading ? (
            <>
              <RefreshCw
                size={14}
                style={{ animation: "spinSlow 1s linear infinite" }}
              />
              <span>Analyzing...</span>
            </>
          ) : (
            <>
              <Play size={14} />
              <span>Analyze Video</span>
            </>
          )}
        </button>
      </div>

      {/* Error Alert */}
      {errorMessage && (
        <div
          style={{
            backgroundColor: "rgba(239, 68, 68, 0.1)",
            border: "1px solid rgba(239, 68, 68, 0.2)",
            padding: "12px 16px",
            borderRadius: "8px",
            color: "#dc2626",
            fontSize: "0.85rem",
            display: "flex",
            alignItems: "center",
            gap: "8px",
          }}
        >
          <AlertCircle size={18} />
          <span>{errorMessage}</span>
        </div>
      )}

      {/* Main Video Viewer */}
      <div
        className="card"
        style={{
          padding: "16px",
          minHeight: "400px",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          backgroundColor: "var(--black-surface)",
          border: "1px solid var(--gold-border)",
        }}
      >
        {result && activeFrame ? (
          <img
            src={activeFrame.annotated_image_b64}
            alt={`Frame ${activeFrame.frame_index}`}
            style={{
              maxWidth: "100%",
              maxHeight: "520px",
              borderRadius: "8px",
              objectFit: "contain",
              boxShadow: "0 4px 20px rgba(0,0,0,0.08)",
            }}
          />
        ) : videoPreviewUrl ? (
          <video
            src={videoPreviewUrl}
            controls
            style={{
              maxWidth: "100%",
              maxHeight: "520px",
              borderRadius: "8px",
              boxShadow: "0 4px 20px rgba(0,0,0,0.08)",
            }}
          />
        ) : (
          <div
            onClick={() => fileInputRef.current?.click()}
            style={{
              textAlign: "center",
              color: "var(--text-muted)",
              cursor: "pointer",
              padding: "40px 20px",
            }}
          >
            <div
              style={{
                width: "56px",
                height: "56px",
                borderRadius: "50%",
                backgroundColor: "rgba(212, 175, 55, 0.12)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                margin: "0 auto 12px auto",
              }}
            >
              <Film size={26} color="#b8962e" />
            </div>
            <h3
              style={{
                fontSize: "1rem",
                fontWeight: "700",
                color: "var(--beige-primary)",
                marginBottom: "4px",
              }}
            >
              Upload Video for Object Detection
            </h3>
            <p style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
              Supports MP4, WEBM, MOV, and AVI formats
            </p>
          </div>
        )}
      </div>

      {/* Timeline Controls */}
      {result && result.frames.length > 0 && (
        <div
          className="card"
          style={{
            padding: "14px 18px",
            display: "flex",
            flexDirection: "column",
            gap: "12px",
          }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: "8px",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <button
                onClick={toggleFramePlayback}
                className="btn btn-primary"
                style={{ padding: "6px 14px", fontSize: "0.8rem" }}
              >
                {isPlayingFrames ? <Pause size={14} /> : <Play size={14} />}
                <span>{isPlayingFrames ? "Pause" : "Play Timeline"}</span>
              </button>

              <button
                onClick={() =>
                  setActiveFrameIndex(Math.max(0, activeFrameIndex - 1))
                }
                disabled={activeFrameIndex === 0}
                className="btn btn-secondary"
                style={{ padding: "6px 10px" }}
              >
                <ChevronLeft size={14} />
              </button>

              <button
                onClick={() =>
                  setActiveFrameIndex(
                    Math.min(result.frames.length - 1, activeFrameIndex + 1),
                  )
                }
                disabled={activeFrameIndex === result.frames.length - 1}
                className="btn btn-secondary"
                style={{ padding: "6px 10px" }}
              >
                <ChevronRight size={14} />
              </button>
            </div>

            <span
              style={{
                fontSize: "0.82rem",
                color: "var(--beige-primary)",
                fontWeight: "600",
              }}
            >
              Frame {activeFrameIndex + 1} / {result.frames.length} (
              {activeFrame?.object_count} objects)
            </span>
          </div>

          <input
            type="range"
            min={0}
            max={result.frames.length - 1}
            value={activeFrameIndex}
            onChange={(e) => setActiveFrameIndex(parseInt(e.target.value))}
            style={{ width: "100%", cursor: "pointer" }}
          />

          {/* Identified objects in active video frame */}
          {activeFrame && activeFrame.detections.length > 0 && (
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: "8px",
                marginTop: "6px",
                paddingTop: "10px",
                borderTop: "1px solid var(--border-subtle)",
              }}
            >
              {(() => {
                const uniqueMap = new Map();
                activeFrame.detections.forEach((d) => {
                  if (!uniqueMap.has(d.class_name)) {
                    uniqueMap.set(d.class_name, {
                      ...d,
                      count: 1,
                      maxConfidence: d.confidence,
                    });
                  } else {
                    const existing = uniqueMap.get(d.class_name);
                    existing.count += 1;
                    if (d.confidence > existing.maxConfidence) {
                      existing.maxConfidence = d.confidence;
                      existing.confidence = d.confidence;
                    }
                  }
                });
                return Array.from(uniqueMap.values()).map((d, i) => (
                  <div
                    key={i}
                    style={{
                      padding: "5px 12px",
                      borderRadius: "8px",
                      backgroundColor: "var(--black-surface)",
                      border: "1px solid rgba(0, 0, 0, 0.1)",
                      boxShadow: "0 2px 6px rgba(0, 0, 0, 0.03)",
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
                          CLASS_COLORS[d.class_id % CLASS_COLORS.length],
                      }}
                    />
                    <span
                      style={{
                        fontWeight: "700",
                        color: "var(--beige-primary)",
                        textTransform: "capitalize",
                      }}
                    >
                      {d.class_name} {d.count > 1 ? `× ${d.count}` : ""}
                    </span>
                    <span
                      style={{
                        color: "#9a7b1c",
                        fontWeight: "700",
                        backgroundColor: "rgba(212, 175, 55, 0.12)",
                        padding: "1px 6px",
                        borderRadius: "4px",
                        fontSize: "0.75rem",
                      }}
                    >
                      {(d.confidence * 100).toFixed(0)}%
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

export default VideoDetectionView;
