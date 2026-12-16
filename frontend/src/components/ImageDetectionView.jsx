import React, { useState, useRef, useEffect } from "react";
import {
  Upload,
  Play,
  AlertCircle,
  Download,
  RefreshCw,
  Tag,
  Database,
  CloudFog,
  Moon,
  CloudRain,
  CloudSnow,
  Sun,
  Wind,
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

const PROFILE_PRESETS = {
  micro_object: { conf: 0.15, iou: 0.40, tiling: true },
  tiny_object: { conf: 0.18, iou: 0.45, tiling: true },
  balanced: { conf: 0.24, iou: 0.45, tiling: true },
  fast: { conf: 0.25, iou: 0.50, tiling: false },
  max_recall: { conf: 0.12, iou: 0.40, tiling: true },
};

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

const ImageDetectionView = () => {
  const savedDefaults = loadSavedDefaults();
  const [selectedFile, setSelectedFile] = useState(null);
  const [selectedAcdcSample, setSelectedAcdcSample] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);
  const [modelType, setModelType] = useState('proposed-tiny-weather');
  const [enhancementMode, setEnhancementMode] = useState(savedDefaults.enhancementMode ?? 'auto');
  const [profile, setProfile] = useState('balanced');
  const [weatherMode, setWeatherMode] = useState(savedDefaults.weatherMode ?? 'auto');
  const [confThresh, setConfThresh] = useState(
    savedDefaults.confThresh != null ? Math.max(0.10, savedDefaults.confThresh) : 0.24
  );
  const [iouThresh, setIouThresh] = useState(
    savedDefaults.iouThresh != null ? Math.max(0.25, savedDefaults.iouThresh) : 0.45
  );
  const [useTiling, setUseTiling] = useState(true);
  const [isAcdcDrawerOpen, setIsAcdcDrawerOpen] = useState(false);
  const [datasetSource, setDatasetSource] = useState("dawn");
  const [acdcCondition, setAcdcCondition] = useState("fog");
  const [acdcSamples, setAcdcSamples] = useState([]);
  const [loadingSamples, setLoadingSamples] = useState(false);
  const fileInputRef = useRef(null);

  useEffect(() => {
    if (!isAcdcDrawerOpen) return;
    let active = true;
    const loader =
      datasetSource === "dawn"
        ? apiService.getDawnSamples(acdcCondition, 12)
        : apiService.getAcdcSamples(acdcCondition, "val", 12);

    Promise.resolve()
      .then(() => {
        if (active) setLoadingSamples(true);
        return loader;
      })
      .then((data) => {
        if (active) setAcdcSamples(data.samples || []);
      })
      .catch((e) => console.warn("Could not load samples:", e))
      .finally(() => {
        if (active) setLoadingSamples(false);
      });

    return () => {
      active = false;
    };
  }, [datasetSource, acdcCondition, isAcdcDrawerOpen]);

  const handleProfileChange = (nextProfile) => {
    setProfile(nextProfile);
    const preset = PROFILE_PRESETS[nextProfile];
    if (preset) {
      setConfThresh(preset.conf);
      setIouThresh(preset.iou);
      setUseTiling(preset.tiling);
    }
  };

  const handleSelectAcdcSample = async (sample) => {
    setSelectedAcdcSample(sample);
    setSelectedFile(null);
    setResult(null);
    setErrorMessage(null);
    setWeatherMode(sample.condition);
    setIsLoading(true);
    try {
      const preview = await apiService.getAcdcImagePreview(sample.absolute_path);
      setPreviewUrl(preview.image_b64);
    } catch (e) {
      console.warn("Could not load preview:", e);
      setErrorMessage("Could not load sample preview from ACDC archive.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleFile = (file) => {
    if (file && file.type.startsWith("image/")) {
      setSelectedFile(file);
      setSelectedAcdcSample(null);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setErrorMessage(null);
    } else {
      setErrorMessage("Please select a valid image file (JPG, PNG, or WEBP).");
    }
  };

  const runDetection = async () => {
    if (!selectedFile && !selectedAcdcSample) return;
    setIsLoading(true);
    setErrorMessage(null);

    try {
      let data;
      if (selectedAcdcSample) {
        data = await apiService.detectAcdcSample({
          image_path: selectedAcdcSample.absolute_path,
          enhancement_mode: enhancementMode,
          weather_condition: weatherMode,
          use_tiling: useTiling,
          conf_thresh: confThresh,
          iou_thresh: iouThresh,
          profile,
          model_type: modelType,
        });
      } else {
        data = await apiService.detectImage(selectedFile, {
          enhancementMode,
          weatherCondition: weatherMode,
          useTiling,
          confThresh,
          iouThresh,
          profile,
          modelType,
        });
      }
      setResult(data);
      const dets = data?.detections || [];
      const avgConf = dets.length > 0
        ? dets.reduce((sum, d) => sum + (d.confidence || 0), 0) / dets.length
        : 0;
      historyStore.addEntry({
        type: "image",
        weather: data?.estimated_weather || weatherMode,
        enhancement: data?.enhancer_type || enhancementMode,
        objectCount: data?.total_objects ?? dets.length,
        avgConfidence: avgConf,
        inferenceTimeMs: data?.inference_time_ms || 0,
        model: data?.model_architecture || modelType,
        detectionsSummary: data?.detections_summary || {},
        details: data?.size_counts || null,
      });
    } catch (err) {
      console.error("Detection failed:", err);
      setErrorMessage(
        err.message || "Detection failed. Please verify backend service.",
      );
    } finally {
      setIsLoading(false);
    }
  };


  const downloadResult = () => {
    if (result && result.annotated_image_b64) {
      const a = document.createElement("a");
      a.href = result.annotated_image_b64;
      a.download = `detection_${Date.now()}.jpg`;
      a.click();
    }
  };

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
          onChange={(e) => handleFile(e.target.files[0])}
          accept="image/jpeg,image/png,image/webp"
          style={{ display: "none" }}
        />

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            flex: "1 1 340px",
            flexWrap: "wrap",
          }}
        >
          <button
            onClick={() => fileInputRef.current?.click()}
            className="btn btn-secondary"
          >
            <Upload size={16} />{" "}
            {selectedFile ? "Change Image..." : "Choose Image File"}
          </button>

          <button
            onClick={() => setIsAcdcDrawerOpen((o) => !o)}
            className="btn btn-secondary"
            style={{
              borderColor: isAcdcDrawerOpen ? "var(--gold-primary)" : "var(--beige-border)",
              background: isAcdcDrawerOpen ? "var(--gold-light)" : "var(--black-surface)",
              color: isAcdcDrawerOpen ? "var(--gold-bright)" : "var(--beige-primary)",
              fontWeight: isAcdcDrawerOpen ? "700" : "500",
            }}
          >
            <Database size={16} color="var(--gold-primary)" />
            <span>{isAcdcDrawerOpen ? "Close Dataset Explorer" : "Browse Datasets (DAWN / ACDC)"}</span>
          </button>

          {selectedFile && (
            <span
              style={{
                fontSize: "0.85rem",
                color: "var(--beige-almond)",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              📁 {selectedFile.name}
            </span>
          )}

          {selectedAcdcSample && (
            <span
              style={{
                fontSize: "0.82rem",
                padding: "3px 8px",
                borderRadius: "6px",
                background: "var(--gold-light)",
                color: "var(--gold-bright)",
                border: "1px solid var(--gold-border)",
                fontWeight: "600",
                display: "inline-flex",
                alignItems: "center",
                gap: "5px",
              }}
            >
              <Database size={13} />
              {selectedAcdcSample.dataset || "DAWN"}: {selectedAcdcSample.condition?.toUpperCase()} · {selectedAcdcSample.filename || selectedAcdcSample.sequence}
            </span>
          )}
        </div>

        {/* Detection Controls */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '10px', margin: '12px 0', width: '100%' }}>
          {/* Model Architecture Selector */}
          <div>
            <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--gold-primary)', textTransform: 'uppercase' }}>AI Model</label>
            <select value={modelType} onChange={e => setModelType(e.target.value)}
              className="form-select"
              style={{ width: '100%', padding: '6px 10px', borderRadius: '8px', border: '1px solid var(--gold-border)', background: 'var(--black-surface)', color: 'var(--gold-bright)', fontSize: '0.82rem', fontWeight: '600', marginTop: '4px' }}>
              <option value="proposed-tiny-weather">🌟 Proposed Tiny-Weather (SPD-Conv + P2 + Fusion)</option>
              <option value="yolov8-ste">⚡ YOLOv8-STE (EMA + Soft-NMS)</option>
              <option value="ia-yolo">🔬 IA-YOLO (Adaptive DIP)</option>
            </select>
          </div>

          {/* Highly Efficient Image Enhancer */}
          <div>
            <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--beige-sand)', textTransform: 'uppercase' }}>Image Enhancer</label>
            <select value={enhancementMode} onChange={e => setEnhancementMode(e.target.value)}
              className="form-select"
              style={{ width: '100%', padding: '6px 10px', borderRadius: '8px', border: '1px solid var(--beige-border)', background: 'var(--black-surface)', color: 'var(--beige-primary)', fontSize: '0.82rem', marginTop: '4px' }}>
              <option value="auto">⚡ Automated Multi-Method (Auto Weather)</option>
              <option value="micro_preserve">🔍 Micro-Object Detail Preserving (&lt;16px)</option>
              <option value="guided_dehaze">🌫️ Guided Dehaze (Halo-Free)</option>
              <option value="msrcr">☀️ Multi-Scale Retinex (MSRCR)</option>
              <option value="efficient">⚡ Fast Guided Dehaze + Retinex + LUT</option>
              <option value="ia_yolo">🔬 IA-YOLO Adaptive DIP</option>
              <option value="clahe">🌓 YCrCb CLAHE Contrast</option>
              <option value="gamma">🌙 Adaptive Gamma (Low-Light Boost)</option>
              <option value="rain_removal">🌧️ Directional Rain Streak Filter</option>
              <option value="snow_removal">❄️ Snowflake Filter (Color Protected)</option>
              <option value="none">Off (No Enhancement)</option>
            </select>
          </div>

          {/* Profile selector */}
          <div>
            <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--beige-sand)', textTransform: 'uppercase' }}>Detection Profile</label>
            <select value={profile} onChange={e => handleProfileChange(e.target.value)}
              className="form-select"
              style={{ width: '100%', padding: '6px 10px', borderRadius: '8px', border: '1px solid var(--beige-border)', background: 'var(--black-surface)', color: 'var(--beige-primary)', fontSize: '0.82rem', marginTop: '4px' }}>
              <option value="micro_object">🔬 Micro Object (&lt; 16x16 px Ultra-Fine)</option>
              <option value="tiny_object">🔬 Tiny Object (High Sensitivity)</option>
              <option value="balanced">⚖️ Balanced (Recommended)</option>
              <option value="fast">⚡ Fast</option>
              <option value="max_recall">🎯 Max Recall</option>
              <option value="auto">🤖 Auto</option>
            </select>
          </div>

          {/* Weather */}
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
              <option value="mixed">Mixed / Unseen Weather</option>
            </select>
          </div>

          {/* Tiling toggle */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--beige-sand)', textTransform: 'uppercase' }}>Tiling (Small Targets)</label>
            <button onClick={() => setUseTiling(t => !t)}
              style={{ padding: '6px 12px', borderRadius: '8px', border: `1.5px solid ${useTiling ? 'var(--gold-primary)' : 'var(--beige-border)'}`, background: useTiling ? 'var(--gold-light)' : 'var(--black-surface)', color: useTiling ? 'var(--gold-bright)' : 'var(--beige-sand)', fontWeight: '700', fontSize: '0.8rem', cursor: 'pointer', marginTop: '4px' }}>
              {useTiling ? '✓ Tiling ON' : 'Tiling OFF'}
            </button>
          </div>

          {/* Confidence */}
          <div>
            <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--beige-sand)', textTransform: 'uppercase' }}>Confidence: {Math.round(confThresh * 100)}%</label>
            <input type="range" min="10" max="60" value={Math.round(confThresh * 100)}
              onChange={e => setConfThresh(parseInt(e.target.value, 10) / 100)}
              style={{ width: '100%', marginTop: '4px', accentColor: 'var(--gold-primary)' }} />
          </div>

          {/* NMS IoU */}
          <div>
            <label style={{ fontSize: '0.7rem', fontWeight: '700', color: 'var(--beige-sand)', textTransform: 'uppercase' }}>NMS IoU: {Math.round(iouThresh * 100)}%</label>
            <input type="range" min="25" max="75" value={Math.round(iouThresh * 100)}
              onChange={e => setIouThresh(parseInt(e.target.value, 10) / 100)}
              style={{ width: '100%', marginTop: '4px', accentColor: 'var(--amber-primary)' }} />
          </div>
        </div>

        <button
          onClick={runDetection}
          disabled={(!selectedFile && !selectedAcdcSample) || isLoading}
          className="btn btn-primary"
          style={{ minWidth: "150px" }}
        >
          {isLoading ? (
            <>
              <RefreshCw
                size={14}
                style={{ animation: "spinSlow 1s linear infinite" }}
              />
              <span>Detecting...</span>
            </>
          ) : (
            <>
              <Play size={14} />
              <span>Detect Objects</span>
            </>
          )}
        </button>
      </div>

      {/* Adverse Weather Dataset Explorer Drawer */}
      {isAcdcDrawerOpen && (
        <div
          className="card"
          style={{
            padding: "18px 22px",
            background: "var(--black-card)",
            border: "1.5px solid var(--gold-border)",
            borderRadius: "14px",
            display: "flex",
            flexDirection: "column",
            gap: "14px",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
            <div style={{ display: "flex", alignItems: "center", gap: "14px", flexWrap: "wrap" }}>
              <div>
                <h4 style={{ margin: 0, fontSize: "0.98rem", fontWeight: "700", color: "var(--beige-primary)", display: "flex", alignItems: "center", gap: "8px" }}>
                  <Database size={16} color="var(--gold-primary)" />
                  Adverse Weather Dataset Explorer
                </h4>
                <p style={{ margin: "2px 0 0", fontSize: "0.75rem", color: "var(--beige-sand)" }}>
                  {datasetSource === "dawn" 
                    ? "DAWN Dataset (1,027 images): Vehicles & Pedestrians in Fog, Rain, Sandstorm, Snow" 
                    : "ACDC Benchmark Archive (8,012 images): Full HD Driving Scenes under 4 Severe Weather Conditions"}
                </p>
              </div>

              {/* Dataset Source Toggle */}
              <div style={{ display: "flex", background: "var(--black-surface)", padding: "3px", borderRadius: "8px", border: "1px solid var(--beige-border)" }}>
                <button
                  type="button"
                  onClick={() => { setDatasetSource("dawn"); setAcdcCondition("fog"); }}
                  style={{
                    padding: "4px 10px",
                    borderRadius: "6px",
                    border: "none",
                    background: datasetSource === "dawn" ? "var(--amber-gradient)" : "transparent",
                    color: datasetSource === "dawn" ? "var(--black-base)" : "var(--beige-sand)",
                    fontSize: "0.74rem",
                    fontWeight: "700",
                    cursor: "pointer",
                    display: "flex",
                    alignItems: "center",
                    gap: "5px",
                  }}
                >
                  <Wind size={12} />
                  DAWN (data/external/dawn)
                </button>
                <button
                  type="button"
                  onClick={() => { setDatasetSource("acdc"); setAcdcCondition("fog"); }}
                  style={{
                    padding: "4px 10px",
                    borderRadius: "6px",
                    border: "none",
                    background: datasetSource === "acdc" ? "var(--gold-gradient)" : "transparent",
                    color: datasetSource === "acdc" ? "var(--black-base)" : "var(--beige-sand)",
                    fontSize: "0.74rem",
                    fontWeight: "700",
                    cursor: "pointer",
                    display: "flex",
                    alignItems: "center",
                    gap: "5px",
                  }}
                >
                  <Database size={12} />
                  ACDC (data/processed)
                </button>
              </div>
            </div>

            {/* Condition Filter Tabs */}
            <div style={{ display: "flex", gap: "6px", flexWrap: "wrap" }}>
              {(datasetSource === "dawn" ? [
                { id: "fog", label: "Fog", icon: CloudFog },
                { id: "rain", label: "Rain", icon: CloudRain },
                { id: "sand", label: "Sandstorm", icon: Wind },
                { id: "snow", label: "Snow", icon: CloudSnow },
              ] : [
                { id: "fog", label: "Fog", icon: CloudFog },
                { id: "night", label: "Night", icon: Moon },
                { id: "rain", label: "Rain", icon: CloudRain },
                { id: "snow", label: "Snow", icon: CloudSnow },
                { id: "normal", label: "Clear", icon: Sun },
              ]).map((tab) => {
                const Icon = tab.icon;
                const isActive = acdcCondition === tab.id;
                return (
                  <button
                    key={tab.id}
                    onClick={() => setAcdcCondition(tab.id)}
                    style={{
                      padding: "5px 10px",
                      borderRadius: "6px",
                      border: `1.5px solid ${isActive ? "var(--gold-primary)" : "var(--beige-border)"}`,
                      background: isActive ? "var(--gold-primary)" : "var(--black-surface)",
                      color: isActive ? "var(--black-base)" : "var(--beige-sand)",
                      fontSize: "0.75rem",
                      fontWeight: isActive ? "700" : "500",
                      display: "inline-flex",
                      alignItems: "center",
                      gap: "5px",
                      cursor: "pointer",
                      transition: "all 0.15s ease",
                    }}
                  >
                    <Icon size={13} />
                    {tab.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Sample Chips Grid */}
          <div style={{ minHeight: "80px" }}>
            {loadingSamples ? (
              <div style={{ display: "flex", alignItems: "center", justifyContent: "center", height: "80px", color: "var(--beige-sand)", gap: "8px", fontSize: "0.85rem" }}>
                <RefreshCw size={15} style={{ animation: "spinSlow 1s linear infinite", color: "var(--gold-primary)" }} />
                Loading {acdcCondition.toUpperCase()} samples from {datasetSource.toUpperCase()} dataset...
              </div>
            ) : acdcSamples.length === 0 ? (
              <div style={{ padding: "16px", textAlign: "center", color: "var(--beige-sand)", fontSize: "0.82rem" }}>
                No samples found for {acdcCondition} in {datasetSource.toUpperCase()}.
              </div>
            ) : (
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fill, minmax(210px, 1fr))",
                  gap: "8px",
                }}
              >
                {acdcSamples.map((sample, idx) => {
                  const isSelected = selectedAcdcSample?.absolute_path === sample.absolute_path;
                  return (
                    <div
                      key={sample.absolute_path}
                      onClick={() => handleSelectAcdcSample(sample)}
                      style={{
                        padding: "8px 12px",
                        borderRadius: "8px",
                        border: `1.5px solid ${isSelected ? "var(--gold-primary)" : "var(--beige-border)"}`,
                        background: isSelected ? "var(--gold-light)" : "var(--black-surface)",
                        cursor: "pointer",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        transition: "all 0.15s ease",
                      }}
                      onMouseEnter={(e) => {
                        if (!isSelected) e.currentTarget.style.borderColor = "var(--gold-border)";
                      }}
                      onMouseLeave={(e) => {
                        if (!isSelected) e.currentTarget.style.borderColor = "var(--beige-border)";
                      }}
                    >
                      <div style={{ overflow: "hidden" }}>
                        <div style={{ fontSize: "0.78rem", fontWeight: "700", color: isSelected ? "var(--gold-bright)" : "var(--beige-primary)" }}>
                          #{idx + 1} {sample.sequence}
                        </div>
                        <div style={{ fontSize: "0.68rem", color: "var(--beige-sand)", textOverflow: "ellipsis", overflow: "hidden", whiteSpace: "nowrap" }}>
                          {sample.filename}
                        </div>
                      </div>
                      <span
                        style={{
                          fontSize: "0.7rem",
                          padding: "2px 6px",
                          borderRadius: "4px",
                          background: isSelected ? "var(--gold-primary)" : "var(--black-elevated)",
                          color: isSelected ? "var(--black-base)" : "var(--beige-sand)",
                          fontWeight: "600",
                        }}
                      >
                        {isSelected ? "Active" : "Load"}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}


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

      {/* Main Image Viewer */}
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
        {result && result.annotated_image_b64 ? (
          <div
            style={{ position: "relative", textAlign: "center", width: "100%" }}
          >
            <img
              src={result.annotated_image_b64}
              alt="Detected Objects"
              style={{
                maxWidth: "100%",
                maxHeight: "560px",
                borderRadius: "8px",
                objectFit: "contain",
                boxShadow: "0 4px 20px rgba(0,0,0,0.08)",
              }}
            />
          </div>
        ) : previewUrl ? (
          <img
            src={previewUrl}
            alt="Preview"
            style={{
              maxWidth: "100%",
              maxHeight: "560px",
              borderRadius: "8px",
              objectFit: "contain",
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
              <Upload size={26} color="var(--gold-primary)" />
            </div>
            <h3
              style={{
                fontSize: "1rem",
                fontWeight: "700",
                color: "var(--beige-primary)",
                marginBottom: "4px",
              }}
            >
              Upload Image for Object Detection
            </h3>
            <p style={{ fontSize: "0.82rem", color: "var(--beige-sand)" }}>
              Supports JPG, PNG, and WEBP formats
            </p>
          </div>
        )}
      </div>

      {/* Detected Objects Summary with Visible Labels */}
      {result && (
        <div
          className="card"
          style={{
            padding: "16px 20px",
            display: "flex",
            flexDirection: "column",
            gap: "14px",
            backgroundColor: "var(--black-card)",
            borderColor: "var(--gold-border)",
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
              <Tag size={18} color="var(--gold-primary)" />
              <span
                style={{
                  fontSize: "0.9rem",
                  fontWeight: "700",
                  color: "var(--beige-primary)",
                }}
              >
                Identified {result.object_count} Object{result.object_count !== 1 ? "s" : ""} ({Object.keys(result.class_summary || {}).length || 1} Unique Class{Object.keys(result.class_summary || {}).length !== 1 ? "es" : ""}) • {result.inference_time_ms} ms
              </span>
            </div>

            <button
              onClick={downloadResult}
              className="btn btn-secondary"
              style={{ padding: "5px 12px", fontSize: "0.78rem" }}
            >
              <Download size={14} /> Download Annotated Image
            </button>
          </div>

          {/* Model Architecture & Enhancer Badges */}
          <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", alignItems: "center" }}>
            {result?.model_architecture && (
              <span className="badge badge-gold">
                AI Model: {result.model_architecture}
              </span>
            )}
            {result?.enhancer_type && (
              <span className="badge badge-amber">
                Enhancer: {result.enhancer_type}
              </span>
            )}
            {result?.estimated_weather && (
              <span className="badge badge-beige">
                Weather: {result.estimated_weather.toUpperCase()} {result.weather_confidence ? `(${Math.round(result.weather_confidence * 100)}%)` : ''}
              </span>
            )}
            {result?.is_mixed_weather && (
              <span className="badge badge-amber">
                Mixed Weather Adaptive
              </span>
            )}
            {result?.is_unseen_weather && !result?.is_mixed_weather && (
              <span className="badge badge-amber">
                Unseen Weather Defense
              </span>
            )}
            {result?.tiny_object_preservation && (
              <span className="badge badge-micro">
                🛡️ Tiny Objects Preserved
              </span>
            )}
          </div>

          {result?.enhancement_pipeline && (
            <div style={{ margin: '6px 0', padding: '8px 12px', background: 'var(--black-surface)', border: '1px solid var(--gold-border)', borderRadius: '8px', fontSize: '0.78rem', color: 'var(--beige-almond)' }}>
              <span style={{ fontWeight: '700', color: 'var(--gold-bright)' }}>Adaptive Pipeline: </span>{result.enhancement_pipeline}
            </div>
          )}

          {result?.size_counts && (
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', margin: '8px 0' }}>
              {[
                ['Micro (<16px)', result.size_counts.micro || 0, 'badge-micro'],
                ['Tiny', result.size_counts.tiny, 'badge-gold'],
                ['Small', result.size_counts.small, 'badge-amber'],
                ['Medium', result.size_counts.medium, 'badge-beige'],
                ['Large', result.size_counts.large, 'badge-beige']
              ].map(([label, count, badgeCls]) => (
                <span key={label} className={`badge ${badgeCls}`} style={{ padding: '3px 10px', fontSize: '0.75rem', fontWeight: '700' }}>
                  {label}: {count}
                </span>
              ))}
            </div>
          )}

          {result.detections.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: "8px" }}>
              {(() => {
                const uniqueMap = new Map();
                result.detections.forEach((d) => {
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
                          CLASS_COLORS[d.class_id % CLASS_COLORS.length],
                        boxShadow: `0 0 6px ${CLASS_COLORS[d.class_id % CLASS_COLORS.length]}`,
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
                        color: "var(--gold-bright)",
                        fontWeight: "700",
                        fontFamily: "var(--font-mono)",
                        backgroundColor: "var(--gold-light)",
                        border: "1px solid var(--gold-border)",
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

export default ImageDetectionView;
