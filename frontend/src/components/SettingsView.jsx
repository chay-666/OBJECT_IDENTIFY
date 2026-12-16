import React, { useState, useEffect } from "react";
import {
  Settings,
  Cpu,
  Box,
  CheckCircle,
  RefreshCw,
  ShieldCheck,
  Sliders,
} from "lucide-react";
import { apiService } from "../services/api";

const DEFAULTS_KEY = "aerovision_defaults_v2";

const loadSavedDefaults = () => {
  try {
    const raw = localStorage.getItem(DEFAULTS_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
};

const SettingsView = ({ onModelChanged }) => {
  const initialDefaults = loadSavedDefaults();
  const [availableModels, setAvailableModels] = useState([]);
  const [activeModel, setActiveModel] = useState("");
  const [systemInfo, setSystemInfo] = useState(null);
  const [isSwitching, setIsSwitching] = useState(false);
  const [statusMessage, setStatusMessage] = useState(null);

  // Persisted Default Inference Preferences
  const [defaultConf, setDefaultConf] = useState(initialDefaults.confThresh ?? 0.24);
  const [defaultIou, setDefaultIou] = useState(initialDefaults.iouThresh ?? 0.45);
  const [defaultEnhancement, setDefaultEnhancement] = useState(initialDefaults.enhancementMode ?? "auto");
  const [defaultWeather, setDefaultWeather] = useState(initialDefaults.weatherMode ?? "auto");

  const saveDefaults = (next = {}) => {
    const payload = {
      confThresh: next.confThresh ?? defaultConf,
      iouThresh: next.iouThresh ?? defaultIou,
      enhancementMode: next.enhancementMode ?? defaultEnhancement,
      weatherMode: next.weatherMode ?? defaultWeather,
    };
    try {
      localStorage.setItem(DEFAULTS_KEY, JSON.stringify(payload));
    } catch {
      // ignore storage quota errors
    }
  };

  const loadSettingsData = async () => {
    try {
      const [modelsData, sysData] = await Promise.all([
        apiService.getModels().catch(() => null),
        apiService.getSystemInfo().catch(() => null),
      ]);

      if (modelsData) {
        setAvailableModels(modelsData.models || []);
        setActiveModel(modelsData.active_model || "");
      }
      if (sysData) {
        setSystemInfo(sysData);
      }
    } catch (e) {
      console.warn("Failed to load settings:", e);
    }
  };

  useEffect(() => {
    let active = true;
    Promise.all([
      apiService.getModels().catch(() => null),
      apiService.getSystemInfo().catch(() => null),
    ])
      .then(([modelsData, sysData]) => {
        if (!active) return;
        if (modelsData) {
          setAvailableModels(modelsData.models || []);
          setActiveModel(modelsData.active_model || "");
        }
        if (sysData) {
          setSystemInfo(sysData);
        }
      })
      .catch((e) => console.warn("Failed to load settings:", e));
    return () => {
      active = false;
    };
  }, []);

  const handleSwitchModel = async (modelId) => {
    setIsSwitching(true);
    setStatusMessage(null);
    try {
      const res = await apiService.switchModel(modelId);
      if (res.success) {
        setActiveModel(res.model_name);
        setStatusMessage({
          type: "success",
          text: `Switched model to ${res.model_name} (${res.num_classes} classes).`,
        });
        if (onModelChanged) onModelChanged(res.model_name);
        await loadSettingsData();
      }
    } catch (e) {
      setStatusMessage({
        type: "error",
        text: e.message || "Failed to switch model.",
      });
    } finally {
      setIsSwitching(false);
    }
  };

  return (
    <div
      style={{
        maxWidth: "1440px",
        margin: "0 auto",
        padding: "0 20px",
        display: "flex",
        flexDirection: "column",
        gap: "24px",
      }}
    >
      {/* Header Banner */}
      <div
        className="card"
        style={{
          padding: "24px 30px",
          background: "var(--black-card)",
          border: "1px solid var(--gold-border)",
        }}
      >
        <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <span className="badge badge-gold">
              <Settings size={12} /> System Configuration
            </span>
            <span className="badge badge-amber">
              <ShieldCheck size={12} /> Hardware Diagnostics
            </span>
          </div>
          <h1
            style={{
              fontSize: "1.6rem",
              fontWeight: "800",
              color: "var(--beige-primary)",
              letterSpacing: "-0.4px",
              margin: "4px 0",
            }}
          >
            Settings & Model Registry
          </h1>
          <p
            style={{
              fontSize: "0.85rem",
              color: "var(--text-secondary)",
              maxWidth: "680px",
            }}
          >
            Switch between installed YOLO checkpoints in real-time, adjust
            detection thresholds, and monitor system hardware execution.
          </p>
        </div>
      </div>

      {statusMessage && (
        <div
          style={{
            backgroundColor:
              statusMessage.type === "success"
                ? "rgba(16, 185, 129, 0.12)"
                : "rgba(239, 68, 68, 0.12)",
            border: `1px solid ${statusMessage.type === "success" ? "rgba(16, 185, 129, 0.3)" : "rgba(239, 68, 68, 0.3)"}`,
            padding: "12px 18px",
            borderRadius: "var(--radius-md)",
            color: statusMessage.type === "success" ? "#34d399" : "#fca5a5",
            fontSize: "0.85rem",
          }}
        >
          {statusMessage.text}
        </div>
      )}

      {/* Model Selector Card */}
      <div className="card" style={{ padding: "24px" }}>
        <div className="card-header">
          <span className="card-title">
            <Box size={18} color="#d4af37" /> Available Model Checkpoints
          </span>
          <span className="badge badge-gold">
            {availableModels.length} Models Detected
          </span>
        </div>

        <p
          style={{
            fontSize: "0.85rem",
            color: "var(--text-secondary)",
            marginBottom: "16px",
          }}
        >
          Select any available checkpoint below to switch the neural vision
          weights dynamically without restarting the server:
        </p>

        <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
          {availableModels.map((m) => {
            const isCurrent =
              activeModel === m.id || activeModel.includes(m.id);

            return (
              <div
                key={m.id}
                style={{
                  padding: "14px 18px",
                  borderRadius: "12px",
                  backgroundColor: isCurrent
                    ? "rgba(212, 175, 55, 0.10)"
                    : "var(--black-surface)",
                  border: isCurrent
                    ? "1px solid var(--gold-primary)"
                    : "1px solid var(--border-subtle)",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  flexWrap: "wrap",
                  gap: "12px",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: "2px",
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: "8px",
                    }}
                  >
                    <span
                      style={{
                        fontSize: "0.95rem",
                        fontWeight: "700",
                        color: "var(--beige-primary)",
                      }}
                    >
                      {m.id}
                    </span>
                    {isCurrent && (
                      <span
                        className="badge badge-green"
                        style={{ fontSize: "0.68rem" }}
                      >
                        ACTIVE
                      </span>
                    )}
                  </div>
                  <span
                    style={{
                      fontSize: "0.8rem",
                      color: "var(--text-secondary)",
                    }}
                  >
                    {m.description}
                  </span>
                </div>

                <div
                  style={{ display: "flex", alignItems: "center", gap: "12px" }}
                >
                  <span
                    style={{
                      fontSize: "0.75rem",
                      color: "var(--text-muted)",
                      fontFamily: "var(--font-mono)",
                    }}
                  >
                    {m.size_mb} MB
                  </span>

                  <button
                    onClick={() => handleSwitchModel(m.id)}
                    disabled={isCurrent || isSwitching}
                    className={`btn ${isCurrent ? "btn-active" : "btn-secondary"}`}
                    style={{ padding: "6px 14px", fontSize: "0.8rem" }}
                  >
                    {isCurrent ? (
                      <>
                        <CheckCircle size={14} /> Active Model
                      </>
                    ) : (
                      <>
                        <RefreshCw size={14} /> Load Model
                      </>
                    )}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Default Inference Preferences Card */}
      <div className="card" style={{ padding: "24px" }}>
        <div className="card-header">
          <span className="card-title">
            <Sliders size={18} color="#d4af37" /> Default Detection Parameters
          </span>
          <span className="badge badge-amber">Persisted Locally</span>
        </div>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
            gap: "16px",
            marginTop: "12px",
          }}
        >
          <div>
            <label style={{ fontSize: "0.75rem", fontWeight: "700", color: "var(--beige-sand)", textTransform: "uppercase" }}>
              Default Confidence: {Math.round(defaultConf * 100)}%
            </label>
            <input
              type="range"
              min="5"
              max="60"
              value={Math.round(defaultConf * 100)}
              onChange={(e) => {
                const v = parseInt(e.target.value, 10) / 100;
                setDefaultConf(v);
                saveDefaults({ confThresh: v });
              }}
              style={{ width: "100%", marginTop: "6px", accentColor: "var(--gold-primary)" }}
            />
          </div>

          <div>
            <label style={{ fontSize: "0.75rem", fontWeight: "700", color: "var(--beige-sand)", textTransform: "uppercase" }}>
              Default NMS IoU: {Math.round(defaultIou * 100)}%
            </label>
            <input
              type="range"
              min="20"
              max="75"
              value={Math.round(defaultIou * 100)}
              onChange={(e) => {
                const v = parseInt(e.target.value, 10) / 100;
                setDefaultIou(v);
                saveDefaults({ iouThresh: v });
              }}
              style={{ width: "100%", marginTop: "6px", accentColor: "var(--amber-primary)" }}
            />
          </div>

          <div>
            <label style={{ fontSize: "0.75rem", fontWeight: "700", color: "var(--beige-sand)", textTransform: "uppercase" }}>
              Default Enhancement
            </label>
            <select
              value={defaultEnhancement}
              onChange={(e) => {
                setDefaultEnhancement(e.target.value);
                saveDefaults({ enhancementMode: e.target.value });
              }}
              className="form-select"
              style={{ width: "100%", padding: "6px 10px", borderRadius: "8px", border: "1px solid var(--beige-border)", background: "var(--black-surface)", color: "var(--beige-primary)", fontSize: "0.82rem", marginTop: "6px" }}
            >
              <option value="auto">Auto Weather</option>
              <option value="micro_preserve">Micro Object (&lt;16px)</option>
              <option value="guided_dehaze">Guided Dehaze</option>
              <option value="msrcr">MSRCR</option>
              <option value="clahe">YCrCb CLAHE</option>
              <option value="none">Off</option>
            </select>
          </div>

          <div>
            <label style={{ fontSize: "0.75rem", fontWeight: "700", color: "var(--beige-sand)", textTransform: "uppercase" }}>
              Default Weather Mode
            </label>
            <select
              value={defaultWeather}
              onChange={(e) => {
                setDefaultWeather(e.target.value);
                saveDefaults({ weatherMode: e.target.value });
              }}
              className="form-select"
              style={{ width: "100%", padding: "6px 10px", borderRadius: "8px", border: "1px solid var(--beige-border)", background: "var(--black-surface)", color: "var(--beige-primary)", fontSize: "0.82rem", marginTop: "6px" }}
            >
              <option value="auto">Auto Detect</option>
              <option value="normal">Normal / Clear</option>
              <option value="fog">Fog</option>
              <option value="rain">Rain</option>
              <option value="sand">Sandstorm / Dust</option>
              <option value="snow">Snow</option>
              <option value="night">Night</option>
            </select>
          </div>
        </div>
      </div>

      {/* Hardware Diagnostics Card */}
      <div className="card" style={{ padding: "24px" }}>
        <div className="card-header">
          <span className="card-title">
            <Cpu size={18} color="#f59e0b" /> Hardware Telemetry & Runtime
          </span>
          <span className="badge badge-gold">Device Connected</span>
        </div>

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
            gap: "14px",
            marginTop: "12px",
          }}
        >
          <div
            style={{
              padding: "12px",
              borderRadius: "10px",
              backgroundColor: "rgba(255,255,255,0.03)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <span
              style={{
                fontSize: "0.7rem",
                color: "var(--text-muted)",
                textTransform: "uppercase",
              }}
            >
              Compute Device
            </span>
            <div
              style={{
                fontSize: "1.1rem",
                fontWeight: "700",
                color: "var(--beige-primary)",
                marginTop: "2px",
              }}
            >
              {systemInfo?.active_device || "CPU"}
            </div>
          </div>

          <div
            style={{
              padding: "12px",
              borderRadius: "10px",
              backgroundColor: "rgba(255,255,255,0.03)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <span
              style={{
                fontSize: "0.7rem",
                color: "var(--text-muted)",
                textTransform: "uppercase",
              }}
            >
              Processor Details
            </span>
            <div
              style={{
                fontSize: "0.95rem",
                fontWeight: "600",
                color: "var(--beige-primary)",
                marginTop: "2px",
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
              }}
            >
              {systemInfo?.device_info?.processor ||
                systemInfo?.device_info?.gpu_name ||
                "System Hardware"}
            </div>
          </div>

          <div
            style={{
              padding: "12px",
              borderRadius: "10px",
              backgroundColor: "rgba(255,255,255,0.03)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <span
              style={{
                fontSize: "0.7rem",
                color: "var(--text-muted)",
                textTransform: "uppercase",
              }}
            >
              API Version
            </span>
            <div
              style={{
                fontSize: "1.1rem",
                fontWeight: "700",
                color: "var(--gold-bright)",
                marginTop: "2px",
              }}
            >
              v{systemInfo?.version || "4.0.0"}
            </div>
          </div>

          <div
            style={{
              padding: "12px",
              borderRadius: "10px",
              backgroundColor: "rgba(255,255,255,0.03)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <span
              style={{
                fontSize: "0.7rem",
                color: "var(--text-muted)",
                textTransform: "uppercase",
              }}
            >
              Backend Service
            </span>
            <div
              style={{
                fontSize: "1.1rem",
                fontWeight: "700",
                color: "var(--amber-bright)",
                marginTop: "2px",
              }}
            >
              FastAPI Uvicorn
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default SettingsView;
