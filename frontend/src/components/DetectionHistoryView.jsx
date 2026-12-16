import React, { useState } from "react";
import {
  History,
  Search,
  Trash2,
  Download,
  Image,
  Camera,
  Video,
  X,
} from "lucide-react";
import { historyStore } from "../services/historyStore";

const DetectionHistoryView = () => {
  const [history, setHistory] = useState(() => historyStore.getHistory());
  const [searchQuery, setSearchQuery] = useState("");
  const [typeFilter, setTypeFilter] = useState("all");
  const [selectedEntry, setSelectedEntry] = useState(null);

  const handleDelete = (id, e) => {
    e.stopPropagation();
    const updated = historyStore.deleteEntry(id);
    setHistory(updated);
    if (selectedEntry?.id === id) setSelectedEntry(null);
  };

  const handleClearAll = () => {
    if (
      window.confirm("Are you sure you want to clear all detection history?")
    ) {
      historyStore.clearHistory();
      setHistory([]);
      setSelectedEntry(null);
    }
  };

  const filteredHistory = history.filter((item) => {
    const matchesType = typeFilter === "all" || item.type === typeFilter;
    const matchesSearch =
      (item.model || "").toLowerCase().includes(searchQuery.toLowerCase()) ||
      (item.weather || "").toLowerCase().includes(searchQuery.toLowerCase()) ||
      (item.type || "").toLowerCase().includes(searchQuery.toLowerCase());
    return matchesType && matchesSearch;
  });

  const getTypeIcon = (type) => {
    switch (type) {
      case "camera":
        return <Camera size={14} color="#f59e0b" />;
      case "video":
        return <Video size={14} color="#c8beaa" />;
      default:
        return <Image size={14} color="#d4af37" />;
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
          background:
            "linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(11, 15, 23, 0.95) 100%)",
          border: "1px solid rgba(56, 189, 248, 0.2)",
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: "16px",
          }}
        >
          <div>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "8px",
                marginBottom: "6px",
              }}
            >
              <span className="badge badge-cyan">
                <History size={12} /> Local Session Audit
              </span>
              <span className="badge badge-green">
                {history.length} Saved Records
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
              Detection History & Logs
            </h1>
            <p
              style={{
                fontSize: "0.85rem",
                color: "var(--text-secondary)",
                maxWidth: "640px",
              }}
            >
              Review past image, camera, and video detection runs with exact
              latencies, class distributions, and high-resolution annotated
              snapshots.
            </p>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
            <button
              onClick={() => historyStore.exportCSV()}
              disabled={history.length === 0}
              className="btn btn-secondary"
              style={{ fontSize: "0.8rem" }}
            >
              <Download size={14} /> Export CSV
            </button>
            <button
              onClick={() => historyStore.exportJSON()}
              disabled={history.length === 0}
              className="btn btn-secondary"
              style={{ fontSize: "0.8rem" }}
            >
              <Download size={14} /> Export JSON
            </button>
            <button
              onClick={handleClearAll}
              disabled={history.length === 0}
              className="btn btn-danger"
              style={{ fontSize: "0.8rem" }}
            >
              <Trash2 size={14} /> Clear Log
            </button>
          </div>
        </div>
      </div>

      {/* Filter Bar */}
      <div
        className="card"
        style={{
          padding: "14px 20px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexWrap: "wrap",
          gap: "12px",
        }}
      >
        {/* Search */}
        <div
          style={{ position: "relative", flex: "1 1 240px", maxWidth: "360px" }}
        >
          <Search
            size={16}
            color="var(--text-muted)"
            style={{
              position: "absolute",
              left: "12px",
              top: "50%",
              transform: "translateY(-50%)",
            }}
          />
          <input
            type="text"
            placeholder="Search by model, weather, or type..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="form-input"
            style={{ width: "100%", paddingLeft: "36px" }}
          />
        </div>

        {/* Type Filter Buttons */}
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          {["all", "image", "camera", "video"].map((t) => (
            <button
              key={t}
              onClick={() => setTypeFilter(t)}
              className={`btn ${typeFilter === t ? "btn-active" : "btn-outline"}`}
              style={{
                padding: "5px 14px",
                fontSize: "0.75rem",
                textTransform: "capitalize",
              }}
            >
              {t === "all" ? "All Types" : t}
            </button>
          ))}
        </div>
      </div>

      {/* History Table / List */}
      <div className="card" style={{ padding: 0, overflow: "hidden" }}>
        <div className="table-container">
          <table className="table">
            <thead>
              <tr>
                <th>Type</th>
                <th>Timestamp</th>
                <th>Objects</th>
                <th>Avg Conf</th>
                <th>Latency</th>
                <th>Weather</th>
                <th>Model</th>
                <th style={{ textAlign: "right" }}>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filteredHistory.length === 0 ? (
                <tr>
                  <td
                    colSpan={8}
                    style={{
                      textAlign: "center",
                      padding: "40px",
                      color: "var(--text-muted)",
                    }}
                  >
                    No detection history recorded yet. Run an image, camera, or
                    video inference to populate logs.
                  </td>
                </tr>
              ) : (
                filteredHistory.map((item) => (
                  <tr
                    key={item.id}
                    onClick={() => setSelectedEntry(item)}
                    style={{ cursor: "pointer" }}
                  >
                    <td>
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: "6px",
                        }}
                      >
                        {getTypeIcon(item.type)}
                        <span
                          style={{
                            textTransform: "capitalize",
                            fontWeight: "600",
                            color: "var(--beige-primary)",
                          }}
                        >
                          {item.type}
                        </span>
                      </div>
                    </td>
                    <td
                      style={{
                        fontSize: "0.8rem",
                        fontFamily: "var(--font-mono)",
                      }}
                    >
                      {new Date(item.timestamp).toLocaleString()}
                    </td>
                    <td>
                      <span className="badge badge-cyan">
                        {item.objectCount} Detections
                      </span>
                    </td>
                    <td
                      style={{
                        fontWeight: "700",
                        color: "#38bdf8",
                        fontFamily: "var(--font-mono)",
                      }}
                    >
                      {(item.avgConfidence * 100).toFixed(1)}%
                    </td>
                    <td
                      style={{
                        fontFamily: "var(--font-mono)",
                        color: "var(--text-secondary)",
                      }}
                    >
                      {item.inferenceTimeMs} ms
                    </td>
                    <td style={{ textTransform: "capitalize" }}>
                      {item.weather}
                    </td>
                    <td
                      style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}
                    >
                      {item.model}
                    </td>
                    <td style={{ textAlign: "right" }}>
                      <button
                        onClick={(e) => handleDelete(item.id, e)}
                        className="btn-outline"
                        style={{
                          padding: "4px 8px",
                          borderRadius: "6px",
                          border: "none",
                          color: "#ef4444",
                        }}
                        title="Delete Entry"
                      >
                        <Trash2 size={14} />
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Detail Modal */}
      {selectedEntry && (
        <div
          onClick={() => setSelectedEntry(null)}
          style={{
            position: "fixed",
            inset: 0,
            backgroundColor: "rgba(0, 0, 0, 0.85)",
            backdropFilter: "blur(10px)",
            zIndex: 1000,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: "20px",
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="card"
            style={{
              width: "100%",
              maxWidth: "680px",
              maxHeight: "90vh",
              overflowY: "auto",
              padding: "24px",
              backgroundColor: "#0a0e17",
              border: "1px solid rgba(56, 189, 248, 0.3)",
              boxShadow: "0 20px 60px rgba(0,0,0,0.8)",
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: "16px",
                borderBottom: "1px solid var(--border-subtle)",
                paddingBottom: "12px",
              }}
            >
              <div
                style={{ display: "flex", alignItems: "center", gap: "8px" }}
              >
                {getTypeIcon(selectedEntry.type)}
                <h3
                  style={{
                    fontSize: "1.1rem",
                    fontWeight: "700",
                    color: "var(--beige-primary)",
                    margin: 0,
                    textTransform: "capitalize",
                  }}
                >
                  {selectedEntry.type} Detection Audit ({selectedEntry.id})
                </h3>
              </div>
              <button
                onClick={() => setSelectedEntry(null)}
                className="btn-outline"
                style={{
                  padding: "4px",
                  border: "none",
                  color: "var(--text-muted)",
                }}
              >
                <X size={18} />
              </button>
            </div>

            {/* Thumbnail Preview */}
            {selectedEntry.thumbnail && (
              <div
                style={{
                  marginBottom: "16px",
                  borderRadius: "10px",
                  overflow: "hidden",
                  backgroundColor: "#000000",
                  textAlign: "center",
                }}
              >
                <img
                  src={selectedEntry.thumbnail}
                  alt="Snapshot"
                  style={{
                    maxWidth: "100%",
                    maxHeight: "340px",
                    objectFit: "contain",
                  }}
                />
              </div>
            )}

            {/* Telemetry Details */}
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(2, 1fr)",
                gap: "10px",
                fontSize: "0.8rem",
                color: "var(--text-secondary)",
              }}
            >
              <div
                style={{
                  padding: "8px 12px",
                  backgroundColor: "rgba(255,255,255,0.03)",
                  borderRadius: "8px",
                }}
              >
                <span
                  style={{
                    color: "var(--text-muted)",
                    display: "block",
                    fontSize: "0.7rem",
                  }}
                >
                  DATE / TIME
                </span>
                <strong style={{ color: "var(--beige-primary)" }}>
                  {new Date(selectedEntry.timestamp).toLocaleString()}
                </strong>
              </div>
              <div
                style={{
                  padding: "8px 12px",
                  backgroundColor: "rgba(255,255,255,0.03)",
                  borderRadius: "8px",
                }}
              >
                <span
                  style={{
                    color: "var(--text-muted)",
                    display: "block",
                    fontSize: "0.7rem",
                  }}
                >
                  OBJECTS DETECTED
                </span>
                <strong style={{ color: "#38bdf8" }}>
                  {selectedEntry.objectCount} Total
                </strong>
              </div>
              <div
                style={{
                  padding: "8px 12px",
                  backgroundColor: "rgba(255,255,255,0.03)",
                  borderRadius: "8px",
                }}
              >
                <span
                  style={{
                    color: "var(--text-muted)",
                    display: "block",
                    fontSize: "0.7rem",
                  }}
                >
                  AVERAGE CONFIDENCE
                </span>
                <strong style={{ color: "var(--beige-primary)" }}>
                  {(selectedEntry.avgConfidence * 100).toFixed(1)}%
                </strong>
              </div>
              <div
                style={{
                  padding: "8px 12px",
                  backgroundColor: "rgba(255,255,255,0.03)",
                  borderRadius: "8px",
                }}
              >
                <span
                  style={{
                    color: "var(--text-muted)",
                    display: "block",
                    fontSize: "0.7rem",
                  }}
                >
                  INFERENCE LATENCY
                </span>
                <strong style={{ color: "var(--beige-primary)" }}>
                  {selectedEntry.inferenceTimeMs} ms
                </strong>
              </div>
              <div
                style={{
                  padding: "8px 12px",
                  backgroundColor: "rgba(255,255,255,0.03)",
                  borderRadius: "8px",
                }}
              >
                <span
                  style={{
                    color: "var(--text-muted)",
                    display: "block",
                    fontSize: "0.7rem",
                  }}
                >
                  WEATHER PROFILE
                </span>
                <strong
                  style={{ color: "var(--beige-primary)", textTransform: "capitalize" }}
                >
                  {selectedEntry.weather}
                </strong>
              </div>
              <div
                style={{
                  padding: "8px 12px",
                  backgroundColor: "rgba(255,255,255,0.03)",
                  borderRadius: "8px",
                }}
              >
                <span
                  style={{
                    color: "var(--text-muted)",
                    display: "block",
                    fontSize: "0.7rem",
                  }}
                >
                  MODEL
                </span>
                <strong style={{ color: "var(--beige-primary)" }}>
                  {selectedEntry.model}
                </strong>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default DetectionHistoryView;
