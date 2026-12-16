const STORAGE_KEY = "aero_vision_detection_history_v1";
const MAX_HISTORY_ITEMS = 100;

export const historyStore = {
  getHistory() {
    try {
      const data = localStorage.getItem(STORAGE_KEY);
      return data ? JSON.parse(data) : [];
    } catch (e) {
      console.error("Failed to load detection history:", e);
      return [];
    }
  },

  addEntry(entry) {
    try {
      const current = this.getHistory();
      const newEntry = {
        id: "det_" + Date.now() + "_" + Math.random().toString(36).substr(2, 5),
        timestamp: new Date().toISOString(),
        type: entry.type || "image", // 'image' | 'camera' | 'video'
        weather: entry.weather || "auto",
        enhancement: entry.enhancement || "auto",
        objectCount: entry.objectCount || 0,
        avgConfidence: entry.avgConfidence || 0,
        inferenceTimeMs: entry.inferenceTimeMs || 0,
        model: entry.model || "YOLOv8",
        detectionsSummary: entry.detectionsSummary || {},
        thumbnail: entry.thumbnail || null, // Base64 thumbnail if available
        details: entry.details || null,
      };

      const updated = [newEntry, ...current].slice(0, MAX_HISTORY_ITEMS);
      localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
      return newEntry;
    } catch (e) {
      console.error("Failed to save detection entry:", e);
      return null;
    }
  },

  deleteEntry(id) {
    try {
      const current = this.getHistory();
      const updated = current.filter((item) => item.id !== id);
      localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
      return updated;
    } catch (e) {
      console.error("Failed to delete history entry:", e);
      return [];
    }
  },

  clearHistory() {
    try {
      localStorage.removeItem(STORAGE_KEY);
      return [];
    } catch (e) {
      console.error("Failed to clear history:", e);
      return [];
    }
  },

  exportJSON() {
    const data = this.getHistory();
    const blob = new Blob([JSON.stringify(data, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `detection_history_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  },

  exportCSV() {
    const data = this.getHistory();
    if (data.length === 0) return;

    const headers = [
      "ID",
      "Timestamp",
      "Type",
      "Weather",
      "Objects",
      "Avg Confidence (%)",
      "Latency (ms)",
      "Model",
    ];
    const rows = data.map((d) => [
      d.id,
      d.timestamp,
      d.type,
      d.weather,
      d.objectCount,
      (d.avgConfidence * 100).toFixed(1),
      d.inferenceTimeMs,
      `"${d.model}"`,
    ]);

    const csvContent = [
      headers.join(","),
      ...rows.map((r) => r.join(",")),
    ].join("\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `detection_history_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  },
};
