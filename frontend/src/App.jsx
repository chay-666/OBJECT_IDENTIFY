import React, { useState, useEffect } from "react";
import Header from "./components/Header";

// Views
import OverviewView from "./components/OverviewView";
import CameraDetectionView from "./components/CameraDetectionView";
import ImageDetectionView from "./components/ImageDetectionView";
import VideoDetectionView from "./components/VideoDetectionView";
import ObjectLibraryView from "./components/ObjectLibraryView";
import ThreeDVisualizationView from "./components/ThreeDVisualizationView";
import WeatherRobustnessView from "./components/WeatherRobustnessView";
import ArchitectureView from "./components/ArchitectureView";
import ResultsDashboardView from "./components/ResultsDashboardView";
import SettingsView from "./components/SettingsView";
import DetectionHistoryView from "./components/DetectionHistoryView";

import { apiService } from "./services/api";

function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [systemHealth, setSystemHealth] = useState(null);

  const fetchHealth = async () => {
    try {
      const health = await apiService.checkHealth();
      setSystemHealth(health);
    } catch {
      setSystemHealth({ status: "degraded" });
    }
  };

  useEffect(() => {
    let active = true;
    apiService
      .checkHealth()
      .then((health) => {
        if (active) setSystemHealth(health);
      })
      .catch(() => {
        if (active) setSystemHealth({ status: "degraded" });
      });
    return () => {
      active = false;
    };
  }, []);

  const handleModelChanged = async () => {
    await fetchHealth();
  };

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        flexDirection: "column",
        backgroundColor: "var(--bg-app)",
      }}
    >
      {/* Top Navbar with Menu Bar & Tabs */}
      <Header
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        systemHealth={systemHealth}
      />

      {/* Main Content Viewport */}
      <main style={{ flex: 1, padding: "28px 0 50px 0" }}>
        {activeTab === "overview" && (
          <OverviewView
            setActiveTab={setActiveTab}
            systemHealth={systemHealth}
          />
        )}
        {activeTab === "camera" && <CameraDetectionView />}
        {activeTab === "image" && <ImageDetectionView />}
        {activeTab === "video" && <VideoDetectionView />}
        {activeTab === "library" && <ObjectLibraryView />}
        {activeTab === "3d" && <ThreeDVisualizationView />}
        {activeTab === "weather" && <WeatherRobustnessView />}
        {activeTab === "architecture" && <ArchitectureView />}
        {activeTab === "analytics" && <ResultsDashboardView />}
        {activeTab === "history" && <DetectionHistoryView />}
        {activeTab === "settings" && (
          <SettingsView onModelChanged={handleModelChanged} />
        )}
      </main>
    </div>
  );
}

export default App;
