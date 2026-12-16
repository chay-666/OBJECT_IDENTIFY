import React, { useState, useEffect, useRef } from "react";
import {
  Camera,
  Image,
  Video,
  Layers,
  BarChart2,
  Cpu,
  Tag,
  Menu,
  ChevronDown,
  ShieldCheck,
  CloudRain,
  Settings,
  LayoutDashboard,
  Clock,
} from "lucide-react";

const Header = ({ activeTab, setActiveTab, systemHealth }) => {
  const [isMenuOpen, setIsMenuOpen] = useState(false);
  const menuRef = useRef(null);

  // Features organized inside the Menu dropdown
  const menuItems = [
    {
      id: "library",
      label: "Supported Classes",
      icon: Tag,
      badge: `${systemHealth?.classes || 600}+`,
    },
    { id: "3d", label: "3D Spatial Scene", icon: Layers, badge: "Interactive" },
    {
      id: "weather",
      label: "Weather Robustness",
      icon: CloudRain,
      badge: "10 Profiles",
    },
    {
      id: "architecture",
      label: "Architecture & Pipeline",
      icon: Cpu,
      badge: "SAHI+YOLO",
    },
    {
      id: "analytics",
      label: "Results & Benchmark",
      icon: BarChart2,
      badge: "Analytics",
    },
    {
      id: "history",
      label: "Detection History",
      icon: Clock,
      badge: "Session Log",
    },
    {
      id: "settings",
      label: "Model Settings",
      icon: Settings,
      badge: "Switch Model",
    },
  ];

  // Primary Navigation Tabs
  const primaryTabs = [
    { id: "overview", label: "Overview", icon: LayoutDashboard },
    { id: "camera", label: "Live Camera", icon: Camera },
    { id: "image", label: "Image", icon: Image },
    { id: "video", label: "Video", icon: Video },
  ];

  const activeMenuItem = menuItems.find((m) => m.id === activeTab);
  const isMenuContentActive = Boolean(activeMenuItem);

  // Close menu on click outside
  useEffect(() => {
    const handleClickOutside = (e) => {
      if (menuRef.current && !menuRef.current.contains(e.target)) {
        setIsMenuOpen(false);
      }
    };
    const handleEscape = (e) => {
      if (e.key === "Escape") setIsMenuOpen(false);
    };

    if (isMenuOpen) {
      document.addEventListener("mousedown", handleClickOutside);
      document.addEventListener("keydown", handleEscape);
    }
    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
      document.removeEventListener("keydown", handleEscape);
    };
  }, [isMenuOpen]);

  const selectTab = (id) => {
    setActiveTab(id);
    setIsMenuOpen(false);
  };

  return (
    <header
      style={{
        position: "sticky",
        top: 0,
        zIndex: 100,
        backgroundColor: "rgba(9, 9, 12, 0.92)",
        backdropFilter: "blur(24px)",
        WebkitBackdropFilter: "blur(24px)",
        borderBottom: "1px solid rgba(212, 175, 55, 0.25)",
        padding: "0 24px",
        height: "64px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        boxShadow: "0 4px 20px rgba(0, 0, 0, 0.6), 0 0 15px rgba(212, 175, 55, 0.08)",
      }}
    >
      {/* Left: Brand Logo & Menu Dropdown */}
      <div style={{ display: "flex", alignItems: "center", gap: "14px" }}>
        <div
          onClick={() => setActiveTab("overview")}
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            cursor: "pointer",
          }}
        >
          <div
            style={{
              width: "34px",
              height: "34px",
              borderRadius: "9px",
              background: "linear-gradient(135deg, #f7df8d 0%, #d4af37 50%, #b8962e 100%)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              boxShadow: "0 2px 12px rgba(212, 175, 55, 0.4)",
            }}
          >
            <ShieldCheck size={20} color="#09090c" />
          </div>
          <div style={{ display: "flex", flexDirection: "column" }}>
            <span
              style={{
                fontSize: "1.05rem",
                fontWeight: "800",
                color: "var(--beige-primary)",
                letterSpacing: "-0.3px",
                lineHeight: 1.2,
              }}
            >
              AeroVision <span style={{ color: "var(--gold-bright)" }}>AI</span>
            </span>
            <span style={{ fontSize: "0.65rem", color: "var(--amber-bright)", fontWeight: "700", letterSpacing: "0.5px" }}>
              ADVERSE WEATHER TINY DETECTOR
            </span>
          </div>
        </div>

        {/* Menu Dropdown Button */}
        <div style={{ position: "relative" }} ref={menuRef}>
          <button
            onClick={() => setIsMenuOpen(!isMenuOpen)}
            className={`btn ${isMenuContentActive || isMenuOpen ? "btn-active" : "btn-secondary"}`}
            style={{
              padding: "6px 14px",
              fontSize: "0.82rem",
              borderRadius: "8px",
            }}
          >
            <Menu
              size={15}
              color={isMenuContentActive ? "var(--gold-bright)" : "var(--beige-sand)"}
            />
            <span style={{ fontWeight: "600" }}>
              {isMenuContentActive ? activeMenuItem.label : "Menu"}
            </span>
            <ChevronDown
              size={13}
              style={{
                transform: isMenuOpen ? "rotate(180deg)" : "none",
                transition: "transform 0.15s ease",
              }}
            />
          </button>

          {/* Dropdown Menu Panel */}
          {isMenuOpen && (
            <div className="menu-dropdown">
              <div
                style={{
                  padding: "6px 10px 4px 10px",
                  fontSize: "0.7rem",
                  fontWeight: "700",
                  color: "var(--amber-bright)",
                  textTransform: "uppercase",
                  letterSpacing: "0.6px",
                }}
              >
                System Capabilities
              </div>

              {menuItems.map((item) => {
                const Icon = item.icon;
                const isActive = activeTab === item.id;

                return (
                  <button
                    key={item.id}
                    onClick={() => selectTab(item.id)}
                    className={`menu-item ${isActive ? "active" : ""}`}
                  >
                    <Icon size={16} color={isActive ? "var(--gold-bright)" : "var(--beige-sand)"} />
                    <span
                      style={{ flex: 1, fontWeight: isActive ? "700" : "500", color: isActive ? "var(--gold-bright)" : "var(--beige-almond)" }}
                    >
                      {item.label}
                    </span>
                    {item.badge && (
                      <span
                        style={{
                          fontSize: "0.68rem",
                          padding: "2px 7px",
                          borderRadius: "6px",
                          backgroundColor: isActive ? "rgba(212, 175, 55, 0.25)" : "rgba(255, 255, 255, 0.08)",
                          color: isActive ? "var(--gold-bright)" : "var(--beige-sand)",
                          border: `1px solid ${isActive ? "var(--gold-border)" : "transparent"}`,
                          fontWeight: "700",
                        }}
                      >
                        {item.badge}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Center: Primary Navigation Tabs */}
      <nav
        style={{
          display: "flex",
          alignItems: "center",
          gap: "4px",
          backgroundColor: "rgba(0, 0, 0, 0.55)",
          padding: "4px 6px",
          borderRadius: "12px",
          border: "1px solid var(--gold-border)",
          boxShadow: "0 2px 10px rgba(0, 0, 0, 0.4)",
        }}
      >
        {primaryTabs.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;

          return (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "7px",
                padding: "7px 16px",
                borderRadius: "9px",
                border: isActive ? "1px solid var(--gold-primary)" : "1px solid transparent",
                backgroundColor: isActive ? "#09090c" : "transparent",
                color: isActive ? "var(--gold-bright)" : "var(--beige-sand)",
                fontSize: "0.85rem",
                fontWeight: isActive ? "700" : "500",
                cursor: "pointer",
                boxShadow: isActive ? "0 0 14px rgba(212, 175, 55, 0.3)" : "none",
                transition: "all 0.18s ease",
              }}
            >
              <Icon size={15} color={isActive ? "var(--amber-bright)" : "currentColor"} />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Right: Model Status Badge */}
      <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
        <button
          onClick={() => setActiveTab("settings")}
          className="btn-secondary"
          style={{
            display: "flex",
            alignItems: "center",
            gap: "7px",
            padding: "6px 14px",
            borderRadius: "9px",
            fontSize: "0.78rem",
            border: "1px solid var(--gold-border)",
            background: "rgba(16, 16, 21, 0.8)",
            color: "var(--beige-almond)",
          }}
          title="Active Model Checkpoint"
        >
          <span
            style={{
              width: "7px",
              height: "7px",
              borderRadius: "50%",
              backgroundColor:
                systemHealth?.status === "healthy" ? "#22c55e" : "#f59e0b",
              boxShadow: `0 0 8px ${systemHealth?.status === "healthy" ? "#22c55e" : "#f59e0b"}`,
            }}
          />
          <span
            style={{
              maxWidth: "140px",
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
              fontWeight: "700",
              color: "var(--gold-bright)",
            }}
          >
            {systemHealth?.model_name || "YOLO AI"}
          </span>
        </button>
      </div>
    </header>
  );
};

export default Header;
