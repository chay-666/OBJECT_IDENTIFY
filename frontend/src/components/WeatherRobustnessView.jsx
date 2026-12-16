import React, { useState, useEffect } from "react";
import {
  CloudRain,
  Sun,
  CloudFog,
  CloudSnow,
  Moon,
  ShieldCheck,
  Zap,
  AlertTriangle,
  Database,
  Wind,
} from "lucide-react";
import { apiService } from "../services/api";

const WeatherRobustnessView = () => {
  const [metrics, setMetrics] = useState(null);
  const [acdcSummary, setAcdcSummary] = useState(null);
  const [dawnSummary, setDawnSummary] = useState(null);

  useEffect(() => {
    const loadAll = async () => {
      try {
        const data = await apiService.getMetrics();
        setMetrics(data);
      } catch (e) {
        console.warn("Could not load metrics:", e);
      }
      try {
        const acdc = await apiService.getAcdcSummary();
        setAcdcSummary(acdc);
      } catch (e) {
        console.warn("Could not load ACDC summary:", e);
      }
      try {
        const dawn = await apiService.getDawnSummary();
        setDawnSummary(dawn);
      } catch (e) {
        console.warn("Could not load DAWN summary:", e);
      }
    };
    loadAll();
  }, []);


  const weatherBreakdown = metrics?.weather_breakdown || {};
  const domainGen = metrics?.domain_generalization || {};

  const sourceDomains = [
    {
      id: "normal",
      name: "Normal Daylight (Clear)",
      icon: Sun,
      color: "#d4af37",
      description:
        "Ideal visual conditions with standard contrast and sharp focus.",
      enhancementPipeline: "Raw Passthrough (Zero latency overhead)",
    },
    {
      id: "rain",
      name: "Rain / Wet Road",
      icon: CloudRain,
      color: "#d4af37",
      description:
        "Water droplet refraction on lenses and specular road reflections.",
      enhancementPipeline:
        "Bilateral Edge-Preserving Filter + Adaptive Sharpening",
    },
    {
      id: "fog",
      name: "Fog / Mist",
      icon: CloudFog,
      color: "#d4af37",
      description:
        "Atmospheric light scattering creating severe contrast loss.",
      enhancementPipeline:
        "Dark Channel Prior (DCP) Dehazing + Atmospheric Radiance Recovery",
    },
    {
      id: "haze",
      name: "Atmospheric Haze",
      icon: CloudFog,
      color: "#d4af37",
      description:
        "Dust and particulate pollution causing attenuation of high frequencies.",
      enhancementPipeline: "Adaptive CLAHE + Contrast Normalization",
    },
    {
      id: "snow",
      name: "Snow / Blizzard",
      icon: CloudSnow,
      color: "#d4af37",
      description:
        "Snowflake occlusion and bright white glare reducing scene contrast.",
      enhancementPipeline: "Median Snowflake Filter + Low-clip CLAHE",
    },
  ];

  const unseenDomains = [
    {
      id: "night",
      name: "Night / Darkness",
      icon: Moon,
      color: "#27272a",
      description:
        "Extreme low-illumination scenes with localized headlight glare.",
      enhancementPipeline:
        "Non-linear Gamma Correction (γ=1.7) + CLAHE Color Restitution",
    },
    {
      id: "low_light",
      name: "Low Light / Dusk",
      icon: Moon,
      color: "#27272a",
      description:
        "Transitionary twilight illumination with high sensor noise.",
      enhancementPipeline: "Adaptive Gamma Curve (γ=1.4) + LAB Color Contrast",
    },
  ];

  const compoundDomains = [
    {
      id: "rain_fog",
      name: "Rain + Fog",
      icon: CloudRain,
      color: "var(--beige-sand)",
      description: "Simultaneous refraction and light scattering.",
      enhancementPipeline: "DCP + Bilateral",
    },
    {
      id: "night_rain",
      name: "Night + Rain",
      icon: Moon,
      color: "var(--beige-sand)",
      description: "Low illumination combined with wet specular reflections.",
      enhancementPipeline: "Gamma + Bilateral",
    },
    {
      id: "fog_lowlight",
      name: "Fog + Low Light",
      icon: CloudFog,
      color: "var(--beige-sand)",
      description: "Haze attenuation in twilight conditions.",
      enhancementPipeline: "DCP + LAB Contrast",
    },
    {
      id: "rain_haze",
      name: "Rain + Haze",
      icon: CloudRain,
      color: "var(--beige-sand)",
      description: "Precipitation mixed with particulate pollution.",
      enhancementPipeline: "CLAHE + Bilateral",
    },
    {
      id: "blur_rain",
      name: "Motion Blur + Rain",
      icon: CloudRain,
      color: "var(--beige-sand)",
      description: "High-speed object movement with water droplets.",
      enhancementPipeline: "Deblur + Bilateral",
    },
  ];

  const renderDomainCard = (
    p,
    borderTint,
    isUnseen = false,
    isCompound = false,
  ) => {
    const Icon = p.icon;
    const stats = weatherBreakdown[p.id];

    return (
      <div
        key={p.id}
        className="card"
        style={{
          padding: "20px",
          border: `1px solid ${borderTint}`,
          display: "flex",
          flexDirection: "column",
          gap: "12px",
          backgroundColor: "var(--black-card)",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "flex-start",
            justifyContent: "space-between",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
            <div
              style={{
                padding: "8px",
                borderRadius: "8px",
                backgroundColor: "rgba(0,0,0,0.04)",
              }}
            >
              <Icon size={20} color={p.color} />
            </div>
            <h3
              style={{
                fontSize: "1.05rem",
                fontWeight: "700",
                color: "var(--beige-primary)",
                margin: 0,
              }}
            >
              {p.name}
            </h3>
          </div>
          {isUnseen && !isCompound && (
            <span
              className="badge badge-charcoal"
              style={{ fontSize: "0.65rem" }}
            >
              <AlertTriangle size={10} /> Never seen during training
            </span>
          )}
          {isCompound && (
            <span
              className="badge"
              style={{
                fontSize: "0.65rem",
                backgroundColor: "#e4e4e7",
                color: "#3f3f46",
                border: "1px solid #d4d4d8",
              }}
            >
              <Zap size={10} /> Compound unseen conditions
            </span>
          )}
        </div>

        <p
          style={{
            fontSize: "0.85rem",
            color: "var(--text-secondary)",
            lineHeight: 1.5,
            margin: 0,
          }}
        >
          {p.description}
        </p>

        <div
          style={{
            padding: "10px",
            borderRadius: "8px",
            backgroundColor: "var(--black-surface)",
            border: "1px solid var(--border-subtle)",
          }}
        >
          <span
            style={{
              fontSize: "0.7rem",
              fontWeight: "700",
              color: "var(--text-muted)",
              textTransform: "uppercase",
              display: "block",
              marginBottom: "4px",
            }}
          >
            Enhancement Pipeline
          </span>
          <span
            style={{
              fontSize: "0.8rem",
              color: "var(--beige-primary)",
              fontFamily: "var(--font-mono)",
            }}
          >
            {p.enhancementPipeline}
          </span>
        </div>

        <div style={{ display: "flex", gap: "12px", marginTop: "4px" }}>
          {stats ? (
            <>
              <div style={{ flex: 1 }}>
                <span
                  style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}
                >
                  mAP
                </span>
                <div
                  style={{
                    fontSize: "1rem",
                    fontWeight: "700",
                    color: "var(--beige-primary)",
                  }}
                >
                  {stats.mAP != null ? `${(stats.mAP * 100).toFixed(1)}%` : "N/A"}
                </div>
              </div>
              <div style={{ flex: 1 }}>
                <span
                  style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}
                >
                  AP_Tiny
                </span>
                <div
                  style={{
                    fontSize: "1rem",
                    fontWeight: "700",
                    color: "#d4af37",
                  }}
                >
                  {stats.ap_tiny != null ? `${(stats.ap_tiny * 100).toFixed(1)}%` : "N/A"}
                </div>
              </div>
              <div style={{ flex: 1 }}>
                <span
                  style={{ fontSize: "0.7rem", color: "var(--text-muted)" }}
                >
                  Recall
                </span>
                <div
                  style={{
                    fontSize: "1rem",
                    fontWeight: "700",
                    color: "var(--beige-primary)",
                  }}
                >
                  {stats.recall != null ? `${(stats.recall * 100).toFixed(1)}%` : "N/A"}
                </div>
              </div>
            </>
          ) : (
            <div
              style={{ width: "100%", textAlign: "center", padding: "8px 0" }}
            >
              <span
                style={{
                  fontSize: "0.8rem",
                  color: "var(--text-muted)",
                  fontStyle: "italic",
                }}
              >
                NOT EVALUATED
              </span>
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <div
      style={{
        maxWidth: "1440px",
        margin: "0 auto",
        padding: "0 20px",
        display: "flex",
        flexDirection: "column",
        gap: "28px",
      }}
    >
      {/* Header Banner */}
      <div
        className="card"
        style={{
          padding: "28px 32px",
          background: "var(--black-card)",
          border: "1px solid var(--gold-border)",
        }}
      >
        <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <span className="badge badge-gold">
              <CloudRain size={12} /> Domain Generalization
            </span>
            <span className="badge badge-charcoal">
              <ShieldCheck size={12} /> Weather-Invariant Features
            </span>
          </div>
          <h1
            style={{
              fontSize: "1.75rem",
              fontWeight: "800",
              color: "var(--beige-primary)",
              letterSpacing: "-0.5px",
              margin: "4px 0",
            }}
          >
            Weather Domain Generalization
          </h1>
          <p
            style={{
              fontSize: "0.9rem",
              color: "var(--text-secondary)",
              maxWidth: "780px",
              lineHeight: 1.6,
            }}
          >
            Autonomous perception systems fail in unseen extreme weather. Our
            architecture learns weather-invariant features via
            domain-adversarial training, generalizing to novel and compound
            weather conditions without explicit target-domain supervision.
          </p>
        </div>
      </div>

      {/* ACDC Dataset Integration Status */}
      <div
        className="card"
        style={{
          padding: "20px 24px",
          background: "var(--black-card)",
          border: "1px solid var(--gold-border)",
          display: "flex",
          flexDirection: "column",
          gap: "14px",
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
            <div style={{ padding: "8px", borderRadius: "8px", background: "#d4af3715" }}>
              <Database size={20} color="#d4af37" />
            </div>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <h3 style={{ margin: 0, fontSize: "1.1rem", fontWeight: "700", color: "var(--beige-primary)" }}>
                  ACDC Adverse Weather Dataset
                </h3>
                <span style={{ fontSize: "0.7rem", padding: "2px 8px", borderRadius: "6px", background: "#10b98120", color: "#059669", fontWeight: "700" }}>
                  CONNECTED
                </span>
              </div>
              <p style={{ margin: "2px 0 0", fontSize: "0.8rem", color: "#71717a" }}>
                Source Archive: <code style={{ background: "var(--black-surface)", padding: "2px 6px", borderRadius: "4px" }}>{acdcSummary?.archive_path || "data/processed"}</code>
              </p>
            </div>
          </div>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: "1.25rem", fontWeight: "800", color: "#d4af37" }}>
              {acdcSummary?.total_archive_images ? `${acdcSummary.total_archive_images.toLocaleString()} Images` : "8,012 Images"}
            </div>
            <div style={{ fontSize: "0.75rem", color: "#71717a" }}>Full HD (1920×1080) Driving Scenes</div>
          </div>
        </div>

        {/* Condition Badges */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))", gap: "10px" }}>
          {[
            { name: "Fog / Mist", count: "1,000 images", sub: "400 train · 100 val · 500 test", icon: CloudFog },
            { name: "Night / Low-Light", count: "1,006 images", sub: "400 train · 106 val · 500 test", icon: Moon },
            { name: "Rain / Wet Road", count: "1,000 images", sub: "400 train · 100 val · 500 test", icon: CloudRain },
            { name: "Snow / Glare", count: "1,000 images", sub: "400 train · 100 val · 500 test", icon: CloudSnow },
            { name: "Normal Reference", count: "4,006 images", sub: "Corresponding Clear Daylight", icon: Sun },
          ].map((item, idx) => {
            const Icon = item.icon;
            return (
              <div
                key={idx}
                style={{
                  padding: "10px 14px",
                  borderRadius: "8px",
                  background: "var(--black-surface)",
                  border: "1px solid var(--beige-border)",
                  display: "flex",
                  alignItems: "center",
                  gap: "10px",
                }}
              >
                <Icon size={16} color="#d4af37" />
                <div>
                  <div style={{ fontSize: "0.82rem", fontWeight: "700", color: "var(--beige-primary)" }}>{item.name}</div>
                  <div style={{ fontSize: "0.72rem", color: "#9a7b1c", fontWeight: "600" }}>{item.count}</div>
                  <div style={{ fontSize: "0.68rem", color: "#a1a1aa" }}>{item.sub}</div>
                </div>
              </div>
            );
          })}
        </div>

        {acdcSummary?.processed_splits && (
          <div style={{ display: "flex", alignItems: "center", gap: "16px", paddingTop: "8px", borderTop: "1px solid var(--beige-border)", fontSize: "0.78rem", color: "var(--beige-sand)" }}>
            <span style={{ fontWeight: "700", color: "var(--beige-primary)" }}>Ingested in data/processed:</span>
            <span>Train: <strong>{acdcSummary.processed_splits.train || 0}</strong></span>
            <span>Val: <strong>{acdcSummary.processed_splits.val || 0}</strong></span>
            <span>Test: <strong>{acdcSummary.processed_splits.test || 0}</strong></span>
            <span style={{ marginLeft: "auto", color: "#059669", fontWeight: "600" }}>✓ YOLO Format Labels Generated</span>
          </div>
        )}
      </div>

      {/* DAWN Adverse Weather Dataset Card */}
      <div
        className="card"
        style={{
          padding: "20px 24px",
          background: "var(--black-card)",
          border: "1px solid var(--amber-border)",
          display: "flex",
          flexDirection: "column",
          gap: "14px",
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
            <div style={{ padding: "8px", borderRadius: "8px", background: "rgba(245, 158, 11, 0.15)" }}>
              <Wind size={20} color="#f59e0b" />
            </div>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <h3 style={{ margin: 0, fontSize: "1.1rem", fontWeight: "700", color: "var(--beige-primary)" }}>
                  DAWN Adverse Weather Dataset
                </h3>
                <span style={{ fontSize: "0.7rem", padding: "2px 8px", borderRadius: "6px", background: "rgba(245, 158, 11, 0.20)", color: "#f59e0b", fontWeight: "700" }}>
                  {dawnSummary?.ingested ? "INGESTED & TRAINED" : "CONNECTED"}
                </span>
                <span style={{ fontSize: "0.68rem", padding: "2px 6px", borderRadius: "4px", background: "rgba(212, 175, 55, 0.15)", color: "#d4af37", fontWeight: "600" }}>
                  Reversible Clean Manifest
                </span>
              </div>
              <p style={{ margin: "2px 0 0", fontSize: "0.8rem", color: "var(--beige-sand)" }}>
                Source Archive: <code style={{ background: "var(--black-surface)", padding: "2px 6px", borderRadius: "4px" }}>{dawnSummary?.source || "data/external/dawn"}</code>
              </p>
            </div>
          </div>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: "1.25rem", fontWeight: "800", color: "#f59e0b" }}>
              {dawnSummary?.total_images ? `${dawnSummary.total_images.toLocaleString()} Images` : "1,027 Images"}
            </div>
            <div style={{ fontSize: "0.75rem", color: "var(--beige-sand)" }}>7,846 Objects · 56.6% Small/Tiny/Micro</div>
          </div>
        </div>

        {/* Condition Breakdown */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))", gap: "10px" }}>
          {[
            { name: "Fog / Mist", count: `${dawnSummary?.by_condition?.fog || 300} images`, sub: "240 train · 60 val", icon: CloudFog },
            { name: "Rain / Wet Road", count: `${dawnSummary?.by_condition?.rain || 200} images`, sub: "160 train · 40 val", icon: CloudRain },
            { name: "Sandstorm / Dust", count: `${dawnSummary?.by_condition?.sand || 322} images`, sub: "258 train · 64 val", icon: Wind },
            { name: "Snow / Blizzard", count: `${dawnSummary?.by_condition?.snow || 204} images`, sub: "165 train · 39 val", icon: CloudSnow },
          ].map((item, idx) => {
            const Icon = item.icon;
            return (
              <div
                key={idx}
                style={{
                  padding: "10px 14px",
                  borderRadius: "8px",
                  background: "var(--black-surface)",
                  border: "1px solid var(--beige-border)",
                  display: "flex",
                  alignItems: "center",
                  gap: "10px",
                }}
              >
                <Icon size={16} color="#f59e0b" />
                <div>
                  <div style={{ fontSize: "0.82rem", fontWeight: "700", color: "var(--beige-primary)" }}>{item.name}</div>
                  <div style={{ fontSize: "0.72rem", color: "#f59e0b", fontWeight: "600" }}>{item.count}</div>
                  <div style={{ fontSize: "0.68rem", color: "var(--beige-sand)" }}>{item.sub}</div>
                </div>
              </div>
            );
          })}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "16px", paddingTop: "8px", borderTop: "1px solid var(--beige-border)", fontSize: "0.78rem", color: "var(--beige-sand)" }}>
          <span style={{ fontWeight: "700", color: "var(--beige-primary)" }}>Autonomous Driving Taxonomy:</span>
          <span>Cars, Trucks, Buses, Vans, Pedestrians, Bicycles, Motorcycles</span>
          <span style={{ marginLeft: "auto", color: "#22c55e", fontWeight: "600" }}>✓ Un-import Support: python scripts/ingest_dawn.py --clean</span>
        </div>
      </div>

      {/* A. Source Domains */}
      <div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            marginBottom: "16px",
          }}
        >
          <span
            className="badge badge-gold"
            style={{ fontSize: "0.8rem", padding: "6px 12px" }}
          >
            Source Domains (Training)
          </span>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
            gap: "16px",
          }}
        >
          {sourceDomains.map((p) =>
            renderDomainCard(p, "rgba(212, 175, 55, 0.3)", false, false),
          )}
        </div>
      </div>

      {/* B. Unseen Domains */}
      <div>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            marginBottom: "16px",
          }}
        >
          <span
            className="badge badge-charcoal"
            style={{ fontSize: "0.8rem", padding: "6px 12px" }}
          >
            Unseen Domains (Evaluation Only)
          </span>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
            gap: "16px",
          }}
        >
          {unseenDomains.map((p) =>
            renderDomainCard(p, "rgba(39, 39, 42, 0.2)", true, false),
          )}
        </div>
      </div>

      {/* C. Compound Domains */}
      <div>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "10px",
            marginBottom: "16px",
          }}
        >
          <span
            className="badge"
            style={{
              fontSize: "0.8rem",
              padding: "6px 12px",
              backgroundColor: "#e4e4e7",
              color: "#3f3f46",
              border: "1px solid #d4d4d8",
            }}
          >
            Compound Domains (Evaluation Only)
          </span>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
            gap: "16px",
          }}
        >
          {compoundDomains.map((p) =>
            renderDomainCard(p, "rgba(212, 212, 216, 0.8)", true, true),
          )}
        </div>
      </div>

      {/* Domain Generalization Comparison Summary */}
      <div
        className="card"
        style={{
          padding: "24px",
          backgroundColor: "var(--black-card)",
          border: "1px solid var(--gold-border)",
        }}
      >
        <h2
          style={{
            fontSize: "1.2rem",
            fontWeight: "800",
            color: "var(--beige-primary)",
            marginBottom: "16px",
          }}
        >
          Domain Generalization Comparison
        </h2>

        {domainGen && (domainGen?.seen_weather_avg?.map_50 != null || domainGen?.unseen_weather_avg?.map_50 != null) ? (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(250px, 1fr))",
              gap: "16px",
            }}
          >
            <div
              style={{
                padding: "16px",
                borderRadius: "12px",
                border: "1px solid rgba(212, 175, 55, 0.3)",
                backgroundColor: "var(--black-surface)",
              }}
            >
              <span
                style={{
                  fontSize: "0.85rem",
                  fontWeight: "700",
                  color: "#d4af37",
                  textTransform: "uppercase",
                }}
              >
                Seen Average
              </span>
              <div
                style={{
                  marginTop: "8px",
                  display: "flex",
                  flexDirection: "column",
                  gap: "4px",
                }}
              >
                <div
                  style={{ display: "flex", justifyContent: "space-between" }}
                >
                  <span
                    style={{
                      fontSize: "0.85rem",
                      color: "var(--text-secondary)",
                    }}
                  >
                    mAP
                  </span>
                  <span
                    style={{
                      fontSize: "0.85rem",
                      fontWeight: "700",
                      color: "var(--beige-primary)",
                    }}
                  >
                    {domainGen?.seen_weather_avg?.map_50 != null ? `${(domainGen.seen_weather_avg.map_50 * 100).toFixed(1)}%` : "N/A"}
                  </span>
                </div>
                <div
                  style={{ display: "flex", justifyContent: "space-between" }}
                >
                  <span
                    style={{
                      fontSize: "0.85rem",
                      color: "var(--text-secondary)",
                    }}
                  >
                    AP_Tiny
                  </span>
                  <span
                    style={{
                      fontSize: "0.85rem",
                      fontWeight: "700",
                      color: "var(--beige-primary)",
                    }}
                  >
                    {domainGen?.seen_weather_avg?.ap_tiny != null ? `${(domainGen.seen_weather_avg.ap_tiny * 100).toFixed(1)}%` : "N/A"}
                  </span>
                </div>
              </div>
            </div>

            <div
              style={{
                padding: "16px",
                borderRadius: "12px",
                border: "1px solid var(--amber-border)",
                backgroundColor: "var(--black-surface)",
              }}
            >
              <span
                style={{
                  fontSize: "0.85rem",
                  fontWeight: "700",
                  color: "var(--amber-bright)",
                  textTransform: "uppercase",
                }}
              >
                Unseen Average
              </span>
              <div
                style={{
                  marginTop: "8px",
                  display: "flex",
                  flexDirection: "column",
                  gap: "4px",
                }}
              >
                <div
                  style={{ display: "flex", justifyContent: "space-between" }}
                >
                  <span
                    style={{
                      fontSize: "0.85rem",
                      color: "var(--text-secondary)",
                    }}
                  >
                    mAP
                  </span>
                  <span
                    style={{
                      fontSize: "0.85rem",
                      fontWeight: "700",
                      color: "var(--beige-primary)",
                    }}
                  >
                    {domainGen?.unseen_weather_avg?.map_50 != null ? `${(domainGen.unseen_weather_avg.map_50 * 100).toFixed(1)}%` : "N/A"}
                  </span>
                </div>
                <div
                  style={{ display: "flex", justifyContent: "space-between" }}
                >
                  <span
                    style={{
                      fontSize: "0.85rem",
                      color: "var(--text-secondary)",
                    }}
                  >
                    AP_Tiny
                  </span>
                  <span
                    style={{
                      fontSize: "0.85rem",
                      fontWeight: "700",
                      color: "var(--beige-primary)",
                    }}
                  >
                    {domainGen?.unseen_weather_avg?.ap_tiny != null ? `${(domainGen.unseen_weather_avg.ap_tiny * 100).toFixed(1)}%` : "N/A"}
                  </span>
                </div>
              </div>
            </div>

            <div
              style={{
                padding: "16px",
                borderRadius: "12px",
                border: "1px solid var(--beige-border)",
                backgroundColor: "var(--black-surface)",
              }}
            >
              <span
                style={{
                  fontSize: "0.85rem",
                  fontWeight: "700",
                  color: "var(--beige-sand)",
                  textTransform: "uppercase",
                }}
              >
                Compound Average
              </span>
              <div
                style={{
                  marginTop: "8px",
                  display: "flex",
                  flexDirection: "column",
                  gap: "4px",
                }}
              >
                <div
                  style={{ display: "flex", justifyContent: "space-between" }}
                >
                  <span
                    style={{
                      fontSize: "0.85rem",
                      color: "var(--text-secondary)",
                    }}
                  >
                    mAP
                  </span>
                  <span
                    style={{
                      fontSize: "0.85rem",
                      fontWeight: "700",
                      color: "var(--beige-primary)",
                    }}
                  >
                    {domainGen?.compound_weather_avg?.map_50 != null ? `${(domainGen.compound_weather_avg.map_50 * 100).toFixed(1)}%` : "N/A"}
                  </span>
                </div>
                <div
                  style={{ display: "flex", justifyContent: "space-between" }}
                >
                  <span
                    style={{
                      fontSize: "0.85rem",
                      color: "var(--text-secondary)",
                    }}
                  >
                    AP_Tiny
                  </span>
                  <span
                    style={{
                      fontSize: "0.85rem",
                      fontWeight: "700",
                      color: "var(--beige-primary)",
                    }}
                  >
                    {domainGen?.compound_weather_avg?.ap_tiny != null ? `${(domainGen.compound_weather_avg.ap_tiny * 100).toFixed(1)}%` : "N/A"}
                  </span>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div
            style={{
              padding: "24px",
              textAlign: "center",
              backgroundColor: "var(--black-surface)",
              borderRadius: "12px",
            }}
          >
            <span
              style={{
                fontSize: "0.9rem",
                color: "var(--text-muted)",
                fontStyle: "italic",
              }}
            >
              NOT EVALUATED — Run scripts/run_experiment.py
            </span>
          </div>
        )}
      </div>
    </div>
  );
};

export default WeatherRobustnessView;
