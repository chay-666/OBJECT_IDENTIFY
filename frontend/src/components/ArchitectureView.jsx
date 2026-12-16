import React, { useState, useEffect } from "react";
import {
  Cpu,
  Layers,
  ShieldCheck,
  ArrowDown,
  Filter,
} from "lucide-react";
import { apiService } from "../services/api";

const ArchitectureView = () => {
  const [modelInfo, setModelInfo] = useState(null);

  useEffect(() => {
    const loadData = async () => {
      try {
        const mInfo = await apiService.getModelInfo().catch(() => null);
        setModelInfo(mInfo);
      } catch (e) {
        console.warn("Could not load architecture metadata:", e);
      }
    };
    loadData();
  }, []);

  const pipelineSteps = [
    {
      id: 1,
      title: "1. Source Weather Domains",
      desc: "Normal, Rain, Fog, Haze — source domains with annotations for supervised training",
      badge: "Training Data",
      color: "#d4af37",
    },
    {
      id: 2,
      title: "2. Weather Augmentation",
      desc: "Synthetic weather effects applied during training for diversity",
      badge: "Degradation",
      color: "#f59e0b",
    },
    {
      id: 3,
      title: "3. Shared YOLO + SPD-Conv Backbone",
      desc: "Space-to-Depth Convolution preserves sub-16px spatial details during strided downsampling",
      badge: "SPD-Conv Backbone",
      color: "#d4af37",
    },
    {
      id: 4,
      title: "4. P2 / Scale-Aware Feature Pyramid",
      desc: "4 detection heads: P2(stride 4), P3(stride 8), P4(stride 16), P5(stride 32) — preserving 4× spatial resolution for tiny objects",
      badge: "P2 Stride-4",
      color: "#b8962e",
    },
    {
      id: 5,
      title: "5. Detection Head → Scale-Aware Loss",
      desc: "Scale-aware bounding box regression and classification across all 4 feature scales",
      badge: "CIoU + DFL + NWD",
      color: "#f59e0b",
    },
  ];

  const postBranchSteps = [
    {
      id: 6,
      title: "6. Combined Training Loss",
      desc: "L = L_detection + α × L_domain_adversarial — α warms up over training",
      badge: "Multi-Task",
      color: "#d4af37",
    },
    {
      id: 7,
      title: "7. Adaptive SAHI Tiled Inference + Seam-Aware WBF",
      desc: "Adaptive micro-zoom tiles with salience protection, seam-aware Weighted Box Fusion, and Soft-NMS",
      badge: "Inference",
      color: "#c8beaa",
    },
    {
      id: 8,
      title: "8. Evaluation",
      desc: "Seen weather (source domains) + Unseen weather (night, low light) + Compound weather (rain+fog, night+rain, etc.)",
      badge: "Domain Generalization",
      color: "#d4af37",
    },
  ];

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
              <Cpu size={12} /> Neural Architecture
            </span>
            <span className="badge badge-charcoal">
              <ShieldCheck size={12} /> End-to-End Pipeline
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
            System Pipeline & Model Architecture
          </h1>
          <p
            style={{
              fontSize: "0.85rem",
              color: "var(--text-secondary)",
              maxWidth: "680px",
            }}
          >
            Comprehensive architectural breakdown of our adverse-weather object
            detection pipeline combining domain-adversarial learning, SAHI
            tiling, and YOLO feature extraction.
          </p>
        </div>
      </div>

      {/* Model Metadata Cards */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
          gap: "14px",
        }}
      >
        <div className="card" style={{ padding: "16px 20px" }}>
          <span
            style={{
              fontSize: "0.7rem",
              color: "var(--beige-sand)",
              textTransform: "uppercase",
              fontWeight: "700",
            }}
          >
            Active Checkpoint
          </span>
          <div
            style={{
              fontSize: "1.1rem",
              fontWeight: "700",
              color: "var(--gold-bright)",
              marginTop: "2px",
            }}
          >
            {modelInfo?.model_name || "Loading Model..."}
          </div>
          <span style={{ fontSize: "0.72rem", color: "var(--amber-bright)" }}>
            {modelInfo?.num_classes || 0} Target Classes
          </span>
        </div>

        <div className="card" style={{ padding: "16px 20px" }}>
          <span
            style={{
              fontSize: "0.7rem",
              color: "var(--beige-sand)",
              textTransform: "uppercase",
              fontWeight: "700",
            }}
          >
            Execution Device
          </span>
          <div
            style={{
              fontSize: "1.1rem",
              fontWeight: "700",
              color: "var(--beige-primary)",
              marginTop: "2px",
            }}
          >
            {modelInfo?.device || "CPU"} Mode
          </div>
          <span style={{ fontSize: "0.72rem", color: "var(--gold-primary)" }}>
            PyTorch Tensor Engine
          </span>
        </div>

        <div className="card" style={{ padding: "16px 20px" }}>
          <span
            style={{
              fontSize: "0.7rem",
              color: "var(--beige-sand)",
              textTransform: "uppercase",
              fontWeight: "700",
            }}
          >
            Input Resolution
          </span>
          <div
            style={{
              fontSize: "1.1rem",
              fontWeight: "700",
              color: "var(--beige-primary)",
              marginTop: "2px",
            }}
          >
            640 &times; 640 px
          </div>
          <span style={{ fontSize: "0.72rem", color: "var(--beige-sand)" }}>
            Multi-scale tiled inference
          </span>
        </div>

        <div className="card" style={{ padding: "16px 20px" }}>
          <span
            style={{
              fontSize: "0.7rem",
              color: "var(--beige-sand)",
              textTransform: "uppercase",
              fontWeight: "700",
            }}
          >
            Inference Stride
          </span>
          <div
            style={{
              fontSize: "1.1rem",
              fontWeight: "700",
              color: "var(--gold-primary)",
              marginTop: "2px",
            }}
          >
            P2 / P3 / P4 / P5 Layers
          </div>
          <span style={{ fontSize: "0.72rem", color: "var(--gold-deep)" }}>
            Small to large feature maps
          </span>
        </div>
      </div>

      {/* Interactive Step-by-Step Architecture Pipeline */}
      <div className="card" style={{ padding: "24px" }}>
        <div className="card-header">
          <span className="card-title">
            <Layers size={18} color="#d4af37" /> End-to-End Inference Flow
          </span>
          <span className="badge badge-gold">8 Pipeline Stages</span>
        </div>

        <div
          style={{
            display: "flex",
            flexDirection: "column",
            gap: "16px",
            marginTop: "12px",
          }}
        >
          {pipelineSteps.map((step, idx) => (
            <div key={step.id}>
              <div
                style={{
                  padding: "16px 20px",
                  borderRadius: "12px",
                  backgroundColor: "var(--black-surface)",
                  border: "1px solid var(--border-subtle)",
                  display: "flex",
                  alignItems: "flex-start",
                  justifyContent: "space-between",
                  gap: "16px",
                  transition: "all 0.15s ease",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: "4px",
                  }}
                >
                  <h3
                    style={{
                      fontSize: "0.95rem",
                      fontWeight: "700",
                      color: "var(--beige-primary)",
                    }}
                  >
                    {step.title}
                  </h3>
                  <p
                    style={{
                      fontSize: "0.82rem",
                      color: "var(--beige-sand)",
                      lineHeight: 1.5,
                      maxWidth: "800px",
                    }}
                  >
                    {step.desc}
                  </p>
                </div>
                <span
                  style={{
                    padding: "3px 10px",
                    borderRadius: "10px",
                    backgroundColor: `${step.color}18`,
                    color: step.color,
                    border: `1px solid ${step.color}40`,
                    fontSize: "0.72rem",
                    fontWeight: "700",
                    flexShrink: 0,
                  }}
                >
                  {step.badge}
                </span>
              </div>

              {idx < pipelineSteps.length - 1 && (
                <div
                  style={{
                    display: "flex",
                    justifyContent: "center",
                    margin: "4px 0",
                  }}
                >
                  <ArrowDown
                    size={14}
                    color="var(--gold-primary)"
                    style={{ opacity: 0.6 }}
                  />
                </div>
              )}
            </div>
          ))}

          {/* Adversarial Branch */}
          <div
            style={{
              display: "flex",
              justifyContent: "center",
              margin: "4px 0",
            }}
          >
            <ArrowDown
              size={14}
              color="var(--gold-primary)"
              style={{ opacity: 0.6 }}
            />
          </div>

          <div
            style={{
              padding: "16px 20px",
              borderRadius: "12px",
              backgroundColor: "var(--black-surface)",
              border: "2px dashed var(--gold-border)",
              display: "flex",
              flexDirection: "column",
              gap: "12px",
              marginLeft: "40px",
              position: "relative",
            }}
          >
            <div
              style={{
                position: "absolute",
                top: "-24px",
                left: "-20px",
                borderLeft: "2px dashed var(--gold-border)",
                borderBottom: "2px dashed var(--gold-border)",
                width: "20px",
                height: "40px",
                borderRadius: "0 0 0 12px",
              }}
            ></div>

            <h3
              style={{
                fontSize: "0.95rem",
                fontWeight: "700",
                color: "var(--gold-bright)",
                display: "flex",
                alignItems: "center",
                gap: "8px",
              }}
            >
              <Filter size={16} color="var(--gold-primary)" /> Adversarial Branch (Training
              Only)
            </h3>

            <div
              style={{ display: "flex", flexDirection: "column", gap: "8px" }}
            >
              <div
                style={{ display: "flex", alignItems: "center", gap: "8px" }}
              >
                <span
                  style={{
                    fontSize: "0.8rem",
                    fontWeight: "bold",
                    color: "var(--beige-primary)",
                    width: "180px",
                  }}
                >
                  Gradient Reversal Layer (GRL)
                </span>
                <span
                  style={{ fontSize: "0.8rem", color: "var(--beige-sand)" }}
                >
                  Reverses gradients during backprop: backbone learns features
                  that CANNOT distinguish weather domains
                </span>
              </div>
              <div
                style={{ display: "flex", alignItems: "center", gap: "8px" }}
              >
                <span
                  style={{
                    fontSize: "0.8rem",
                    fontWeight: "bold",
                    color: "var(--beige-primary)",
                    width: "180px",
                  }}
                >
                  Domain Classifier
                </span>
                <span
                  style={{ fontSize: "0.8rem", color: "var(--beige-sand)" }}
                >
                  Predicts weather domain from backbone features — accuracy
                  should DECREASE as training progresses
                </span>
              </div>
              <div
                style={{ display: "flex", alignItems: "center", gap: "8px" }}
              >
                <span
                  style={{
                    fontSize: "0.8rem",
                    fontWeight: "bold",
                    color: "var(--beige-primary)",
                    width: "180px",
                  }}
                >
                  Adversarial Domain Loss
                </span>
                <span
                  style={{ fontSize: "0.8rem", color: "var(--beige-sand)" }}
                >
                  CrossEntropy loss on domain predictions, gradient-reversed to
                  make features weather-invariant
                </span>
              </div>
            </div>
          </div>

          <div
            style={{
              display: "flex",
              justifyContent: "center",
              margin: "4px 0",
            }}
          >
            <ArrowDown
              size={14}
              color="var(--text-muted)"
              style={{ opacity: 0.5 }}
            />
          </div>

          {postBranchSteps.map((step, idx) => (
            <div key={step.id}>
              <div
                style={{
                  padding: "16px 20px",
                  borderRadius: "12px",
                  backgroundColor: "var(--black-surface)",
                  border: "1px solid var(--border-subtle)",
                  display: "flex",
                  alignItems: "flex-start",
                  justifyContent: "space-between",
                  gap: "16px",
                  transition: "all 0.15s ease",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    gap: "4px",
                  }}
                >
                  <h3
                    style={{
                      fontSize: "0.95rem",
                      fontWeight: "700",
                      color: "var(--beige-primary)",
                    }}
                  >
                    {step.title}
                  </h3>
                  <p
                    style={{
                      fontSize: "0.82rem",
                      color: "var(--beige-sand)",
                      lineHeight: 1.5,
                      maxWidth: "800px",
                    }}
                  >
                    {step.desc}
                  </p>
                </div>
                <span
                  style={{
                    padding: "3px 10px",
                    borderRadius: "10px",
                    backgroundColor: `${step.color}18`,
                    color: step.color,
                    border: `1px solid ${step.color}40`,
                    fontSize: "0.72rem",
                    fontWeight: "700",
                    flexShrink: 0,
                  }}
                >
                  {step.badge}
                </span>
              </div>

              {idx < postBranchSteps.length - 1 && (
                <div
                  style={{
                    display: "flex",
                    justifyContent: "center",
                    margin: "4px 0",
                  }}
                >
                  <ArrowDown
                    size={14}
                    color="var(--gold-primary)"
                    style={{ opacity: 0.6 }}
                  />
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Target-Domain Rule */}
      <div
        className="card"
        style={{ padding: "24px", borderLeft: "4px solid var(--gold-primary)" }}
      >
        <h3
          style={{
            fontSize: "1.05rem",
            fontWeight: "800",
            color: "var(--gold-bright)",
            marginBottom: "8px",
          }}
        >
          Target-Domain Rule
        </h3>
        <p style={{ fontSize: "0.9rem", color: "var(--beige-sand)" }}>
          During training: <strong style={{ color: "var(--beige-primary)" }}>NO</strong> target weather labels,{" "}
          <strong style={{ color: "var(--beige-primary)" }}>NO</strong> target bounding-box annotations,{" "}
          <strong style={{ color: "var(--beige-primary)" }}>NO</strong> target-domain supervision. Unseen weather is{" "}
          <strong style={{ color: "var(--gold-bright)" }}>ONLY</strong> used for final evaluation.
        </p>
      </div>
    </div>
  );
};

export default ArchitectureView;
