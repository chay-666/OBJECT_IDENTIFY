import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import {
  Layers,
  CloudRain,
  Sun,
  CloudSnow,
  CloudFog,
  RotateCw,
} from "lucide-react";

const ThreeDVisualizationView = () => {
  const mountRef = useRef(null);
  const [weatherEffect, setWeatherEffect] = useState("clear");
  const [isRotating, setIsRotating] = useState(true);

  useEffect(() => {
    if (!mountRef.current) return;

    const container = mountRef.current;
    const width = container.clientWidth || 800;
    const height = container.clientHeight || 540;

    // 1. Scene setup
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x09090c, 0.03);

    // 2. Camera setup
    const camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 100);
    camera.position.set(0, 2.5, 6.5);
    camera.lookAt(0, 0, 0);

    // 3. Renderer setup
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    // 4. Ground Perspective Grid
    const grid = new THREE.GridHelper(16, 32, 0xd4af37, 0x27272a);
    grid.position.y = -1.2;
    scene.add(grid);

    // 5. 3D Object Detection Cubes Group
    const objectsGroup = new THREE.Group();
    const objectConfigs = [
      {
        name: "Pedestrian",
        pos: [-1.6, 0.2, 0.5],
        size: [0.6, 1.4, 0.6],
        color: 0xd4af37,
        conf: 0.94,
      },
      {
        name: "Car",
        pos: [1.8, 0.0, -1.0],
        size: [1.8, 1.0, 1.2],
        color: 0x18181b,
        conf: 0.98,
      },
      {
        name: "Motorcycle",
        pos: [-0.6, -0.2, -1.8],
        size: [0.8, 0.9, 1.4],
        color: 0xb8962e,
        conf: 0.89,
      },
      {
        name: "Bicycle",
        pos: [1.2, -0.3, 1.4],
        size: [0.5, 0.8, 1.1],
        color: 0x27272a,
        conf: 0.86,
      },
      {
        name: "Traffic Light",
        pos: [2.5, 1.8, -0.4],
        size: [0.4, 1.0, 0.4],
        color: 0x9a7b1c,
        conf: 0.96,
      },
      {
        name: "Traffic Sign",
        pos: [-2.4, 1.2, -1.2],
        size: [0.5, 0.5, 0.2],
        color: 0x52525b,
        conf: 0.91,
      },
    ];

    objectConfigs.forEach((cfg) => {
      // 3D Wireframe Cube
      const boxGeo = new THREE.BoxGeometry(...cfg.size);
      const boxMat = new THREE.MeshBasicMaterial({
        color: cfg.color,
        wireframe: true,
        transparent: true,
        opacity: 0.85,
      });
      const box = new THREE.Mesh(boxGeo, boxMat);
      box.position.set(...cfg.pos);
      objectsGroup.add(box);

      // Inner semi-transparent solid
      const fillMat = new THREE.MeshBasicMaterial({
        color: cfg.color,
        transparent: true,
        opacity: 0.12,
      });
      const fillMesh = new THREE.Mesh(boxGeo, fillMat);
      fillMesh.position.set(...cfg.pos);
      objectsGroup.add(fillMesh);

      // Projection line to ground
      const lineGeo = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(cfg.pos[0], cfg.pos[1] - cfg.size[1] / 2, cfg.pos[2]),
        new THREE.Vector3(cfg.pos[0], -1.2, cfg.pos[2]),
      ]);
      const lineMat = new THREE.LineDashedMaterial({
        color: cfg.color,
        dashSize: 0.1,
        gapSize: 0.05,
        transparent: true,
        opacity: 0.4,
      });
      const line = new THREE.Line(lineGeo, lineMat);
      line.computeLineDistances();
      objectsGroup.add(line);
    });
    scene.add(objectsGroup);

    // 6. Weather Particles System
    const particleCount = 400;
    const particleGeo = new THREE.BufferGeometry();
    const particlePositions = new Float32Array(particleCount * 3);
    const particleVelocities = new Float32Array(particleCount * 3);

    for (let i = 0; i < particleCount * 3; i += 3) {
      particlePositions[i] = (Math.random() - 0.5) * 12;
      particlePositions[i + 1] = Math.random() * 8 - 1;
      particlePositions[i + 2] = (Math.random() - 0.5) * 12;

      particleVelocities[i + 1] = Math.random() * 0.05 + 0.02;
    }
    particleGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(particlePositions, 3),
    );

    const particleMat = new THREE.PointsMaterial({
      color: 0xd4af37,
      size: 0.04,
      transparent: true,
      opacity: 0.7,
    });
    const weatherParticles = new THREE.Points(particleGeo, particleMat);
    scene.add(weatherParticles);

    // 7. Interactive Orbit Animation Loop
    let animId;
    let clock = new THREE.Clock();

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();

      // Rotate group if enabled
      if (isRotating) {
        objectsGroup.rotation.y = elapsed * 0.12;
      }

      // Animate Weather Particles
      const posArr = particleGeo.attributes.position.array;
      for (let i = 0; i < particleCount * 3; i += 3) {
        if (weatherEffect === "rain") {
          posArr[i + 1] -= 0.12; // Fast fall
          posArr[i] += 0.01; // Wind drift
        } else if (weatherEffect === "snow") {
          posArr[i + 1] -= 0.03; // Gentle float
          posArr[i] += Math.sin(elapsed + i) * 0.01;
        } else if (weatherEffect === "fog") {
          posArr[i] += Math.sin(elapsed * 0.5 + i) * 0.005;
        }

        if (posArr[i + 1] < -1.2) {
          posArr[i + 1] = 6;
          posArr[i] = (Math.random() - 0.5) * 12;
        }
      }
      particleGeo.attributes.position.needsUpdate = true;

      renderer.render(scene, camera);
    };

    animate();

    const handleResize = () => {
      if (!mountRef.current) return;
      const w = mountRef.current.clientWidth;
      const h = mountRef.current.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };

    window.addEventListener("resize", handleResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener("resize", handleResize);
      renderer.dispose();
      particleGeo.dispose();
      particleMat.dispose();
      if (container) container.innerHTML = "";
    };
  }, [weatherEffect, isRotating]);

  return (
    <div
      style={{
        maxWidth: "1440px",
        margin: "0 auto",
        padding: "0 20px",
        display: "flex",
        flexDirection: "column",
        gap: "20px",
      }}
    >
      {/* Header Toolbar */}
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
        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
          <span className="badge badge-gold">
            <Layers size={12} /> 3D Spatial Vector Scene
          </span>
          <span
            style={{ fontSize: "0.9rem", fontWeight: "700", color: "var(--beige-primary)" }}
          >
            Spatial Bounding Depth Projections
          </span>
        </div>

        {/* Weather Effect Selector */}
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span
            style={{
              fontSize: "0.75rem",
              color: "var(--text-muted)",
              fontWeight: "600",
              textTransform: "uppercase",
            }}
          >
            Atmosphere:
          </span>
          {[
            { id: "clear", label: "Clear", icon: Sun },
            { id: "rain", label: "Rain", icon: CloudRain },
            { id: "snow", label: "Snow", icon: CloudSnow },
            { id: "fog", label: "Fog / Haze", icon: CloudFog },
          ].map((w) => {
            const Icon = w.icon;
            const isSelected = weatherEffect === w.id;
            return (
              <button
                key={w.id}
                onClick={() => setWeatherEffect(w.id)}
                className={`btn ${isSelected ? "btn-active" : "btn-outline"}`}
                style={{ padding: "4px 10px", fontSize: "0.75rem" }}
              >
                <Icon size={12} /> {w.label}
              </button>
            );
          })}

          <button
            onClick={() => setIsRotating(!isRotating)}
            className={`btn ${isRotating ? "btn-active" : "btn-outline"}`}
            style={{
              padding: "4px 10px",
              fontSize: "0.75rem",
              marginLeft: "6px",
            }}
            title="Toggle Auto-Rotation"
          >
            <RotateCw size={12} /> {isRotating ? "Rotating" : "Paused"}
          </button>
        </div>
      </div>

      {/* 3D Canvas Viewport */}
      <div
        className="card"
        style={{
          position: "relative",
          height: "560px",
          padding: "0",
          overflow: "hidden",
          backgroundColor: "var(--black-surface)",
          border: "1px solid var(--border-subtle)",
          boxShadow: "0 8px 32px rgba(212, 175, 55, 0.08)",
        }}
      >
        <div ref={mountRef} style={{ width: "100%", height: "100%" }} />

        {/* Telemetry Overlay */}
        <div
          style={{
            position: "absolute",
            bottom: "16px",
            left: "16px",
            padding: "8px 14px",
            borderRadius: "10px",
            backgroundColor: "rgba(16, 16, 20, 0.92)",
            backdropFilter: "blur(12px)",
            border: "1px solid var(--gold-border)",
            fontSize: "0.75rem",
            color: "var(--beige-primary)",
            display: "flex",
            alignItems: "center",
            gap: "12px",
          }}
        >
          <span style={{ color: "var(--gold-bright)", fontWeight: "700" }}>
            3D SPATIAL PROJECTIONS
          </span>
          <span style={{ color: "var(--text-muted)" }}>|</span>
          <span>Camera Height: 2.5m</span>
          <span style={{ color: "var(--text-muted)" }}>|</span>
          <span style={{ color: "var(--amber-bright)", fontWeight: "600" }}>
            6 Spatial Cubes Active
          </span>
        </div>
      </div>
    </div>
  );
};

export default ThreeDVisualizationView;
