import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import {
  Camera,
  Image,
  Video,
  Sparkles,
  Activity,
  Tag,
} from "lucide-react";
import { apiService } from "../services/api";

const OverviewView = ({ setActiveTab }) => {
  const mountRef = useRef(null);
  const [modelClassesCount, setModelClassesCount] = useState(102);

  useEffect(() => {
    let isMounted = true;
    const loadData = async () => {
      try {
        const info = await apiService.getModelInfo().catch(() => null);
        if (isMounted && info && info.num_classes) {
          setModelClassesCount(info.num_classes);
        }
      } catch (e) {
        console.warn("Could not load overview info:", e);
      }
    };
    loadData();
    return () => {
      isMounted = false;
    };
  }, []);

  // Three.js Luxury Rotating Gold Perception Sphere & Orbiting Spatial Nodes
  useEffect(() => {
    if (!mountRef.current) return;

    const container = mountRef.current;
    let width = container.clientWidth || 480;
    let height = container.clientHeight || 360;

    // Scene
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x09090c, 0.025);

    // Camera - perfectly framed to show the complete sphere, nodes and grid
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 100);
    camera.position.set(0, 0.35, 5.4);
    camera.lookAt(0, 0, 0);

    // Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    // 1. Central Rotating Gold Sphere (Icosahedron Wireframe) - properly sized
    const sphereGeo = new THREE.IcosahedronGeometry(0.9, 3);
    const sphereMat = new THREE.MeshBasicMaterial({
      color: 0xd4af37, // Gold
      wireframe: true,
      transparent: true,
      opacity: 0.5,
    });
    const sphereMesh = new THREE.Mesh(sphereGeo, sphereMat);
    scene.add(sphereMesh);

    // Inner Warm Glowing Core
    const coreGeo = new THREE.IcosahedronGeometry(0.52, 2);
    const coreMat = new THREE.MeshBasicMaterial({
      color: 0xb8962e,
      wireframe: false,
      transparent: true,
      opacity: 0.22,
    });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    scene.add(coreMesh);

    // Outer Orbit Ring
    const ringGeo = new THREE.RingGeometry(1.2, 1.23, 64);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xd4af37,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.35,
    });
    const ringMesh = new THREE.Mesh(ringGeo, ringMat);
    ringMesh.rotation.x = Math.PI / 2.5;
    scene.add(ringMesh);

    // 2. Spatial Object Nodes (Floating 3D Bounding Boxes in Gold & Charcoal)
    const nodesGroup = new THREE.Group();
    const nodeCoords = [
      [-1.25, 0.35, -0.4],
      [1.2, -0.25, 0.4],
      [-0.75, -0.55, 0.65],
      [0.85, 0.65, -0.6],
      [-0.3, 0.9, 0.25],
      [0.55, -0.7, -0.35],
    ];
    const nodeColors = [
      0xd4af37, 0xf59e0b, 0xf7f4ed, 0xb8962e, 0xfbbf24, 0xc8beaa,
    ];

    nodeCoords.forEach((coord, i) => {
      const boxGeo = new THREE.BoxGeometry(0.24, 0.24, 0.24);
      const boxMat = new THREE.MeshBasicMaterial({
        color: nodeColors[i % nodeColors.length],
        wireframe: true,
        transparent: true,
        opacity: 0.85,
      });
      const box = new THREE.Mesh(boxGeo, boxMat);
      box.position.set(...coord);
      nodesGroup.add(box);

      // Node point inside
      const ptGeo = new THREE.SphereGeometry(0.04, 8, 8);
      const ptMat = new THREE.MeshBasicMaterial({
        color: nodeColors[i % nodeColors.length],
      });
      const pt = new THREE.Mesh(ptGeo, ptMat);
      pt.position.set(...coord);
      nodesGroup.add(pt);
    });
    scene.add(nodesGroup);

    // 3. Ground Perspective Grid - positioned cleanly beneath sphere
    const gridHelper = new THREE.GridHelper(8, 16, 0xd4af37, 0x22222a);
    gridHelper.position.y = -1.25;
    scene.add(gridHelper);

    // 4. Subtle Gold Particles
    const particleCount = 140;
    const particleGeo = new THREE.BufferGeometry();
    const positions = new Float32Array(particleCount * 3);

    for (let i = 0; i < particleCount * 3; i += 3) {
      positions[i] = (Math.random() - 0.5) * 6;
      positions[i + 1] = (Math.random() - 0.5) * 4;
      positions[i + 2] = (Math.random() - 0.5) * 6;
    }
    particleGeo.setAttribute(
      "position",
      new THREE.BufferAttribute(positions, 3),
    );

    const particleMat = new THREE.PointsMaterial({
      color: 0xd4af37,
      size: 0.032,
      transparent: true,
      opacity: 0.6,
    });
    const particles = new THREE.Points(particleGeo, particleMat);
    scene.add(particles);

    // 5. Rotation Animation Loop
    let animId;
    let clock = new THREE.Clock();

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();

      // Smooth Continuous Rotation
      sphereMesh.rotation.y = elapsed * 0.22;
      sphereMesh.rotation.x = elapsed * 0.09;
      coreMesh.rotation.y = -elapsed * 0.28;
      ringMesh.rotation.z = elapsed * 0.15;

      nodesGroup.rotation.y = elapsed * 0.16;
      nodesGroup.rotation.z = Math.sin(elapsed * 0.35) * 0.04;

      particles.rotation.y = -elapsed * 0.04;

      renderer.render(scene, camera);
    };

    animate();

    const updateSize = () => {
      if (!mountRef.current) return;
      const w = mountRef.current.clientWidth;
      const h = mountRef.current.clientHeight;
      if (w && h) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    };

    const resizeObserver = new ResizeObserver(() => updateSize());
    resizeObserver.observe(container);
    window.addEventListener("resize", updateSize);

    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      window.removeEventListener("resize", updateSize);
      renderer.dispose();
      sphereGeo.dispose();
      sphereMat.dispose();
      coreGeo.dispose();
      coreMat.dispose();
      ringGeo.dispose();
      ringMat.dispose();
      particleGeo.dispose();
      particleMat.dispose();
      if (container) container.innerHTML = "";
    };
  }, []);

  return (
    <div
      style={{
        maxWidth: "1200px",
        margin: "0 auto",
        padding: "0 20px",
        display: "flex",
        flexDirection: "column",
        gap: "28px",
      }}
    >
      {/* Hero Banner with Rotating 3D Sphere */}
      <div
        className="card"
        style={{
          position: "relative",
          padding: "36px 32px",
          overflow: "hidden",
          backgroundColor: "var(--black-card)",
          boxShadow: "0 12px 40px rgba(0, 0, 0, 0.6), 0 0 24px rgba(212, 175, 55, 0.08)",
          borderColor: "var(--gold-border)",
        }}
      >
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))",
            gap: "28px",
            alignItems: "center",
          }}
        >
          {/* Left: Value Proposition */}
          <div
            style={{ display: "flex", flexDirection: "column", gap: "18px" }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <span className="badge badge-gold">
                <Sparkles size={12} /> Autonomous Vision Intelligence
              </span>
              <span className="badge badge-charcoal">
                {modelClassesCount}+ Classes Supported
              </span>
            </div>

            <div>
              <h1
                style={{
                  fontSize: "clamp(1.8rem, 3.2vw, 2.6rem)",
                  fontWeight: "800",
                  lineHeight: 1.15,
                  color: "var(--beige-primary)",
                  marginBottom: "10px",
                }}
              >
                See Clearly. <br />
                <span
                  style={{
                    background:
                      "linear-gradient(90deg, #f3cf59 0%, #d4af37 50%, #b8962e 100%)",
                    WebkitBackgroundClip: "text",
                    WebkitTextFillColor: "transparent",
                  }}
                >
                  In Any Weather.
                </span>
              </h1>
              <p
                style={{
                  fontSize: "0.95rem",
                  color: "var(--text-secondary)",
                  lineHeight: 1.6,
                  maxWidth: "440px",
                }}
              >
                Advanced AI object detection engineered for challenging visual
                environments: rain, fog, haze, snow, low light, and darkness.
              </p>
            </div>

            {/* Quick Action Buttons */}
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "10px",
                flexWrap: "wrap",
              }}
            >
              <button
                onClick={() => setActiveTab("camera")}
                className="btn btn-primary"
                style={{ padding: "10px 20px", fontSize: "0.9rem" }}
              >
                <Camera size={18} /> Live Camera Feed
              </button>
              <button
                onClick={() => setActiveTab("image")}
                className="btn btn-secondary"
                style={{ padding: "10px 20px", fontSize: "0.9rem" }}
              >
                <Image size={18} /> Upload Image
              </button>
              <button
                onClick={() => setActiveTab("video")}
                className="btn btn-outline"
                style={{ padding: "10px 18px", fontSize: "0.9rem" }}
              >
                <Video size={18} /> Video
              </button>
            </div>
          </div>

          {/* Right: Rotating 3D Gold Perception Animation */}
          <div
            style={{
              position: "relative",
              width: "100%",
              height: "350px",
              borderRadius: "16px",
              backgroundColor: "var(--black-surface)",
              border: "1px solid var(--gold-border)",
              overflow: "hidden",
            }}
          >
            <div ref={mountRef} style={{ width: "100%", height: "100%" }} />

            <div
              style={{
                position: "absolute",
                top: "12px",
                left: "12px",
                padding: "4px 10px",
                borderRadius: "8px",
                backgroundColor: "rgba(17, 17, 21, 0.92)",
                border: "1px solid var(--gold-border)",
                fontSize: "0.7rem",
                fontWeight: "700",
                color: "var(--gold-bright)",
                display: "flex",
                alignItems: "center",
                gap: "6px",
              }}
            >
              <Activity size={12} />
              <span>3D ROTATING PERCEPTION SPHERE</span>
            </div>
          </div>
        </div>
      </div>

      {/* 3 Core Highlights */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
          gap: "16px",
        }}
      >
        <div
          onClick={() => setActiveTab("camera")}
          className="card"
          style={{
            cursor: "pointer",
            padding: "20px",
            display: "flex",
            flexDirection: "column",
            gap: "10px",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
            }}
          >
            <div
              style={{
                width: "40px",
                height: "40px",
                borderRadius: "10px",
                backgroundColor: "var(--accent-gold-light)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Camera size={20} color="#b8962e" />
            </div>
            <span className="badge badge-gold">60 FPS</span>
          </div>
          <h3 style={{ fontSize: "1rem", fontWeight: "700", color: "var(--beige-primary)" }}>
            Real-Time Camera Stream
          </h3>
          <p
            style={{
              fontSize: "0.82rem",
              color: "var(--text-secondary)",
              lineHeight: 1.5,
            }}
          >
            Webcam object tracking with sub-100ms inference and bounding
            reticles.
          </p>
        </div>

        <div
          onClick={() => setActiveTab("image")}
          className="card"
          style={{
            cursor: "pointer",
            padding: "20px",
            display: "flex",
            flexDirection: "column",
            gap: "10px",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
            }}
          >
            <div
              style={{
                width: "40px",
                height: "40px",
                borderRadius: "10px",
                backgroundColor: "var(--amber-light)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Image size={20} color="#f59e0b" />
            </div>
            <span className="badge badge-amber">SAHI Tiling</span>
          </div>
          <h3 style={{ fontSize: "1rem", fontWeight: "700", color: "var(--beige-primary)" }}>
            High-Resolution Image
          </h3>
          <p
            style={{
              fontSize: "0.82rem",
              color: "var(--text-secondary)",
              lineHeight: 1.5,
            }}
          >
            Drag and drop images for deep multi-scale sub-pixel tiny object
            detection.
          </p>
        </div>

        <div
          onClick={() => setActiveTab("library")}
          className="card"
          style={{
            cursor: "pointer",
            padding: "20px",
            display: "flex",
            flexDirection: "column",
            gap: "10px",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
            }}
          >
            <div
              style={{
                width: "40px",
                height: "40px",
                borderRadius: "10px",
                backgroundColor: "var(--accent-gold-light)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <Tag size={20} color="#d4af37" />
            </div>
            <span className="badge badge-gold">
              {modelClassesCount} Classes
            </span>
          </div>
          <h3 style={{ fontSize: "1rem", fontWeight: "700", color: "var(--beige-primary)" }}>
            Object Class Library
          </h3>
          <p
            style={{
              fontSize: "0.82rem",
              color: "var(--text-secondary)",
              lineHeight: 1.5,
            }}
          >
            Searchable registry of all categories directly inferenced by the
            loaded model.
          </p>
        </div>
      </div>
    </div>
  );
};

export default OverviewView;
