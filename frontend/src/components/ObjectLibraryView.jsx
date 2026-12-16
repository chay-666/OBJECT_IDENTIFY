import React, { useState, useEffect } from "react";
import { Search } from "lucide-react";
import { apiService } from "../services/api";

const ObjectLibraryView = () => {
  const [classesData, setClassesData] = useState({
    total: 0,
    classes: [],
    categories: {},
  });
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState("All");

  useEffect(() => {
    const loadClasses = async () => {
      try {
        const data = await apiService.getClasses();
        setClassesData(data);
      } catch (e) {
        console.warn("Failed to load classes library:", e);
      }
    };
    loadClasses();
  }, []);

  const categoriesList = ["All", ...Object.keys(classesData.categories || {})];

  const filteredClasses = (classesData.classes || []).filter((className) => {
    const matchesSearch = className
      .toLowerCase()
      .includes(searchQuery.toLowerCase());
    if (!matchesSearch) return false;
    if (selectedCategory === "All") return true;
    const categoryClasses = classesData.categories[selectedCategory] || [];
    return categoryClasses.includes(className);
  });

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
      {/* Search & Filter Bar */}
      <div
        className="card"
        style={{
          padding: "16px 20px",
          display: "flex",
          flexDirection: "column",
          gap: "12px",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: "10px",
          }}
        >
          <div>
            <h2
              style={{
                fontSize: "1.05rem",
                fontWeight: "700",
                color: "var(--beige-primary)",
                margin: 0,
              }}
            >
              Supported Object Classes ({classesData.total})
            </h2>
            <p
              style={{
                fontSize: "0.82rem",
                color: "var(--text-secondary)",
                margin: 0,
              }}
            >
              All detectable categories in the active YOLO model
            </p>
          </div>

          <div style={{ position: "relative", width: "260px" }}>
            <Search
              size={14}
              color="var(--text-muted)"
              style={{
                position: "absolute",
                left: "10px",
                top: "50%",
                transform: "translateY(-50%)",
              }}
            />
            <input
              type="text"
              placeholder="Search classes..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="form-input"
              style={{ width: "100%", paddingLeft: "32px", fontSize: "0.8rem" }}
            />
          </div>
        </div>

        {/* Category Filter Pills */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "6px",
            overflowX: "auto",
            paddingBottom: "4px",
          }}
        >
          {categoriesList.map((cat) => (
            <button
              key={cat}
              onClick={() => setSelectedCategory(cat)}
              className={`btn ${selectedCategory === cat ? "btn-active" : "btn-secondary"}`}
              style={{
                padding: "4px 12px",
                fontSize: "0.78rem",
                borderRadius: "16px",
              }}
            >
              {cat}
            </button>
          ))}
        </div>
      </div>

      {/* Grid of Classes */}
      <div className="card" style={{ padding: "16px" }}>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))",
            gap: "8px",
          }}
        >
          {filteredClasses.map((cls, idx) => (
            <div
              key={idx}
              style={{
                padding: "8px 12px",
                borderRadius: "8px",
                backgroundColor: "var(--black-surface)",
                border: "1px solid var(--border-subtle)",
                boxShadow: "0 1px 4px rgba(0, 0, 0, 0.02)",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                fontSize: "0.82rem",
              }}
            >
              <span
                style={{
                  color: "var(--beige-primary)",
                  textTransform: "capitalize",
                  fontWeight: "600",
                }}
              >
                {cls}
              </span>
              <span
                style={{
                  color: "#9a7b1c",
                  fontWeight: "700",
                  fontSize: "0.7rem",
                }}
              >
                #{idx + 1}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export default ObjectLibraryView;
