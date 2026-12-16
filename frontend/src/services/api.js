import { API_BASE_URL } from "../config";

const handleResponse = async (response) => {
  if (!response.ok) {
    let errorDetail = "API Request Failed";
    try {
      const errJson = await response.json();
      errorDetail = errJson.detail || errJson.message || errorDetail;
    } catch {
      errorDetail = `HTTP ${response.status}: ${response.statusText}`;
    }
    throw new Error(errorDetail);
  }
  return await response.json();
};

export const apiService = {
  // Health & System Info
  async checkHealth() {
    const res = await fetch(`${API_BASE_URL}/api/health`);
    return handleResponse(res);
  },

  async getSystemInfo() {
    const res = await fetch(`${API_BASE_URL}/api/system/info`);
    return handleResponse(res);
  },

  async getModelInfo() {
    const res = await fetch(`${API_BASE_URL}/api/model/info`);
    return handleResponse(res);
  },

  async getModels() {
    const res = await fetch(`${API_BASE_URL}/api/models`);
    return handleResponse(res);
  },

  async switchModel(modelId) {
    const res = await fetch(`${API_BASE_URL}/api/model/switch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: modelId }),
    });
    return handleResponse(res);
  },

  async getClasses() {
    const res = await fetch(`${API_BASE_URL}/api/classes`);
    return handleResponse(res);
  },

  async getConfig() {
    const res = await fetch(`${API_BASE_URL}/api/config`);
    return handleResponse(res);
  },

  async getMetrics() {
    const res = await fetch(`${API_BASE_URL}/api/metrics`);
    return handleResponse(res);
  },

  async getProfiles() {
    const res = await fetch(`${API_BASE_URL}/api/profiles`);
    return handleResponse(res);
  },

  // Detection Endpoints
  async detectImage(
    file,
    {
      enhancementMode = "auto",
      weatherCondition = "auto",
      useTiling = true,
      confThresh = 0.15,
      iouThresh = 0.6,
      profile = "balanced",
      modelType = "auto",
    } = {},
  ) {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("enhancement_mode", enhancementMode);
    formData.append("weather_condition", weatherCondition);
    formData.append("use_tiling", useTiling);
    formData.append("conf_thresh", confThresh);
    formData.append("iou_thresh", iouThresh);
    formData.append("profile", profile);
    formData.append("model_type", modelType);

    const res = await fetch(`${API_BASE_URL}/api/detect/image`, {
      method: "POST",
      body: formData,
    });
    return handleResponse(res);
  },

  async detectFrame(
    imageB64,
    {
      enhancementMode = "auto",
      weatherCondition = "auto",
      useTiling = false,
      confThresh = 0.15,
      iouThresh = 0.6,
      returnAnnotated = false,
      profile = "balanced",
      modelType = "auto",
    } = {},
  ) {
    const res = await fetch(`${API_BASE_URL}/api/detect/frame`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_b64: imageB64,
        enhancement_mode: enhancementMode,
        weather_condition: weatherCondition,
        use_tiling: useTiling,
        conf_thresh: confThresh,
        iou_thresh: iouThresh,
        return_annotated_image: returnAnnotated,
        profile: profile,
        model_type: modelType,
      }),
    });
    return handleResponse(res);
  },

  async detectVideo(
    videoFile,
    {
      enhancementMode = "auto",
      weatherCondition = "auto",
      confThresh = 0.2,
      sampleStride = 5,
      maxFrames = 60,
      profile = "fast",
      useTiling = false,
      modelType = "auto",
    } = {},
  ) {
    const formData = new FormData();
    formData.append("file", videoFile);
    formData.append("enhancement_mode", enhancementMode);
    formData.append("weather_condition", weatherCondition);
    formData.append("conf_thresh", confThresh);
    formData.append("sample_stride", sampleStride);
    formData.append("max_frames", maxFrames);
    formData.append("profile", profile);
    formData.append("use_tiling", useTiling);
    formData.append("model_type", modelType);

    const res = await fetch(`${API_BASE_URL}/api/detect/video`, {
      method: "POST",
      body: formData,
    });
    return handleResponse(res);
  },

  // ACDC Dataset Endpoints (data/processed & data/external/acdc)
  async getAcdcSummary() {
    const res = await fetch(`${API_BASE_URL}/api/dataset/acdc/summary`);
    return handleResponse(res);
  },

  async getAcdcSamples(condition = "fog", split = "val", limit = 24) {
    const res = await fetch(
      `${API_BASE_URL}/api/dataset/acdc/samples?condition=${encodeURIComponent(condition)}&split=${encodeURIComponent(split)}&limit=${limit}`
    );
    return handleResponse(res);
  },

  async getAcdcImagePreview(path) {
    const res = await fetch(
      `${API_BASE_URL}/api/dataset/acdc/image-preview?path=${encodeURIComponent(path)}`
    );
    return handleResponse(res);
  },

  async detectAcdcSample(sampleData) {
    const res = await fetch(`${API_BASE_URL}/api/dataset/acdc/detect-sample`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sampleData),
    });
    return handleResponse(res);
  },

  // DAWN Dataset Endpoints (data/external/dawn & data/processed)
  async getDawnSummary() {
    const res = await fetch(`${API_BASE_URL}/api/dataset/dawn/summary`);
    return handleResponse(res);
  },

  async getDawnSamples(condition = "fog", limit = 12) {
    const res = await fetch(
      `${API_BASE_URL}/api/dataset/dawn/samples?condition=${encodeURIComponent(condition)}&limit=${limit}`
    );
    return handleResponse(res);
  },

  async detectDawnSample(sampleData) {
    const res = await fetch(`${API_BASE_URL}/api/dataset/dawn/detect-sample`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sampleData),
    });
    return handleResponse(res);
  },
};

