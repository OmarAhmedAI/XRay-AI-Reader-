const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

async function parseJson(response, fallbackMsg) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || data.message || fallbackMsg);
  }
  return data;
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/health`);
  return parseJson(res, "Failed to fetch backend health.");
}

export async function fetchDashboardStats() {
  const res = await fetch(`${API_BASE_URL}/api/dashboard/stats`);
  return parseJson(res, "Failed to load dashboard statistics.");
}

export async function fetchModelsInfo() {
  const res = await fetch(`${API_BASE_URL}/api/models/info`);
  return parseJson(res, "Failed to load model metadata.");
}

export async function sendIntakeMessage({
  message,
  sessionId = null,
  language = null,
  reset = false,
}) {
  const res = await fetch(`${API_BASE_URL}/api/intake/message`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      session_id: sessionId,
      language,
      reset,
    }),
  });
  return parseJson(res, "Intake processing failed.");
}

export async function resetIntakeSession(sessionId) {
  const res = await fetch(`${API_BASE_URL}/api/intake/reset`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
  return parseJson(res, "Failed to reset intake session.");
}

export async function analyzeXray({
  file,
  modality = "auto",
  language = "auto",
  clinicalText = "",
  sessionId = "",
  threshold = null,
  useLlm = true,
}) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("modality", modality);
  formData.append("language", language);
  formData.append("clinical_text", clinicalText);
  formData.append("session_id", sessionId || "");
  if (threshold !== null && threshold !== undefined && threshold !== "") {
    formData.append("threshold", String(threshold));
  }
  formData.append("use_llm", String(Boolean(useLlm)));

  const res = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: "POST",
    body: formData,
  });
  return parseJson(res, "Multi-agent analysis failed.");
}

export async function listAnalyses({
  q = "",
  modality = "all",
  status = "all",
  limit = 100,
} = {}) {
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  if (modality && modality !== "all") params.set("modality", modality);
  if (status && status !== "all") params.set("status", status);
  params.set("limit", String(limit));

  const res = await fetch(`${API_BASE_URL}/api/analyses?${params.toString()}`);
  return parseJson(res, "Failed to load analysis history.");
}

export async function getAnalysis(analysisId) {
  const res = await fetch(`${API_BASE_URL}/api/analyses/${analysisId}`);
  return parseJson(res, "Failed to load analysis details.");
}

export async function deleteAnalysis(analysisId) {
  const res = await fetch(`${API_BASE_URL}/api/analyses/${analysisId}`, {
    method: "DELETE",
  });
  return parseJson(res, "Failed to delete analysis.");
}

export async function queryMedicalRag({ query, modality = null, topK = 4 }) {
  const res = await fetch(`${API_BASE_URL}/api/rag/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      modality: modality && modality !== "all" ? modality : null,
      top_k: topK,
    }),
  });
  return parseJson(res, "Medical RAG retrieval failed.");
}

export function getMarkdownReportUrl(analysisId) {
  return `${API_BASE_URL}/api/analyses/${analysisId}/report/markdown`;
}

export function getJsonReportUrl(analysisId) {
  return `${API_BASE_URL}/api/analyses/${analysisId}/report/json`;
}

export async function predictXray(imageFile) {
  const formData = new FormData();
  formData.append("file", imageFile);
  const res = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    body: formData,
  });
  return parseJson(res, "Prediction request failed.");
}
