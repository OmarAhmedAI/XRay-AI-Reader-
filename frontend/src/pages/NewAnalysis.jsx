import { useEffect, useState } from "react";
import {
  AlertCircle,
  Bot,
  FileImage,
  Image as ImageIcon,
  LoaderCircle,
  MessageSquare,
  RotateCcw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Upload,
  X,
} from "lucide-react";

import ReportViewer from "../components/analysis/ReportViewer";
import {
  analyzeXray,
  fetchHealth,
  resetIntakeSession,
  sendIntakeMessage,
} from "../services/api";
import "./NewAnalysis.css";

function NewAnalysis() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);

  const [modality, setModality] = useState("auto");
  const [language, setLanguage] = useState("auto");
  const [useCustomThreshold, setUseCustomThreshold] = useState(false);
  const [threshold, setThreshold] = useState(0.5);
  const [useLlm, setUseLlm] = useState(true);
  const [llmAvailable, setLlmAvailable] = useState(false);

  // Bilingual Intake Assistant state
  const [sessionId, setSessionId] = useState("");
  const [chatInput, setChatInput] = useState("");
  const [intakeLoading, setIntakeLoading] = useState(false);
  const [intakeMessages, setIntakeMessages] = useState([]);
  const [intakeResult, setIntakeResult] = useState(null);

  // Pipeline state
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [report, setReport] = useState(null);

  useEffect(() => {
    fetchHealth()
      .then((h) => setLlmAvailable(Boolean(h.llm_enabled)))
      .catch(() => setLlmAvailable(false));
  }, []);

  const handleImageChange = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setError("");
    setReport(null);

    if (!file.type.startsWith("image/")) {
      setError("Please select a valid PNG or JPEG X-ray image.");
      event.target.value = "";
      return;
    }

    if (file.size > 15 * 1024 * 1024) {
      setError("Image size must not exceed 15 MB.");
      event.target.value = "";
      return;
    }

    if (preview) URL.revokeObjectURL(preview);
    setImage(file);
    setPreview(URL.createObjectURL(file));
  };

  const removeImage = () => {
    if (preview) URL.revokeObjectURL(preview);
    setImage(null);
    setPreview(null);
    setReport(null);
    setError("");
  };

  const handleSendIntake = async (e) => {
    e?.preventDefault();
    const text = chatInput.trim();
    if (!text || intakeLoading) return;

    setIntakeLoading(true);
    setError("");
    try {
      const res = await sendIntakeMessage({
        message: text,
        sessionId: sessionId || null,
        language: language === "auto" ? null : language,
      });
      setSessionId(res.session_id);
      setIntakeMessages(res.messages || []);
      setIntakeResult(res.result);
      setChatInput("");
    } catch (err) {
      setError(err.message || "Intake assistant error.");
    } finally {
      setIntakeLoading(false);
    }
  };

  const handleResetIntake = async () => {
    if (sessionId) {
      await resetIntakeSession(sessionId).catch(() => {});
    }
    setSessionId("");
    setIntakeMessages([]);
    setIntakeResult(null);
    setChatInput("");
  };

  const handleAnalysis = async () => {
    if (!image) return;
    setLoading(true);
    setError("");
    setReport(null);

    try {
      const res = await analyzeXray({
        file: image,
        modality,
        language,
        clinicalText: chatInput.trim(),
        sessionId,
        threshold: useCustomThreshold ? threshold : null,
        useLlm: llmAvailable && useLlm,
      });
      setReport(res);
    } catch (err) {
      setError(err.message || "Multi-agent analysis failed.");
    } finally {
      setLoading(false);
    }
  };

  const ctx = intakeResult?.patient_context;
  const emergencyFlags = (intakeResult?.safety_flags || []).filter(
    (f) => f.level === "urgent"
  );

  return (
    <div className="new-analysis-page">
      <div className="page-header">
        <div>
          <p className="page-eyebrow">MULTI-AGENT WORKSPACE</p>
          <h1>New X-Ray Analysis</h1>
          <p className="page-description">
            Upload a Chest or Bone Fracture X-ray and optionally provide bilingual
            (Arabic / English) clinical context for Intake, Model Prediction,
            XAI Heatmap, Medical RAG, and Safety Review.
          </p>
        </div>
      </div>

      <div className="analysis-content">
        <section className="upload-card controls-card">
          <div className="section-heading">
            <div className="section-icon">
              <Sliders size={20} />
            </div>
            <div>
              <h2>Pipeline Configuration</h2>
              <p>Choose scan module, explanation language, and decision threshold.</p>
            </div>
          </div>

          <div className="controls-grid">
            <div className="control-field">
              <label htmlFor="modality-select">Scan Modality</label>
              <select
                id="modality-select"
                value={modality}
                onChange={(e) => setModality(e.target.value)}
              >
                <option value="auto">Auto Detect</option>
                <option value="chest">Chest X-Ray (MobileNetV2)</option>
                <option value="fracture">Bone Fracture X-Ray (SwinV2)</option>
              </select>
            </div>

            <div className="control-field">
              <label htmlFor="language-select">Explanation Language</label>
              <select
                id="language-select"
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
              >
                <option value="auto">Auto-detect from Intake</option>
                <option value="en">English</option>
                <option value="ar">العربية (Arabic)</option>
              </select>
            </div>

            <div className="control-field">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={useCustomThreshold}
                  onChange={(e) => setUseCustomThreshold(e.target.checked)}
                />
                <span>
                  Custom Threshold{" "}
                  {useCustomThreshold ? `(${Math.round(threshold * 100)}%)` : "(Calibrated Default)"}
                </span>
              </label>
              {useCustomThreshold && (
                <input
                  type="range"
                  min="0.1"
                  max="0.9"
                  step="0.05"
                  value={threshold}
                  onChange={(e) => setThreshold(parseFloat(e.target.value))}
                />
              )}
            </div>

            <div className="control-field">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={llmAvailable && useLlm}
                  disabled={!llmAvailable}
                  onChange={(e) => setUseLlm(e.target.checked)}
                />
                <span>
                  LLM Explainer{" "}
                  {llmAvailable ? "(API Ready)" : "(Deterministic Template Mode)"}
                </span>
              </label>
            </div>
          </div>
        </section>

        <div className="workspace-split">
          <section className="upload-card">
            <div className="section-heading">
              <div className="section-icon">
                <ImageIcon size={20} />
              </div>
              <div>
                <h2>1. Upload X-Ray Image</h2>
                <p>PNG or JPEG radiograph (EXIF/PHI metadata automatically stripped).</p>
              </div>
            </div>

            {!preview ? (
              <label className="upload-zone">
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleImageChange}
                  hidden
                />
                <div className="upload-icon">
                  <Upload size={27} />
                </div>
                <h3>Click to upload your X-ray</h3>
                <p>Chest or Bone Fracture X-ray (Max 15 MB)</p>
                <span className="browse-button">Browse Files</span>
              </label>
            ) : (
              <div className="image-preview">
                <img src={preview} alt="Uploaded X-ray preview" />
                <button
                  className="remove-image"
                  onClick={removeImage}
                  disabled={loading}
                  aria-label="Remove image"
                >
                  <X size={18} />
                </button>
                <div className="image-details">
                  <FileImage size={18} />
                  <span>{image.name}</span>
                </div>
              </div>
            )}
          </section>

          <section className="upload-card patient-card">
            <div className="section-heading intake-heading">
              <div className="heading-left">
                <div className="section-icon">
                  <MessageSquare size={20} />
                </div>
                <div>
                  <h2>2. Bilingual Intake Agent (AR / EN)</h2>
                  <p>Describe symptoms in plain Arabic or English.</p>
                </div>
              </div>
              {intakeMessages.length > 0 && (
                <button
                  type="button"
                  className="reset-intake-btn"
                  onClick={handleResetIntake}
                >
                  <RotateCcw size={14} /> Reset
                </button>
              )}
            </div>

            {emergencyFlags.length > 0 && (
              <div className="intake-urgent-alert">
                <ShieldAlert size={18} />
                <span>{emergencyFlags[0].message_en}</span>
              </div>
            )}

            <div className="intake-chat-box">
              {intakeMessages.length === 0 ? (
                <div className="intake-placeholder">
                  <Bot size={20} />
                  <div>
                    <p>
                      Example EN: <em>"I am 45, male, fever and cough for 3 days, chest x-ray"</em>
                    </p>
                    <p dir="rtl">
                      مثال بالعربي: <em>"عمري ٣٢ سنة، ذكر، وقعت على المعصم من يومين وعملت أشعة عظام"</em>
                    </p>
                  </div>
                </div>
              ) : (
                <div className="intake-messages">
                  {intakeMessages.map((m, idx) => (
                    <div
                      key={idx}
                      className={`intake-msg ${m.role === "user" ? "user" : "bot"}`}
                      dir="auto"
                    >
                      {m.text}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {ctx && (
              <div className="extracted-pills">
                {ctx.age !== null && ctx.age !== undefined && (
                  <span className="ctx-pill">Age: {ctx.age}</span>
                )}
                {ctx.sex && <span className="ctx-pill">Sex: {ctx.sex}</span>}
                {ctx.scan_modality && (
                  <span className="ctx-pill">Modality: {ctx.scan_modality}</span>
                )}
                {ctx.scan_region && (
                  <span className="ctx-pill">Region: {ctx.scan_region}</span>
                )}
                {ctx.symptom_duration_days !== null &&
                  ctx.symptom_duration_days !== undefined && (
                    <span className="ctx-pill">
                      Duration: {ctx.symptom_duration_days}d
                    </span>
                  )}
                {(ctx.symptoms || []).map((s) => (
                  <span className="ctx-pill ctx-pill-accent" key={s.name}>
                    {s.name}
                  </span>
                ))}
              </div>
            )}

            <form className="intake-input-row" onSubmit={handleSendIntake}>
              <input
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Type patient info in Arabic or English..."
                dir="auto"
              />
              <button
                type="submit"
                className="send-intake-btn"
                disabled={!chatInput.trim() || intakeLoading}
              >
                {intakeLoading ? (
                  <LoaderCircle className="loading-spinner" size={16} />
                ) : (
                  <Send size={16} />
                )}
                Send
              </button>
            </form>
          </section>
        </div>

        {error && (
          <div className="analysis-error">
            <AlertCircle size={20} />
            <span>{error}</span>
          </div>
        )}

        <div className="action-bar">
          <div className="privacy-notice">
            <ShieldCheck size={20} />
            <div>
              <strong>Clinical Decision-Support & Privacy (Law 151/2020)</strong>
              <p>
                Metadata is scrubbed prior to processing. Outputs are
                preliminary AI triage support only, not a diagnosis.
              </p>
            </div>
          </div>

          <button
            className="primary-button analyze-button"
            disabled={!image || loading}
            onClick={handleAnalysis}
          >
            {loading ? (
              <>
                <LoaderCircle className="loading-spinner" size={18} />
                Running Multi-Agent Pipeline...
              </>
            ) : (
              <>
                <Upload size={18} />
                Start Multi-Agent Analysis
              </>
            )}
          </button>
        </div>

        {report && <ReportViewer report={report} />}
      </div>
    </div>
  );
}

export default NewAnalysis;
