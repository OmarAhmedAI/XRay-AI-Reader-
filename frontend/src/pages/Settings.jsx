import { useEffect, useState } from "react";
import { BookOpen, Cpu, ShieldCheck } from "lucide-react";

import { fetchHealth, fetchModelsInfo } from "../services/api";
import "./Settings.css";

function SettingsPage() {
  const [health, setHealth] = useState(null);
  const [info, setInfo] = useState(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => {});
    fetchModelsInfo().then(setInfo).catch(() => {});
  }, []);

  const fracMetrics = info?.fracture?.test_metrics || {};
  const chestMetrics = info?.chest?.run_info?.best_model_test_metrics?.youden || {};

  return (
    <div className="settings-page">
      <header className="page-header">
        <div>
          <p className="page-eyebrow">SYSTEM &amp; COMPLIANCE</p>
          <h1>Models, RAG &amp; Privacy Settings</h1>
          <p className="page-description">
            Inspect active AI model checkpoints, calibrated thresholds, Medical
            RAG sources, and Egyptian Law 151/2020 privacy safeguards.
          </p>
        </div>
      </header>

      <div className="settings-grid">
        <section className="settings-card">
          <div className="sc-head">
            <Cpu size={19} />
            <h2>Bone Fracture Model (SwinV2-Tiny)</h2>
          </div>
          <p className="sc-sub">
            Trained on Bone Fracture Multi-Region X-ray (ODC-By)
          </p>
          <div className="sc-rows">
            <div>
              <span>Status</span>
              <strong>{health?.models?.fracture?.loaded ? "Loaded" : "Unavailable"}</strong>
            </div>
            <div>
              <span>Architecture</span>
              <strong>{info?.fracture?.model_name || "swinv2_tiny_window16_256"}</strong>
            </div>
            <div>
              <span>Test Accuracy / ROC-AUC</span>
              <strong>
                {fracMetrics.accuracy ? `${(fracMetrics.accuracy * 100).toFixed(1)}%` : "-"} /{" "}
                {fracMetrics.roc_auc ? fracMetrics.roc_auc.toFixed(3) : "-"}
              </strong>
            </div>
            <div>
              <span>XAI Method</span>
              <strong>{info?.fracture?.xai_method || "Input-Gradient"}</strong>
            </div>
          </div>
        </section>

        <section className="settings-card">
          <div className="sc-head">
            <Cpu size={19} />
            <h2>Chest X-Ray Model (MobileNetV2)</h2>
          </div>
          <p className="sc-sub">
            Converted from Keras best_model.keras (Youden calibrated threshold)
          </p>
          <div className="sc-rows">
            <div>
              <span>Status</span>
              <strong>{health?.models?.chest?.loaded ? "Loaded" : "Unavailable"}</strong>
            </div>
            <div>
              <span>Default Threshold (Youden)</span>
              <strong>{info?.chest?.default_threshold?.toFixed(3) || "0.559"}</strong>
            </div>
            <div>
              <span>Test Accuracy / ROC-AUC</span>
              <strong>
                {chestMetrics.accuracy ? `${(chestMetrics.accuracy * 100).toFixed(1)}%` : "-"} /{" "}
                {chestMetrics.test_auc ? chestMetrics.test_auc.toFixed(3) : "-"}
              </strong>
            </div>
            <div>
              <span>XAI Method</span>
              <strong>{info?.chest?.xai_method || "Grad-CAM"}</strong>
            </div>
          </div>
        </section>

        <section className="settings-card">
          <div className="sc-head">
            <BookOpen size={19} />
            <h2>Medical RAG &amp; LLM Explainer</h2>
          </div>
          <div className="sc-rows">
            <div>
              <span>Indexed Knowledge Chunks</span>
              <strong>{info?.rag?.chunks_indexed ?? 0}</strong>
            </div>
            <div>
              <span>LLM Status</span>
              <strong>
                {health?.llm_enabled
                  ? "External LLM Connected"
                  : "Offline Deterministic Template Mode"}
              </strong>
            </div>
          </div>
          <ul className="sc-list">
            {(info?.rag?.kb_sources || []).map((src) => (
              <li key={src}>{src}</li>
            ))}
          </ul>
        </section>

        <section className="settings-card">
          <div className="sc-head">
            <ShieldCheck size={19} />
            <h2>Privacy &amp; Safety Guardrails</h2>
          </div>
          <ul className="sc-list">
            <li>EXIF &amp; header metadata scrubbed before image inference or storage.</li>
            <li>Bilingual (Arabic &amp; English) Intake safety checks for emergency red flags.</li>
            <li>Deterministic output guard blocks diagnostic/prescriptive language and unsupported percentages.</li>
            <li>Egyptian Law No. 151/2020 right-to-delete supported per record in Previous Analyses.</li>
          </ul>
        </section>
      </div>
    </div>
  );
}

export default SettingsPage;
