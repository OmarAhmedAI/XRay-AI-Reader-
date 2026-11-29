
import { useState } from "react";
import {
  Upload,
  Image as ImageIcon,
  X,
  FileImage,
  ShieldCheck,
  LoaderCircle,
  AlertCircle,
  CheckCircle2,
} from "lucide-react";

import { predictXray } from "../services/api";
import "./NewAnalysis.css";

function NewAnalysis() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [description, setDescription] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const handleImageChange = (event) => {
    const file = event.target.files?.[0];

    if (!file) return;

    setError("");
    setResult(null);

    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image.");
      event.target.value = "";
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Image size must not exceed 10 MB.");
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
    setResult(null);
    setError("");
  };

  const handleAnalysis = async () => {
    if (!image) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const prediction = await predictXray(image);
      setResult(prediction);
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  const probability = result
    ? (result.fracture_probability * 100).toFixed(2)
    : null;

  return (
    <div className="new-analysis-page">
      <div className="page-header">
        <div>
          <p className="page-eyebrow">AI WORKSPACE</p>
          <h1>New Analysis</h1>
          <p className="page-description">
            Upload a chest X-ray to start a new AI-assisted analysis.
          </p>
        </div>
      </div>

      <div className="analysis-content">
        <section className="upload-card">
          <div className="section-heading">
            <div className="section-icon">
              <ImageIcon size={20} />
            </div>
            <div>
              <h2>Upload X-ray Image</h2>
              <p>Select an image for analysis.</p>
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
              <p>PNG, JPG or JPEG (Maximum 10 MB)</p>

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
          <div className="section-heading">
            <div className="section-icon">
              <FileImage size={20} />
            </div>
            <div>
              <h2>Case Information</h2>
              <p>Optional context about the case.</p>
            </div>
          </div>

          <label className="field-label" htmlFor="description">
            Clinical Description
          </label>

          <textarea
            id="description"
            value={description}
            onChange={(event) => setDescription(event.target.value)}
            placeholder="Describe symptoms or relevant information..."
            rows={5}
          />
          <p className="field-hint">
            This description is not currently sent to the prediction model.
          </p>
        </section>

        {error && (
          <div className="analysis-error">
            <AlertCircle size={20} />
            <span>{error}</span>
          </div>
        )}

        {result && (
          <section className="result-card">
            <div className="result-heading">
              <CheckCircle2 size={22} />
              <h2>Prediction Result</h2>
            </div>

            <p className="result-class">
              {result.predicted_class}
            </p>

            <div className="probability-row">
              <span>Fracture Probability</span>
              <strong>{probability}%</strong>
            </div>

            <div className="probability-track">
              <div
                className="probability-fill"
                style={{ width: `${probability}%` }}
              />
            </div>

            <div className="class-probabilities">
              {Object.entries(result.class_probabilities || {}).map(
                ([label, value]) => (
                  <div className="class-probability" key={label}>
                    <span>{label}</span>
                    <strong>{(value * 100).toFixed(2)}%</strong>
                  </div>
                )
              )}
            </div>

            <div className="safety-message">
              <ShieldCheck size={19} />
              <div>
                <strong>Safety Information</strong>
                <p>{result.safety_message}</p>
                <p>{result.disclaimer}</p>
              </div>
            </div>

            <p className="result-note">
              AI prediction only — not a confirmed medical diagnosis.
              A qualified healthcare professional must review the image.
            </p>
          </section>
        )}

        <div className="privacy-notice">
          <ShieldCheck size={20} />
          <div>
            <strong>Medical Data Safety</strong>
            <p>
              This tool supports medical review and does not replace
              professional medical advice.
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
              Analyzing...
            </>
          ) : (
            <>
              <Upload size={18} />
              Start Analysis
            </>
          )}
        </button>
      </div>
    </div>
  );
}

export default NewAnalysis;
