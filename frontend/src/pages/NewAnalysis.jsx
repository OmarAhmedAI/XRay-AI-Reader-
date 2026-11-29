
import { useState } from "react";
import {
  Upload,
  Image as ImageIcon,
  X,
  FileImage,
  ShieldCheck,
} from "lucide-react";

import "./NewAnalysis.css";

function NewAnalysis() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [description, setDescription] = useState("");

  const handleImageChange = (event) => {
    const file = event.target.files?.[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
      alert("Please select a valid image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      alert("Image size must not exceed 10 MB.");
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));
  };

  const removeImage = () => {
    if (preview) URL.revokeObjectURL(preview);

    setImage(null);
    setPreview(null);
  };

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
              <p>Select a chest X-ray image for analysis.</p>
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
              <p>Provide optional context about the case.</p>
            </div>
          </div>

          <label className="field-label" htmlFor="description">
            Clinical Description
          </label>

          <textarea
            id="description"
            value={description}
            onChange={(event) => setDescription(event.target.value)}
            placeholder="Describe symptoms, clinical history, or any relevant information..."
            rows={5}
          />
        </section>

        <div className="privacy-notice">
          <ShieldCheck size={20} />
          <div>
            <strong>Medical Data Safety</strong>
            <p>
              Uploaded images are processed for AI-assisted analysis.
              This tool is not a substitute for professional medical advice.
            </p>
          </div>
        </div>

        <button
          className="primary-button analyze-button"
          disabled={!image}
          onClick={() => alert("API integration will be added next.")}
        >
          <Upload size={18} />
          Start Analysis
        </button>
      </div>
    </div>
  );
}

export default NewAnalysis;
