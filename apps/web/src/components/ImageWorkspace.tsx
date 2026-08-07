import { useRef, useState } from "react";

import { Icon } from "./Icons";
import type { AnalysisResult, UploadMetadata } from "@/types/api";

const STATE_COLORS: Record<string, string> = {
  active_acne: "#eb625c",
  resolving_lesion: "#d99a2b",
  post_inflammatory_change: "#446f9b",
  scar: "#7767a4",
  mimic_or_nonacne: "#6c7a78",
  uncertain: "#d3a932",
};

export function ImageWorkspace({
  upload,
  result,
  onChoose,
  onClear,
  disabled,
}: {
  upload: UploadMetadata | null;
  result: AnalysisResult | null;
  onChoose: (file: File) => void;
  onClear: () => void;
  disabled: boolean;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const accept = (files: FileList | null) => {
    const file = files?.[0];
    if (file) onChoose(file);
  };

  if (!upload) {
    return (
      <section className="workspace-card empty-workspace" aria-labelledby="upload-heading">
        <input
          ref={inputRef}
          className="visually-hidden"
          id="image-upload"
          type="file"
          aria-label="Upload facial image"
          accept="image/jpeg,image/png,image/webp"
          onChange={(event) => accept(event.target.files)}
        />
        <button
          className={`dropzone ${dragging ? "is-dragging" : ""}`}
          type="button"
          onClick={() => inputRef.current?.click()}
          onDragEnter={(event) => {
            event.preventDefault();
            setDragging(true);
          }}
          onDragOver={(event) => event.preventDefault()}
          onDragLeave={(event) => {
            event.preventDefault();
            setDragging(false);
          }}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            accept(event.dataTransfer.files);
          }}
        >
          <span className="drop-icon">
            <Icon name="camera" />
          </span>
          <span id="upload-heading" className="drop-title">
            Add a facial image
          </span>
          <span className="drop-copy">
            Drop a JPEG, PNG, or WebP here, or choose from your device.
          </span>
          <span className="choose-button">
            <Icon name="upload" /> Choose image
          </span>
          <span className="drop-footnote">Maximum 15 MB · image stays in this session</span>
        </button>
      </section>
    );
  }

  return (
    <section className="workspace-card preview-workspace" aria-label="Image preview">
      <div className="preview-topbar">
        <span className="preview-eyebrow">Image workspace</span>
        <button
          className="icon-button"
          type="button"
          onClick={onClear}
          disabled={disabled}
          aria-label="Remove image"
        >
          <Icon name="close" />
        </button>
      </div>
      <div className="image-stage">
        <div className="image-canvas">
          <img src={upload.objectUrl} alt="Selected face for visible evidence analysis" />
          {result?.findings.map((finding, index) => (
            <button
              key={finding.finding_id}
              className="finding-box"
              style={{
                left: `${finding.box.x_min * 100}%`,
                top: `${finding.box.y_min * 100}%`,
                width: `${(finding.box.x_max - finding.box.x_min) * 100}%`,
                height: `${(finding.box.y_max - finding.box.y_min) * 100}%`,
                color: STATE_COLORS[finding.state],
              }}
              type="button"
              title={finding.state.replaceAll("_", " ")}
              aria-label={`Finding ${index + 1}: ${finding.state.replaceAll("_", " ")}`}
            >
              <span>{index + 1}</span>
            </button>
          ))}
        </div>
        <div className="preview-badge">
          <Icon name={result ? "layers" : "eye"} />
          {result ? `${result.findings.length} evidence locations` : "Preview only · no findings"}
        </div>
      </div>
    </section>
  );
}
