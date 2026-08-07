import { formatBytes } from "@/lib/image";
import type { CaptureView, PreflightState, UploadMetadata } from "@/types/api";
import { Icon } from "./Icons";

const CAPTURE_VIEWS: Array<{ value: CaptureView; label: string }> = [
  { value: "unspecified", label: "Let model assess" },
  { value: "front", label: "Front" },
  { value: "left_oblique", label: "Left oblique" },
  { value: "right_oblique", label: "Right oblique" },
  { value: "left_profile", label: "Left profile" },
  { value: "right_profile", label: "Right profile" },
  { value: "close_up", label: "Close-up" },
];

export function CaptureDetails({
  upload,
  preflight,
  onViewChange,
}: {
  upload: UploadMetadata;
  preflight: PreflightState;
  onViewChange: (view: CaptureView) => void;
}) {
  const shortestSide = Math.min(upload.width, upload.height);
  const resolutionNote =
    shortestSide >= 720
      ? "Suitable input resolution"
      : "Limited resolution; findings may be less reliable";

  return (
    <section className="capture-card">
      <div className="section-heading compact-heading">
        <span className="section-number">01</span>
        <div>
          <span className="eyebrow">Capture</span>
          <h2>Image details</h2>
        </div>
      </div>
      <div className="file-row">
        <span className="file-icon">
          <Icon name="file" />
        </span>
        <div>
          <strong title={upload.file.name}>{upload.file.name}</strong>
          <span>
            {upload.width} × {upload.height} px · {formatBytes(upload.file.size)}
          </span>
        </div>
        <span className={`quality-pin ${shortestSide < 720 ? "is-limited" : ""}`}>
          {shortestSide >= 720 ? <Icon name="check" /> : <Icon name="info" />}
          {resolutionNote}
        </span>
      </div>
      <div className={`preflight-row preflight-${preflight.phase}`}>
        {preflight.phase === "checking" ? (
          <>
            <span className="mini-spinner" />
            <span>
              <strong>Server image preflight</strong>
              <small>Validating decoded format, orientation, and resolution…</small>
            </span>
          </>
        ) : null}
        {preflight.phase === "accepted" ? (
          <>
            <Icon name="check" />
            <span>
              <strong>Server preflight accepted</strong>
              <small>
                {preflight.response.image.detected_format.toUpperCase()} ·{" "}
                {preflight.response.image.oriented_width_px} ×{" "}
                {preflight.response.image.oriented_height_px} px ·{" "}
                {preflight.response.resolution_band} resolution
                {preflight.response.image.exif_orientation_applied
                  ? " · EXIF orientation applied"
                  : ""}
              </small>
              {preflight.response.warnings.length ? (
                <em>{preflight.response.warnings.join(" · ")}</em>
              ) : null}
            </span>
          </>
        ) : null}
        {preflight.phase === "error" ? (
          <>
            <Icon name="warning" />
            <span>
              <strong>Server preflight failed</strong>
              <small>{preflight.message}</small>
            </span>
          </>
        ) : null}
      </div>
      <label className="field-label" htmlFor="capture-view">
        Capture view
        <span>Optional context; this does not force a result.</span>
      </label>
      <div className="select-wrap">
        <select
          id="capture-view"
          value={upload.captureView}
          onChange={(event) => onViewChange(event.target.value as CaptureView)}
        >
          {CAPTURE_VIEWS.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
        <Icon name="chevron" />
      </div>
    </section>
  );
}
