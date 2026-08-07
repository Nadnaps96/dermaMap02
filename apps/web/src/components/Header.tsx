import type { ModelStatus } from "@/types/api";

function releaseLabel(status: ModelStatus | null, failed: boolean): string {
  if (failed) return "API status unavailable";
  if (status?.release_loaded && status.analysis_enabled) return "Approved release loaded";
  return "Release not loaded";
}

export function Header({
  status,
  statusFailed,
}: {
  status: ModelStatus | null;
  statusFailed: boolean;
}) {
  const live = Boolean(status?.release_loaded && status.analysis_enabled);
  const label = releaseLabel(status, statusFailed);
  return (
    <header className="app-header">
      <a className="brand" href="/" aria-label="DermaMap home">
        <span className="brand-mark" aria-hidden="true">
          <span />
        </span>
        <span>
          <strong>DermaMap</strong>
          <small>VISIBLE ACNE EVIDENCE</small>
        </span>
      </a>
      <div className="header-center" aria-current="page">
        Analyze
      </div>
      <div
        className={`release-chip ${live ? "is-live" : ""}`}
        aria-label={`Model status: ${label}`}
        title={label}
      >
        <span className="status-dot" />
        <span>{label}</span>
      </div>
    </header>
  );
}
