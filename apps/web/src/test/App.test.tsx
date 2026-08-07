import { StrictMode } from "react";

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { App } from "@/App";

const modelStatus = {
  release_loaded: false,
  analysis_enabled: false,
  clinical_accuracy_established: false,
  physical_depth_supported: false,
  environment: "test",
};

const preflight = {
  schema_version: "dermamap-image-preflight.1",
  accepted: true,
  image: {
    encoded_sha256: "a".repeat(64),
    encoded_bytes: 5,
    detected_format: "jpeg",
    detected_media_type: "image/jpeg",
    original_width_px: 1024,
    original_height_px: 1280,
    oriented_width_px: 1024,
    oriented_height_px: 1280,
    exif_orientation_applied: false,
    metadata_retained_for_analysis: false,
  },
  resolution_band: "standard",
  warnings: [],
  diagnostic_result_produced: false,
  physical_depth_mm: null,
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/**
 * Route the mock by URL rather than by call order.
 *
 * The app probes /v1/clinic on mount to decide whether this deployment stores
 * patients. Sequential `mockResolvedValueOnce` chains break the moment any new
 * request is added, so each route answers for itself. A 404 on the clinic path
 * is what a stateless deployment genuinely returns.
 */
function routedFetch(routes: { match: string; response: () => Response }[]) {
  return vi.fn(async (input: RequestInfo | URL) => {
    const url = typeof input === "string" ? input : input.toString();
    for (const route of routes) {
      if (url.includes(route.match)) return route.response();
    }
    return jsonResponse({ detail: "not found" }, 404);
  });
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("DermaMap web", () => {
  it("starts without fabricated findings", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(modelStatus)));
    render(<App />);

    expect(screen.getByText("No analysis yet")).toBeInTheDocument();
    expect(screen.queryByText("Preview only · no findings")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /run visible-evidence analysis/i })).toBeDisabled();
    await waitFor(() => expect(screen.getByText("Release not loaded")).toBeInTheDocument());
  });

  it("does not report an API failure when StrictMode aborts the first status request", async () => {
    let requestCount = 0;
    vi.stubGlobal(
      "fetch",
      vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
        requestCount += 1;
        if (requestCount === 1) {
          return new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener("abort", () => {
              reject(new DOMException("Request aborted", "AbortError"));
            });
          });
        }
        return Promise.resolve(jsonResponse(modelStatus));
      }),
    );

    render(
      <StrictMode>
        <App />
      </StrictMode>,
    );

    await waitFor(() => expect(screen.getByText("Release not loaded")).toBeInTheDocument());
    expect(screen.queryByText("API status unavailable")).not.toBeInTheDocument();
  });

  it("renders release-not-loaded as unavailable, never clear skin", async () => {
    const fetchMock = routedFetch([
      { match: "/v1/model", response: () => jsonResponse(modelStatus) },
      { match: "/v1/preflight", response: () => jsonResponse(preflight) },
      {
        match: "/v1/analyze",
        response: () =>
          jsonResponse(
            {
              detail: {
                code: "release_not_configured",
                message: "No checksum-bound model release package is configured.",
                findings: [],
                physical_depth_mm: null,
              },
            },
            503,
          ),
      },
    ]);
    vi.stubGlobal("fetch", fetchMock);
    const user = userEvent.setup();
    render(<App />);

    const file = new File(["image"], "clinic-capture.jpg", { type: "image/jpeg" });
    await user.upload(screen.getByLabelText("Upload facial image"), file);
    expect(await screen.findByText("clinic-capture.jpg")).toBeInTheDocument();
    expect(await screen.findByText("Server preflight accepted")).toBeInTheDocument();
    expect(screen.getByText("Preview only · no findings")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /run visible-evidence analysis/i }));

    expect(await screen.findByText("Analysis is not available")).toBeInTheDocument();
    expect(
      screen.getByText(/The image was not classified as clear skin/i),
    ).toBeInTheDocument();
    expect(screen.queryByText(/evidence locations returned/i)).not.toBeInTheDocument();
  });

  it("rejects unsupported files before calling analysis", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse(modelStatus)));
    const user = userEvent.setup();
    render(<App />);

    const file = new File(["not an image"], "notes.pdf", { type: "application/pdf" });
    const input = screen.getByLabelText("Upload facial image") as HTMLInputElement;
    fireEvent.change(input, { target: { files: [file] } });
    expect(await screen.findByText("Use a JPEG, PNG, or WebP image.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /run visible-evidence analysis/i })).toBeDisabled();
  });
});
