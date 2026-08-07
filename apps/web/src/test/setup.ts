import "@testing-library/jest-dom/vitest";

class FakeImage {
  naturalWidth = 1024;
  naturalHeight = 1280;
  onload: null | (() => void) = null;
  onerror: null | (() => void) = null;

  set src(_value: string) {
    queueMicrotask(() => this.onload?.());
  }
}

Object.defineProperty(globalThis, "Image", { value: FakeImage, writable: true });
Object.defineProperty(URL, "createObjectURL", {
  value: () => "blob:test-image",
  writable: true,
});
Object.defineProperty(URL, "revokeObjectURL", {
  value: () => undefined,
  writable: true,
});

