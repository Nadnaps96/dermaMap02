import type { CaptureView, UploadMetadata } from "@/types/api";

const ACCEPTED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const MAX_BYTES = 15 * 1024 * 1024;

export class ImageInputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ImageInputError";
  }
}

function dimensions(objectUrl: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => {
      if (!image.naturalWidth || !image.naturalHeight) {
        reject(new ImageInputError("The image does not contain readable dimensions."));
        return;
      }
      resolve({ width: image.naturalWidth, height: image.naturalHeight });
    };
    image.onerror = () => reject(new ImageInputError("This image could not be decoded."));
    image.src = objectUrl;
  });
}

export async function readUpload(
  file: File,
  captureView: CaptureView = "unspecified",
): Promise<UploadMetadata> {
  if (!ACCEPTED_TYPES.has(file.type)) {
    throw new ImageInputError("Use a JPEG, PNG, or WebP image.");
  }
  if (file.size > MAX_BYTES) {
    throw new ImageInputError("Use an image smaller than 15 MB.");
  }
  if (!file.size) {
    throw new ImageInputError("The selected image is empty.");
  }

  const objectUrl = URL.createObjectURL(file);
  try {
    const { width, height } = await dimensions(objectUrl);
    return { file, objectUrl, width, height, captureView };
  } catch (error) {
    URL.revokeObjectURL(objectUrl);
    throw error;
  }
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
