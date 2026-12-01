export const DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024 // 10 MiB

export const ALLOWED_IMAGE_MIME_TYPES = new Set(['image/png', 'image/jpeg'])

export function hasValidImageSignature(bytes: Uint8Array): 'image/png' | 'image/jpeg' | null {
  if (bytes.length >= 8) {
    const isPng =
      bytes[0] === 0x89 &&
      bytes[1] === 0x50 &&
      bytes[2] === 0x4e &&
      bytes[3] === 0x47 &&
      bytes[4] === 0x0d &&
      bytes[5] === 0x0a &&
      bytes[6] === 0x1a &&
      bytes[7] === 0x0a
    if (isPng) return 'image/png'
  }
  if (bytes.length >= 3) {
    const isJpeg = bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff
    if (isJpeg) return 'image/jpeg'
  }
  return null
}

export type UploadCheckResult =
  | { valid: true; detectedMime: 'image/png' | 'image/jpeg' }
  | { valid: false; reason: string }

export async function validateUploadFile(
  file: File,
  maxBytes: number = DEFAULT_MAX_UPLOAD_BYTES,
): Promise<UploadCheckResult> {
  if (file.size === 0) {
    return { valid: false, reason: 'Uploaded file is empty (0 bytes).' }
  }
  if (file.size > maxBytes) {
    const limitMb = (maxBytes / (1024 * 1024)).toFixed(0)
    return {
      valid: false,
      reason: `File size ${(file.size / (1024 * 1024)).toFixed(2)} MiB exceeds the ${limitMb} MiB limit.`,
    }
  }
  if (file.type && !ALLOWED_IMAGE_MIME_TYPES.has(file.type.toLowerCase())) {
    return {
      valid: false,
      reason: `Unsupported file type '${file.type}'. Only PNG and JPEG images are accepted.`,
    }
  }
  const headerBuf = new Uint8Array(await file.slice(0, 8).arrayBuffer())
  const detectedMime = hasValidImageSignature(headerBuf)
  if (!detectedMime) {
    return {
      valid: false,
      reason: 'Invalid image signature: file bytes do not match a valid PNG or JPEG header.',
    }
  }
  return { valid: true, detectedMime }
}
