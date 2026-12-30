export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes)) {
    return '—';
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatUtcTimestamp(isoString: string | null | undefined): string {
  if (!isoString) {
    return '—';
  }
  const d = new Date(isoString);
  if (Number.isNaN(d.getTime())) {
    return isoString;
  }
  return d.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) {
    return '—';
  }
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)} s`;
  }
  return `${Math.round(ms)} ms`;
}

export function formatScorePercent(score: number): string {
  if (!Number.isFinite(score)) {
    return '0.0%';
  }
  return `${(score * 100).toFixed(1)}%`;
}

export function isDicomFilename(filename: string): boolean {
  const lower = filename.toLowerCase();
  return lower.endsWith('.dcm') || lower.endsWith('.dicom');
}

export function isBrowserPreviewableRaster(file: File): boolean {
  const lower = file.name.toLowerCase();
  return (
    file.type === 'image/png' ||
    file.type === 'image/jpeg' ||
    lower.endsWith('.png') ||
    lower.endsWith('.jpg') ||
    lower.endsWith('.jpeg')
  );
}

export function getTopPrediction<T extends { label: string; score: number }>(
  predictions: T[] | undefined | null
): T | null {
  if (!predictions || predictions.length === 0) {
    return null;
  }
  return predictions.reduce((best, cur) => (cur.score > best.score ? cur : best), predictions[0]);
}
