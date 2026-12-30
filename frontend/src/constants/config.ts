import type { TargetClass } from '../types/api';

const rawBase =
  typeof import.meta !== 'undefined' && import.meta.env
    ? import.meta.env.VITE_API_BASE_URL
    : undefined;
export const API_BASE_URL: string =
  typeof rawBase === 'string' && rawBase.trim().length > 0
    ? rawBase.trim().replace(/\/+$/, '')
    : 'http://127.0.0.1:8000';

export const API_V1_BASE = `${API_BASE_URL}/api/v1`;

export const MAX_UPLOAD_BYTES = 52_428_800; // 50 MB matching backend Settings.max_upload_bytes (DICOM ceiling)
export const MAX_RASTER_UPLOAD_BYTES = 31_457_280; // 30 MB matching configs/image_validation_config.yaml (PNG / JPEG ceiling)
export const DEFAULT_HISTORY_LIMIT = 20;
export const DEFAULT_EXPLAIN_ALPHA = 0.4;
export const MIN_EXPLAIN_ALPHA = 0.05;
export const MAX_EXPLAIN_ALPHA = 0.95;

export const TARGET_CLASSES: TargetClass[] = [
  'Cardiomegaly',
  'Effusion',
  'Pneumonia',
  'Pneumothorax',
];

export const MANDATORY_RESEARCH_DISCLAIMER =
  'MedVision AI is an educational and research prototype. It is not a medical device and is not intended for diagnosis, treatment, screening, or clinical decision-making. Model outputs and Grad-CAM visualizations are experimental and must not be used to guide patient care.';

export const STORAGE_KEYS = {
  SIDEBAR_COLLAPSED: 'medvision.ui.sidebar_collapsed.v1',
  AUTO_REFRESH_SYSTEM: 'medvision.ui.system_auto_refresh.v1',
} as const;
