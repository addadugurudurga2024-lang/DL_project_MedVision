/**
 * MedVision AI — Single Authoritative Frontend Input Guidance Contract
 *
 * Strictly aligned with:
 * - configs/image_validation_config.yaml
 * - src/validation/{file_validator,image_decoder,dicom_validator,content_screening}.py
 * - Runtime codecs verified in Python .venv (pydicom 3.0.2 + Pillow 13.0.0)
 */

export const MAX_RASTER_UPLOAD_BYTES = 31_457_280; // 30 MB (PNG / JPEG)
export const MAX_DICOM_UPLOAD_BYTES = 52_428_800; // 50 MB (DICOM)

export const DIMENSION_REQUIREMENTS = {
  minWidth: 64,
  minHeight: 64,
  maxWidth: 4096,
  maxHeight: 4096,
  maxPixels: 17_000_000,
  minAspectRatio: 0.33,
  maxAspectRatio: 3.0,
} as const;

export interface FormatSupportSpec {
  id: 'dicom' | 'png' | 'jpeg';
  label: string;
  extensions: string;
  maxSizeLabel: string;
  uploadAccepted: boolean;
  decodingSupported: boolean;
  inferenceEligibilityRule: string;
  statusNote: string;
}

export const UPLOAD_FORMAT_SPECS: FormatSupportSpec[] = [
  {
    id: 'dicom',
    label: 'DICOM Radiograph',
    extensions: '.dcm, .dicom (or extensionless with DICM header)',
    maxSizeLabel: '50 MB',
    uploadAccepted: true,
    decodingSupported: true,
    inferenceEligibilityRule: 'Eligible ONLY when single-frame 2D frontal chest criteria pass',
    statusNote:
      'Requires Modality in CR/DX/RG, BodyPartExamined in CHEST/THORAX, ViewPosition in PA/AP, supported transfer syntax, and MONOCHROME1/MONOCHROME2/RGB.',
  },
  {
    id: 'png',
    label: 'PNG Raster Image',
    extensions: '.png',
    maxSizeLabel: '30 MB',
    uploadAccepted: true,
    decodingSupported: true,
    inferenceEligibilityRule: 'Experimental research inference allowed after technical validation',
    statusNote:
      'Raster image passed technical validation when decoded cleanly. Semantic chest-X-ray eligibility remains UNVERIFIED; experimental model inference is permitted for research purposes only.',
  },
  {
    id: 'jpeg',
    label: 'JPEG Raster Image',
    extensions: '.jpg, .jpeg',
    maxSizeLabel: '30 MB',
    uploadAccepted: true,
    decodingSupported: true,
    inferenceEligibilityRule: 'Experimental research inference allowed after technical validation',
    statusNote:
      'Raster image passed technical validation when decoded cleanly. Semantic chest-X-ray eligibility remains UNVERIFIED; experimental model inference is permitted for research purposes only.',
  },
];

export const THREE_CONCEPT_DISTINCTION = [
  {
    step: '1. Accepted for Upload & Technical Validation',
    detail:
      'File has non-zero bytes within size limits (PNG/JPEG <= 30 MB, DICOM <= 50 MB), matches binary magic bytes, and passes decoding/integrity checks.',
  },
  {
    step: '2. Semantic Chest-X-Ray Screening',
    detail:
      'DICOM files use Modality (CR/DX/RG), BodyPart (CHEST/THORAX), and ViewPosition (PA/AP) tags strictly. Ordinary PNG/JPEG rasters remain UNVERIFIED.',
  },
  {
    step: '3. Experimental Inference & Explicit Saving',
    detail:
      'Technically valid PNG/JPEG images and eligible DICOMs can run DenseNet-121 research inference. Results stay transient until you click Save to History.',
  },
] as const;

export const DICOM_ELIGIBILITY_CRITERIA = {
  allowedModalities: ['CR', 'DX', 'RG'],
  rejectedModalities: ['CT', 'MR', 'MRI', 'US', 'NM', 'PT', 'XA'],
  allowedBodyParts: ['CHEST', 'THORAX'],
  allowedViewPositions: ['PA', 'AP'],
  rejectedViewPositions: ['LATERAL', 'LAT', 'LL', 'RL'],
  photometricInterpretations: ['MONOCHROME1 (auto-inverted)', 'MONOCHROME2', 'RGB'],
  frameRequirement: 'Single-frame 2D projection only (multi-frame DICOMs are rejected).',
  metadataLimitation:
    'In this prototype, DICOM Modality, BodyPartExamined, and ViewPosition tags act as supporting evidence and are not independent proof of anatomical pixel content.',
} as const;

export const SUPPORTED_DICOM_TRANSFER_SYNTAXES = [
  { uid: '1.2.840.10008.1.2', name: 'Implicit VR Little Endian', compression: 'Uncompressed' },
  { uid: '1.2.840.10008.1.2.1', name: 'Explicit VR Little Endian', compression: 'Uncompressed' },
  { uid: '1.2.840.10008.1.2.1.99', name: 'Deflated Explicit VR Little Endian', compression: 'Deflate' },
  { uid: '1.2.840.10008.1.2.2', name: 'Explicit VR Big Endian', compression: 'Uncompressed' },
  { uid: '1.2.840.10008.1.2.5', name: 'RLE Lossless', compression: 'Encapsulated (pydicom)' },
  { uid: '1.2.840.10008.1.2.4.50', name: 'JPEG Baseline (Process 1)', compression: 'Encapsulated (Pillow)' },
  { uid: '1.2.840.10008.1.2.4.51', name: 'JPEG Extended (Process 2 & 4)', compression: 'Encapsulated (Pillow)' },
  { uid: '1.2.840.10008.1.2.4.90', name: 'JPEG 2000 (Lossless Only)', compression: 'Encapsulated (Pillow)' },
  { uid: '1.2.840.10008.1.2.4.91', name: 'JPEG 2000', compression: 'Encapsulated (Pillow)' },
] as const;

export const UNSUPPORTED_DICOM_TRANSFER_SYNTAXES = [
  'JPEG Lossless Process 14 / SV1 (1.2.840.10008.1.2.4.57, .70)',
  'JPEG-LS Lossless / Near-Lossless (1.2.840.10008.1.2.4.80, .81)',
  'HTJ2K (1.2.840.10008.1.2.4.201–.203) & MPEG/H.264/HEVC video syntaxes',
] as const;

export const PRIVACY_AND_BURNED_IN_PHI_NOTICE = {
  title: 'Selected Metadata Sanitization & Burned-In Pixel Annotation Warning',
  metadataScope:
    'The backend strips selected standard DICOM patient/institution tags, private odd-group tags, curves, overlays, and nested sequence items defensively. This is selected metadata sanitization — not full HIPAA/GDPR de-identification.',
  burnedInWarning:
    'Patient names, IDs, dates, accession numbers, or hospital names burned directly into radiograph pixels are NOT detected or removed by the current system. Do not upload identifiable clinical images.',
  storageBoundary:
    'Original image bytes, pixel arrays, and DICOM headers are never stored in MongoDB or browser storage (localStorage / sessionStorage / IndexedDB).',
} as const;
