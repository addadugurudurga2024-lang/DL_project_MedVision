export interface PipelineWorkflowNode {
  id: string;
  step: string;
  title: string;
  subtitle: string;
  description: string;
  backendRef: string;
  accent: 'cyan' | 'blue' | 'violet' | 'green';
  isOptionalBranch?: boolean;
}

export const RESEARCH_WORKFLOW_NODES: PipelineWorkflowNode[] = [
  {
    id: 'input',
    step: '01',
    title: 'Image Upload',
    subtitle: 'Multipart <= 50 MB',
    description:
      'Streams raw PNG, JPEG, or single-frame DICOM bytes through a 50 MB chunked upload guard without altering original pixels.',
    backendRef: 'read_bounded_upload()',
    accent: 'cyan',
  },
  {
    id: 'validation',
    step: '02',
    title: 'Phase 7 Validation',
    subtitle: '4-Tier Fail-Closed Gate',
    description:
      'Verifies binary magic signatures, decodes rasters or 16-bit DICOMs, strips PHI metadata, screens projection/anatomy, and checks is_inference_eligible.',
    backendRef: 'ValidationPipeline.validate()',
    accent: 'blue',
  },
  {
    id: 'preprocessing',
    step: '03',
    title: 'Phase 2 Preprocessing',
    subtitle: 'RGB 224x224 Single Norm',
    description:
      'Applies canonical RGB conversion, bilinear 224x224 resize, [0, 1] scaling, and ChestX-ray14 stats (mean=0.50591, std=0.25116) strictly once.',
    backendRef: 'get_eval_transforms()',
    accent: 'cyan',
  },
  {
    id: 'model',
    step: '04',
    title: 'DenseNet-121 Inference',
    subtitle: '6.96M Params (CPU)',
    description:
      'Single-load CPU DenseNet-121 baseline trained from scratch (weights=None) with SHA-256 checkpoint verification and eval() inference_mode().',
    backendRef: 'DenseNetModelManager',
    accent: 'blue',
  },
  {
    id: 'scores',
    step: '05',
    title: 'Sigmoid Scores',
    subtitle: '4 Independent Outputs',
    description:
      'Maps 4 logits via element-wise sigmoid to non-exclusive output scores across Cardiomegaly, Effusion, Pneumonia, and Pneumothorax.',
    backendRef: 'torch.sigmoid(logits)',
    accent: 'cyan',
  },
  {
    id: 'results',
    step: '06',
    title: 'Results Presentation',
    subtitle: 'Sanitized Analysis JSON',
    description:
      'Returns non-diagnostic sigmoid magnitudes, server stage timings, and sanitized validation summaries without exposing internal traces or PHI.',
    backendRef: 'AnalysisResponse',
    accent: 'cyan',
  },
  {
    id: 'history',
    step: '07',
    title: 'MongoDB History',
    subtitle: 'Metadata Persistence',
    description:
      'Persists sanitized metadata, scores, and timings to MongoDB analysis_history while strictly excluding raw images, base64 overlays, and PHI.',
    backendRef: 'AnalysisHistoryRepository',
    accent: 'green',
  },
];

export const OPTIONAL_EXPLAINABILITY_NODE: PipelineWorkflowNode = {
  id: 'explain',
  step: 'OPTIONAL',
  title: 'Grad-CAM Explainability',
  subtitle: 'Post-Analysis Branch · POST /api/v1/explain',
  description:
    'Invoked separately after analysis when the user re-submits or uses a staged radiograph: backpropagates a selected class logit onto model.features.norm5 ([1, 1024, 7, 7]) to return a blended overlay.',
  backendRef: 'DenseNetGradCAM',
  accent: 'violet',
  isOptionalBranch: true,
};

export type PhaseStatus = 'VERIFIED' | 'IMPLEMENTED' | 'AUDITED' | 'IN PROGRESS' | 'KNOWN LIMITATION';

export interface PhaseMilestone {
  id: string;
  phaseNumber: string;
  title: string;
  status: PhaseStatus;
  dateLabel: string;
  summary: string;
  objective: string;
  technologies: string[];
  achievements: string[];
  evidenceSources: string[];
  note?: string;
  subStages?: {
    id: string;
    title: string;
    dateLabel: string;
    highlights: string[];
  }[];
  hasRealArtifactPreview?: boolean;
}

export const PROJECT_PHASES: PhaseMilestone[] = [
  {
    id: 'phase-0',
    phaseNumber: 'Phase 0',
    title: 'Environment & Infrastructure',
    status: 'VERIFIED',
    dateLabel: 'Nov 2026',
    summary:
      'Provisioned isolated Python 3.12.5 CPU workstation environment, PyTorch CPU runtime, local MongoDB 8.2.3 service, React/Vite shell, and smoke verification.',
    objective:
      'Establish reproducible local CPU hardware bounds (~16 GB RAM, Windows 11 64-bit) and isolated dependencies before dataset or model work.',
    technologies: ['Python 3.12.5', 'PyTorch 2.15.0+cpu', 'MongoDB 8.2.3', 'Vite + React', 'FastAPI'],
    achievements: [
      'Configured isolated D:\\DL Project_Medical\\.venv environment avoiding C: drive pressure.',
      'Verified CPU-only PyTorch tensor execution, directory scaffolding, and smoke health checks.',
      'Validated hardware RAM (~16 GB) and disk headroom for NIH ChestX-ray14.',
    ],
    evidenceSources: ['tests/test_environment.py', 'backend/requirements.txt'],
  },
  {
    id: 'phase-1',
    phaseNumber: 'Phase 1',
    title: 'Dataset Acquisition & Verification',
    status: 'AUDITED',
    dateLabel: 'Nov 2026',
    summary:
      'Acquired and verified the NIH ChestX-ray14 corpus (112,120 radiographs across 30,805 unique patients and 14 original disease labels plus No Finding).',
    objective:
      'Verify archive completeness, image readability, metadata linkage, and integrity budgets prior to split partitioning.',
    technologies: ['NIH ChestX-ray14', 'Pandas', 'PIL', 'SHA-256 Checksums'],
    achievements: [
      'Verified all 112,120 frontal/thoracic scans across 30,805 unique patient IDs.',
      'Cataloged original 14 ChestX-ray14 pathology tags + No Finding while scoping modeling strictly to 4 selected pathologies.',
      'Audited corrupt/missing image boundaries and storage allocation.',
    ],
    evidenceSources: ['docs/phase_1A_complete_dataset_acquisition_report.md', 'docs/phase_1A_final_independent_audit.md'],
    note: 'Important distinction: NIH ChestX-ray14 contains 14 original labels + No Finding, whereas MedVision AI models are scoped exclusively to 4 target classes: Cardiomegaly, Effusion, Pneumonia, and Pneumothorax.',
  },
  {
    id: 'phase-2',
    phaseNumber: 'Phase 2',
    title: 'Preprocessing & Data Pipeline',
    status: 'VERIFIED',
    dateLabel: 'Nov 3, 2026',
    summary:
      'Constructed patient-exclusive splits (Train: 77,637 | Validation: 8,887 | Official Test: 25,596) and canonical dataset normalization statistics.',
    objective:
      'Prevent patient-level leakage across splits and establish exact single-pass preprocessing parity between training and inference.',
    technologies: ['torchvision.transforms', 'Patient-Grouped Splits', 'Dataset RGB Stats'],
    achievements: [
      'Partitioned 112,120 images / 30,805 patients with strictly zero patient overlap across splits.',
      'Sequestered 25,596 official test images completely untouched throughout downstream development.',
      'Verified training-split normalization stats: RGB, bilinear resize 224x224, ToTensor [0,1], mean=0.50591, std=0.25116 (no ImageNet normalization).',
    ],
    evidenceSources: ['ml/data/transforms.py', 'configs/data_config.yaml', 'docs/phase_2_final_reconciliation_report.md'],
  },
  {
    id: 'phase-3',
    phaseNumber: 'Phase 3',
    title: 'DenseNet-121 Baseline',
    status: 'IMPLEMENTED',
    dateLabel: 'Nov 4–5, 2026',
    summary:
      'Trained DenseNet-121 strictly from scratch (weights=None, Linear(1024, 4), 6,957,956 parameters) with inverse-prevalence BCEWithLogitsLoss on CPU.',
    objective:
      'Establish an audited, reproducible full-dataset Epoch 1 baseline model checkpoint without ImageNet pretraining.',
    technologies: ['DenseNet-121 (weights=None)', 'PyTorch CPU', 'BCEWithLogitsLoss', 'AdamW'],
    achievements: [
      'Reconstructed DenseNet-121 with fixed 4-class order: Cardiomegaly, Effusion, Pneumonia, Pneumothorax.',
      'Completed full-dataset Epoch 1 training on 77,637 radiographs on CPU (~14.83 hours) within <1 GB process RAM.',
      'Locked checkpoint best_model.pth with SHA-256 4f7fa8bbba4e9fc9c5928ef89992095c4d6311404f9af365f7a2f63b4e47062f.',
    ],
    evidenceSources: ['ml/models/densenet121_model.py', 'docs/phase_3_densenet121_epoch1_baseline_report.md'],
  },
  {
    id: 'phase-4',
    phaseNumber: 'Phase 4',
    title: 'ResNet-50 Comparison',
    status: 'VERIFIED',
    dateLabel: 'Nov 5, 2026',
    summary:
      'Conducted a controlled apples-to-apples CPU pilot (5,000 train / 1,000 val, Seed 42) comparing ResNet-50 (23.52M params) against DenseNet-121 (6.96M params).',
    objective:
      'Measure CPU compute cost, memory footprint, and Epoch 1 scratch convergence dynamics across candidate CNN backbones.',
    technologies: ['ResNet-50 (weights=None)', 'Controlled Seed-42 Pilot', 'CPU Throughput Profiling'],
    achievements: [
      'DenseNet-121 pilot achieved 2.97 img/s (29.6 min) and Macro AUROC 0.5146 vs ResNet-50 1.38 img/s (78.4 min) and Macro AUROC 0.4398 on the identical 5,000/1,000 split.',
      'Documented ResNet-50 parameter overhead (3.38x larger) and 2.15x slower CPU throughput per batch.',
      'Retained DenseNet-121 as the primary backend architecture based on CPU efficiency and initial feature-reuse convergence.',
    ],
    evidenceSources: ['docs/phase_4_densenet_resnet_comparison.md', 'artifacts/training/resnet50/phase4_comparison.json'],
    note: 'Research caveat: Controlled comparison covers Epoch 1 from scratch on a 5,000/1,000 subset and does not claim permanent superiority across multi-epoch training.',
  },
  {
    id: 'phase-5',
    phaseNumber: 'Phase 5',
    title: 'Evaluation, Thresholds & Calibration',
    status: 'AUDITED',
    dateLabel: 'Nov 5–6, 2026',
    summary:
      'Evaluated DenseNet-121 baseline across all 8,887 validation radiographs (2,791 patients), benchmarked decision thresholds, and fitted out-of-fold Platt calibrators.',
    objective:
      'Quantify baseline discrimination with patient-clustered bootstrap confidence intervals while isolating the 25,596-scan test set.',
    technologies: ['Scikit-Learn', '1,000-Replicate Patient Bootstrap', 'Platt Scaling', 'Brier Score / ECE'],
    achievements: [
      'Verified Validation Macro AUROC 0.6113 (95% CI [0.5750, 0.6480]) and Macro AP 0.0637 ([0.0535, 0.0763]) across N=8,887.',
      'Per-class AUROC: Effusion 0.6561, Pneumothorax 0.6215, Cardiomegaly 0.5864, Pneumonia 0.5810.',
      'Selected 5-fold cross-validated Platt Scaling over Isotonic Regression and Temperature Scaling (artifacts/training/phase5/phase5_6_probability_calibration/).',
    ],
    evidenceSources: [
      'docs/phase_5_3_comprehensive_model_evaluation_report.md',
      'docs/phase_5_6_final_calibration_decision.md',
      'artifacts/training/phase5/densenet121_validation_predictions.csv',
    ],
    note: 'Live API transparency: Because Epoch 1 baseline predictions are unvalidated clinically, Phase 8 serves raw logits and raw sigmoid outputs without asserting binary diagnostic thresholds.',
  },
  {
    id: 'phase-6',
    phaseNumber: 'Phase 6',
    title: 'Grad-CAM Explainability',
    status: 'VERIFIED',
    dateLabel: 'Nov 6–7, 2026',
    summary:
      'Engineered DenseNetGradCAM targeting model.features.norm5 ([1, 1024, 7, 7]) using raw logit backpropagation and positive-only ReLU attribution.',
    objective:
      'Provide transparent spatial attribution heatmaps without modifying saved checkpoint weights or leaking hooks/gradients.',
    technologies: ['Grad-CAM', 'model.features.norm5', 'OpenCV Colormap Blending', 'PyTorch Hooks'],
    achievements: [
      'Verified empirically why model.features.norm5 preserves full dense-block output channels vs denseblock4.denselayer16.conv2.',
      'Backpropagates raw unnormalized logits (y^c) to avoid post-sigmoid gradient saturation.',
      'Guaranteed tensor hook removal and zero_grad(set_to_none=True) inside finally blocks across 20 dedicated Grad-CAM tests.',
    ],
    evidenceSources: ['src/explainability/gradcam.py', 'docs/phase_6_gradcam_explainability_report.md'],
    hasRealArtifactPreview: true,
  },
  {
    id: 'phase-7',
    phaseNumber: 'Phase 7',
    title: 'Defensive Image Validation & Safety',
    status: 'AUDITED',
    dateLabel: 'Nov 7–17 / Nov 30, 2026',
    summary:
      'Implemented a fail-closed 4-tier validation subsystem covering magic-byte verification, raster decoding, DICOM processing, selected metadata sanitization, and screening gates.',
    objective:
      'Ensure corrupt files, executables, lateral projections, non-chest modalities, and unverified rasters cannot silently enter DenseNet-121 inference.',
    technologies: ['pydicom', 'Pillow Decompression Guard', 'Magic Byte Sniffing', 'Selected Metadata Sanitization', 'YAML Policy'],
    achievements: [
      'Enforces ValidationResult.is_inference_eligible (requires TechnicalStatus valid AND ScreeningDecision.ACCEPT).',
      'Handles LATERAL/LAT/LL/RL as UNSUPPORTED_PROJECTION and ordinary PNG/JPEG rasters without authoritative semantic OOD verification as fail-closed INDETERMINATE.',
      'Strips selected standard and private DICOM tags defensively from metadata summaries (does not detect/remove pixel-burned PHI) and enforces path-traversal sanitization.',
    ],
    evidenceSources: ['src/validation/validation_pipeline.py', 'configs/image_validation_config.yaml', 'docs/phase_7_final_technical_report.md'],
    note: 'Why valid images can still be rejected: A standard PNG/JPEG can pass structural decoding (TechnicalStatus.VALID) yet receive ScreeningDecision.INDETERMINATE because Phase 7 has no authoritative anatomical OOD classifier for non-DICOM files.',
  },
  {
    id: 'phase-8',
    phaseNumber: 'Phase 8',
    title: 'FastAPI Backend, MongoDB & Security Hardening',
    status: 'VERIFIED',
    dateLabel: 'Completed Nov 30, 2026',
    summary:
      'Built production-structured local FastAPI CPU backend, MongoDB AsyncMongoClient repository, independent Phase 8.1 audit, and Phase 8.2 reliability hardening.',
    objective:
      'Expose verified DenseNet-121 inference, Grad-CAM attribution, Phase 7 gating, and PHI-excluded MongoDB persistence over REST.',
    technologies: ['FastAPI 0.162.0', 'PyMongo AsyncMongoClient 4.20.2', 'Pydantic v2', 'Uvicorn CPU'],
    achievements: [
      'Implemented 9 REST operations across health, model metadata, /analyze, /explain, and /history CRUD.',
      'Verified exact Phase 2 preprocessing parity (mean=0.50591, std=0.25116 applied once, atol=1e-7) and zero raw image/PHI persistence in MongoDB.',
      'Historical verification record (Nov 30, 2026): 335 / 335 automated regression tests reported passing across 30 unittest modules (+5 Phase 0 standalone scripts).',
    ],
    evidenceSources: [
      'backend/app/main.py',
      'docs/phase_8_api_contract.md',
      'reports/phase8_audit/phase8_1_independent_audit_report.md',
      'reports/phase8_hardening/phase8_2_hardening_report.md',
    ],
    subStages: [
      {
        id: 'phase-8-1',
        title: 'Phase 8.1 — Independent Backend Audit',
        dateLabel: 'Nov 30, 2026',
        highlights: [
          'Read-only verification across Audits A–S covering preprocessing, SHA-256 hashes, Grad-CAM locks, MongoDB indexes, and upload bounds.',
          'Identified concurrency bounds (M-02A), Explain parameter ordering (M-02B), malformed DB record isolation (I-02), recursive PHI filter (J-01), doc caveats (A-02/Q-01), auth deferral (K-02), and stale Docker files (N-01).',
        ],
      },
      {
        id: 'phase-8-2',
        title: 'Phase 8.2 — Targeted Hardening',
        dateLabel: 'Nov 30, 2026',
        highlights: [
          'Added per-loop bounded async semaphore & queue ceiling (503 SERVICE_BUSY before upload buffering on /analyze).',
          'Validated /explain target_class & finite alpha before reading upload bytes.',
          'Added independent per-item HistoryItemSchema validation, sanitized 500 CORRUPT_HISTORY_RECORD handling, recursive nested PHI/binary key stripping, and README local-only security warnings.',
        ],
      },
    ],
  },
  {
    id: 'phase-9',
    phaseNumber: 'Phase 9',
    title: 'Interactive Research Frontend Platform',
    status: 'IN PROGRESS',
    dateLabel: 'Active Build',
    summary:
      'Building this React + Vite + TypeScript interactive workspace connecting live DenseNet-121 CPU inference, Grad-CAM heatmaps, validation telemetry, and MongoDB history.',
    objective:
      'Deliver an explainable AI research product interface with controlled motion, chart visualizations, accessible responsive UX, and live backend QA.',
    technologies: ['React 18', 'TypeScript', 'Vite', 'React Router', 'Framer Motion', 'Recharts', 'Lucide Icons', 'Sonner'],
    achievements: [
      'Full dark-first scientific design token system, collapsible responsive shell, and Framer Motion shared variants.',
      'Real-time cold-start backend readiness polling (~25s PyTorch import tolerance).',
      'Interactive analysis upload, multi-label sigmoid charts, interactive Grad-CAM side-by-side/comparison slider, MongoDB history explorer, Model Lab, and System Monitor.',
    ],
    evidenceSources: ['frontend/src/'],
  },
];

export interface DenseNetLayerNode {
  id: string;
  name: string;
  shortLabel: string;
  outputShape: string;
  stageType: 'input' | 'stem' | 'dense' | 'transition' | 'norm' | 'head' | 'output';
  purpose: string;
  receives: string;
  contributes: string;
  positionNote: string;
}

export const DENSENET_ARCHITECTURE_LAYERS: DenseNetLayerNode[] = [
  {
    id: 'input',
    name: 'Input Tensor',
    shortLabel: 'Input 224x224',
    outputShape: '[B, 3, 224, 224]',
    stageType: 'input',
    purpose: 'Canonical RGB chest radiograph tensor normalized strictly once using Phase 2 ChestX-ray14 mean & std.',
    receives: 'Phase 7 validated & eligible image resized bilinearly to 224x224.',
    contributes: 'Consistent intensity distribution centered around training statistics (mean=0.50591, std=0.25116).',
    positionNote: 'Stage 0 — Model entry point after Phase 7 + Phase 2 preprocessing.',
  },
  {
    id: 'conv0',
    name: 'Initial Convolution & Pooling',
    shortLabel: 'Stem Conv0 + Pool0',
    outputShape: '[B, 64, 56, 56]',
    stageType: 'stem',
    purpose: 'Extracts coarse edges, thoracic rib contours, and broad lung-field brightness gradients.',
    receives: '3-channel 224x224 float32 image tensor.',
    contributes: 'Downsamples spatial resolution by 4x to 56x56 across 64 initial feature maps.',
    positionNote: 'Stage 1 — Early spatial feature stem (features.conv0 -> norm0 -> relu0 -> pool0).',
  },
  {
    id: 'db1',
    name: 'Dense Block 1 (6 Layers)',
    shortLabel: 'Dense Block 1',
    outputShape: '[B, 256, 56, 56]',
    stageType: 'dense',
    purpose: 'Concatenates every layer output directly to subsequent layers (growth rate k=32), maximizing feature reuse.',
    receives: '64 feature maps from initial pooling.',
    contributes: 'Appends 6x32=192 feature maps while preserving early edge representations.',
    positionNote: 'Stage 2 — Early dense feature extraction at 56x56 resolution.',
  },
  {
    id: 't1',
    name: 'Transition Layer 1',
    shortLabel: 'Transition 1',
    outputShape: '[B, 128, 28, 28]',
    stageType: 'transition',
    purpose: 'Compresses channels by 0.5x via 1x1 conv and halves spatial dimensions with 2x2 average pooling.',
    receives: '256 concatenated channels at 56x56.',
    contributes: 'Compact 128-channel 28x28 map bounding parameter and compute growth.',
    positionNote: 'Stage 3 — Compression & downsampling bridge.',
  },
  {
    id: 'db2',
    name: 'Dense Block 2 (12 Layers)',
    shortLabel: 'Dense Block 2',
    outputShape: '[B, 512, 28, 28]',
    stageType: 'dense',
    purpose: 'Learns intermediate pulmonary textures, vascular markings, and cardiothoracic boundary structures.',
    receives: '128 compressed feature channels.',
    contributes: 'Accumulates 512 multi-scale feature channels.',
    positionNote: 'Stage 4 — Mid-level structural representation.',
  },
  {
    id: 't2',
    name: 'Transition Layer 2',
    shortLabel: 'Transition 2',
    outputShape: '[B, 256, 14, 14]',
    stageType: 'transition',
    purpose: 'Halves channel dimensionality and reduces spatial resolution to 14x14.',
    receives: '512 channels at 28x28.',
    contributes: 'Dense 256-channel 14x14 representation.',
    positionNote: 'Stage 5 — Mid-network compression bridge.',
  },
  {
    id: 'db3',
    name: 'Dense Block 3 (24 Layers)',
    shortLabel: 'Dense Block 3',
    outputShape: '[B, 1024, 14, 14]',
    stageType: 'dense',
    purpose: 'Deepest high-capacity dense block encoding regional radiographic patterns across hemithoraces and costophrenic angles.',
    receives: '256 channels at 14x14.',
    contributes: '1,024 high-level semantic channels.',
    positionNote: 'Stage 6 — Deep contextual representation (24 bottleneck layers).',
  },
  {
    id: 't3',
    name: 'Transition Layer 3',
    shortLabel: 'Transition 3',
    outputShape: '[B, 512, 7, 7]',
    stageType: 'transition',
    purpose: 'Compresses 1,024 channels to 512 and pools spatially to the final 7x7 grid.',
    receives: '1,024 channels at 14x14.',
    contributes: 'Compact 512-channel 7x7 input for final Dense Block 4.',
    positionNote: 'Stage 7 — Final spatial downsampling transition.',
  },
  {
    id: 'db4',
    name: 'Dense Block 4 (16 Layers)',
    shortLabel: 'Dense Block 4',
    outputShape: '[B, 1024, 7, 7]',
    stageType: 'dense',
    purpose: 'Integrates prior multi-scale features with 16 final dense bottleneck layers across the 7x7 spatial grid.',
    receives: '512 channels at 7x7.',
    contributes: 'Full 1,024-channel high-level representation.',
    positionNote: 'Stage 8 — Final convolutional block.',
  },
  {
    id: 'norm5',
    name: 'Final Batch Normalization (Grad-CAM Target)',
    shortLabel: 'features.norm5',
    outputShape: '[B, 1024, 7, 7]',
    stageType: 'norm',
    purpose: 'Stabilizes all 1,024 concatenated feature maps immediately before ReLU and global pooling; serves as MedVision AI approved Grad-CAM hook target.',
    receives: 'Unnormalized 1,024-channel Dense Block 4 output.',
    contributes: 'Normalized [1, 1024, 7, 7] activation & gradient maps for spatial class attribution.',
    positionNote: 'Stage 9 — Approved Phase 6 & Phase 8 Grad-CAM target layer.',
  },
  {
    id: 'head',
    name: 'Global Avg Pool + Linear(1024, 4)',
    shortLabel: 'Classifier Head',
    outputShape: '[B, 4] Logits',
    stageType: 'head',
    purpose: 'Pools 7x7 activations to a 1,024-d vector and projects linearly to 4 raw pathology logits.',
    receives: '[B, 1024, 7, 7] after ReLU & adaptive average pooling.',
    contributes: '4 raw unnormalized logits used for both sigmoid scoring and Grad-CAM differentiation.',
    positionNote: 'Stage 10 — Custom MedVision 4-output linear projection.',
  },
  {
    id: 'outputs',
    name: 'Four Independent Sigmoid Scores',
    shortLabel: '4 Sigmoid Outputs',
    outputShape: '[B, 4] in (0, 1)',
    stageType: 'output',
    purpose: 'Applies independent sigmoid activation sigma(z_c) per class (no softmax sum-to-1 constraint).',
    receives: '4 raw logits from Linear(1024, 4).',
    contributes: 'Non-exclusive scores for Cardiomegaly, Effusion, Pneumonia, and Pneumothorax.',
    positionNote: 'Stage 11 — Final API prediction vector.',
  },
];
