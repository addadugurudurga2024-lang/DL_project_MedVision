import React from 'react';
import { Cpu, Database, Eye, Layers, Server, ShieldAlert, ShieldCheck } from 'lucide-react';
import {
  DICOM_ELIGIBILITY_CRITERIA,
  PRIVACY_AND_BURNED_IN_PHI_NOTICE,
  SUPPORTED_DICOM_TRANSFER_SYNTAXES,
  UPLOAD_FORMAT_SPECS,
} from '../constants/inputGuidance';
import { Badge } from '../components/ui/Badge';
import { Card } from '../components/ui/Card';
import { DisclaimerBanner } from '../components/ui/States';

export const AboutPage: React.FC = () => {
  const sections = [
    {
      title: 'Project Purpose & Research Objectives',
      icon: Layers,
      tone: 'cyan' as const,
      content:
        'MedVision AI explores reproducible deep learning pipelines for thoracic radiograph research: patient-exclusive splitting, single-pass dataset normalization, baseline scratch training on CPU, fail-closed input screening, Grad-CAM visual attribution, and transparent REST serving.',
    },
    {
      title: 'Dataset — NIH ChestX-ray14',
      icon: Database,
      tone: 'blue' as const,
      content:
        'Built on 112,120 chest radiographs across 30,805 unique patients (14 original pathology labels plus No Finding), strictly partitioned into Train (77,637), Validation (8,887), and an untouched Official Test Split (25,596) with zero patient leakage. MedVision AI models focus exclusively on 4 target classes: Cardiomegaly, Effusion, Pneumonia, and Pneumothorax.',
    },
    {
      title: 'Model — DenseNet-121 Epoch 1 Baseline',
      icon: Cpu,
      tone: 'cyan' as const,
      content:
        'Trained from scratch (weights=None, 6,957,956 parameters, Linear(1024, 4)) using Phase 2 RGB 224x224 normalization (mean=0.50591, std=0.25116, no ImageNet weights). Evaluated on the 8,887-scan validation split with Macro AUROC 0.6113 (95% CI [0.5750, 0.6480]). Live endpoints return unthresholded raw logits and sigmoid outputs.',
    },
    {
      title: 'Explainability — Grad-CAM Attribution',
      icon: Eye,
      tone: 'violet' as const,
      content:
        'DenseNetGradCAM attaches forward/backward tensor hooks to model.features.norm5 ([1, 1024, 7, 7]) using raw class logits and ReLU positive-only rectification, producing coarse spatial attribution overlays blended via COLORMAP_JET.',
    },
    {
      title: 'Defensive Validation & Research Gate',
      icon: ShieldCheck,
      tone: 'green' as const,
      content:
        'Phase 7 inspects binary magic bytes, validates PNG/JPEG rasters (<=30 MB) and single-frame DICOMs (<=50 MB), strips selected DICOM metadata defensively, and rejects corrupt/lateral/incompatible scans. Technically valid PNG/JPEG inputs permit experimental research inference with semantic eligibility explicitly labeled UNVERIFIED; analysis results remain transient until explicitly saved to MongoDB.',
    },
    {
      title: 'Backend Architecture & Local Safety',
      icon: Server,
      tone: 'blue' as const,
      content:
        'Powered by FastAPI, PyTorch CPU inference_mode(), bounded async concurrency control, and MongoDB analysis_history metadata persistence. Intended strictly for local single-user development on 127.0.0.1 without public exposure or browser image/PHI storage.',
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <Card glass glow="cyan" padding="24px">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8, flexWrap: 'wrap' }}>
          <Badge tone="cyan">MedVision AI</Badge>
          <Badge tone="violet">Educational &amp; Research Prototype</Badge>
        </div>
        <h2 style={{ fontSize: '1.6rem', fontWeight: 700, marginBottom: 8 }}>
          Intelligence Behind Medical Imaging
        </h2>
        <p style={{ margin: 0, maxWidth: 820, fontSize: '0.94rem', color: 'var(--text-secondary)' }}>
          An explainable AI research platform exploring deep learning, medical image analysis, model
          evaluation, image validation, and visual interpretability.
        </p>
      </Card>

      <DisclaimerBanner />

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(290px, 1fr))', gap: 16 }}>
        {sections.map((sec) => {
          const Icon = sec.icon;
          return (
            <Card key={sec.title} padding="20px">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                <Icon
                  size={19}
                  style={{
                    color:
                      sec.tone === 'violet'
                        ? 'var(--accent-violet)'
                        : sec.tone === 'green'
                          ? 'var(--status-green)'
                          : sec.tone === 'blue'
                            ? 'var(--accent-blue)'
                            : 'var(--accent-cyan)',
                  }}
                />
                <h3 style={{ margin: 0, fontSize: '1.02rem', fontWeight: 600 }}>{sec.title}</h3>
              </div>
              <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                {sec.content}
              </p>
            </Card>
          );
        })}
      </div>

      {/* Explicit Technical Stack & Limitations */}
      <Card padding="22px">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 12 }}>
          <ShieldAlert size={18} style={{ color: 'var(--status-amber)' }} />
          <h3 style={{ margin: 0, fontSize: '1.05rem', fontWeight: 600 }}>
            Known System Limitations &amp; Responsible Scope
          </h3>
        </div>
        <ul style={{ margin: 0, paddingLeft: 20, fontSize: '0.86rem', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 6 }}>
          <li>
            <strong>Not Clinically Validated:</strong> Epoch 1 DenseNet-121 baseline scores are research
            artifacts, not calibrated clinical diagnoses or screening clearances.
          </li>
          <li>
            <strong>Experimental Raster Policy:</strong> {UPLOAD_FORMAT_SPECS[1].label}/{UPLOAD_FORMAT_SPECS[2].label} files (&lt;=30 MB) pass technical validation and can run research inference with semantic eligibility explicitly labeled <span className="mono">UNVERIFIED</span> (arbitrary non-radiographs yield meaningless scores). Eligible DICOM inference requires single-frame frontal chest scans (<span className="mono">{DICOM_ELIGIBILITY_CRITERIA.allowedModalities.join('/')}</span>, <span className="mono">{DICOM_ELIGIBILITY_CRITERIA.allowedBodyParts.join('/')}</span>, <span className="mono">{DICOM_ELIGIBILITY_CRITERIA.allowedViewPositions.join('/')}</span>, &lt;=50 MB) across {SUPPORTED_DICOM_TRANSFER_SYNTAXES.length} verified transfer syntaxes.
          </li>
          <li>
            <strong>Privacy &amp; Pixel Annotations:</strong> {PRIVACY_AND_BURNED_IN_PHI_NOTICE.burnedInWarning}
          </li>
          <li>
            <strong>Coarse Localization Only:</strong> Grad-CAM maps upsample 7x7 DenseNet feature grids and
            never represent pixel-accurate lesion boundaries.
          </li>
          <li>
            <strong>Local Prototype Boundary:</strong> Backend API lacks user authentication and rate limiting and
            must remain bound to localhost (<span className="mono">127.0.0.1</span>).
          </li>
        </ul>

        <div style={{ marginTop: 16, display: 'flex', flexWrap: 'wrap', gap: 8 }}>
          {['React 18', 'TypeScript', 'Vite', 'React Router', 'Framer Motion', 'Recharts', 'Lucide Icons', 'FastAPI', 'PyTorch CPU', 'DenseNet-121', 'Grad-CAM', 'MongoDB 8.2'].map((tag) => (
            <Badge key={tag} tone="neutral">
              {tag}
            </Badge>
          ))}
        </div>
      </Card>
    </div>
  );
};
