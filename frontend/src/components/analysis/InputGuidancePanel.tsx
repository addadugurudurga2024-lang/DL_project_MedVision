import React from 'react';
import { ChevronDown, FileCheck, Lock, ShieldAlert } from 'lucide-react';
import {
  DICOM_ELIGIBILITY_CRITERIA,
  DIMENSION_REQUIREMENTS,
  PRIVACY_AND_BURNED_IN_PHI_NOTICE,
  SUPPORTED_DICOM_TRANSFER_SYNTAXES,
  THREE_CONCEPT_DISTINCTION,
  UNSUPPORTED_DICOM_TRANSFER_SYNTAXES,
  UPLOAD_FORMAT_SPECS,
} from '../../constants/inputGuidance';
import { Badge } from '../ui/Badge';
import { Card } from '../ui/Card';

export const InputGuidancePanel: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: compact ? '1fr' : 'repeat(auto-fit, minmax(260px, 1fr))',
          gap: 14,
        }}
      >
        {/* Card 1: 3-Status Eligibility Model */}
        <Card padding="18px">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 10 }}>
            <FileCheck size={17} style={{ color: 'var(--accent-cyan)' }} />
            <h3 style={{ margin: 0, fontSize: '0.96rem', fontWeight: 600 }}>
              Upload vs. Decode vs. Eligibility
            </h3>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
            {THREE_CONCEPT_DISTINCTION.map((item) => (
              <div
                key={item.step}
                style={{
                  padding: '8px 10px',
                  borderRadius: 9,
                  background: 'rgba(7, 11, 20, 0.5)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                  {item.step}
                </div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: 2 }}>
                  {item.detail}
                </div>
              </div>
            ))}
          </div>
        </Card>

        {/* Card 2: Supported File Types & Inference Gate */}
        <Card padding="18px">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, marginBottom: 10, flexWrap: 'wrap' }}>
            <h3 style={{ margin: 0, fontSize: '0.96rem', fontWeight: 600 }}>
              Supported Upload Formats
            </h3>
            <Badge tone="blue">Single-Frame 2D</Badge>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
            {UPLOAD_FORMAT_SPECS.map((spec) => (
              <div
                key={spec.id}
                style={{
                  padding: '8px 10px',
                  borderRadius: 9,
                  background: 'rgba(7, 11, 20, 0.5)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                  <strong style={{ fontSize: '0.82rem', color: 'var(--text-primary)' }}>
                    {spec.label} ({spec.extensions})
                  </strong>
                  <Badge tone={spec.id === 'dicom' ? 'cyan' : 'amber'}>Max {spec.maxSizeLabel}</Badge>
                </div>
                <div style={{ fontSize: '0.75rem', color: spec.id === 'dicom' ? 'var(--accent-cyan)' : '#fbbf24', marginTop: 3, fontWeight: 500 }}>
                  {spec.inferenceEligibilityRule}
                </div>
                <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', marginTop: 2 }}>
                  {spec.statusNote}
                </div>
              </div>
            ))}
          </div>
        </Card>

        {/* Card 3: Privacy & Burned-In Pixel PHI Warning */}
        <Card padding="18px">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 10 }}>
            <Lock size={17} style={{ color: 'var(--status-amber)' }} />
            <h3 style={{ margin: 0, fontSize: '0.96rem', fontWeight: 600 }}>
              Privacy &amp; Burned-In PHI Safeguards
            </h3>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8, fontSize: '0.78rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
            <div
              style={{
                padding: '9px 11px',
                borderRadius: 9,
                background: 'rgba(245, 158, 11, 0.08)',
                border: '1px solid rgba(245, 158, 11, 0.3)',
                color: '#fde68a',
              }}
            >
              <strong style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 3 }}>
                <ShieldAlert size={14} /> Burned-In Pixel Annotation Warning
              </strong>
              {PRIVACY_AND_BURNED_IN_PHI_NOTICE.burnedInWarning}
            </div>
            <p style={{ margin: 0 }}>{PRIVACY_AND_BURNED_IN_PHI_NOTICE.metadataScope}</p>
            <p style={{ margin: 0, color: 'var(--text-muted)' }}>
              {PRIVACY_AND_BURNED_IN_PHI_NOTICE.storageBoundary}
            </p>
          </div>
        </Card>
      </div>

      {/* Expandable DICOM Requirements & Transfer Syntaxes */}
      <details
        style={{
          borderRadius: '14px',
          background: 'var(--surface-1)',
          border: '1px solid var(--border-subtle)',
          padding: '12px 16px',
        }}
      >
        <summary
          style={{
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            fontSize: '0.86rem',
            fontWeight: 600,
            color: 'var(--text-primary)',
            listStyle: 'none',
          }}
        >
          <span>DICOM Technical Requirements, Supported Transfer Syntaxes &amp; Dimension Limits</span>
          <ChevronDown size={16} style={{ color: 'var(--text-muted)' }} aria-hidden="true" />
        </summary>

        <div style={{ marginTop: 14, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 14, fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
          <div>
            <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: 6 }}>
              DICOM Eligibility &amp; Geometry
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 4 }}>
              <li>
                Modalities: <span className="mono">{DICOM_ELIGIBILITY_CRITERIA.allowedModalities.join(', ')}</span> (rejects {DICOM_ELIGIBILITY_CRITERIA.rejectedModalities.join(', ')})
              </li>
              <li>
                Anatomy: <span className="mono">{DICOM_ELIGIBILITY_CRITERIA.allowedBodyParts.join(', ')}</span>
              </li>
              <li>
                View Position: <span className="mono">{DICOM_ELIGIBILITY_CRITERIA.allowedViewPositions.join(' / ')}</span> frontal only (rejects {DICOM_ELIGIBILITY_CRITERIA.rejectedViewPositions.join(', ')})
              </li>
              <li>
                Photometric: <span className="mono">{DICOM_ELIGIBILITY_CRITERIA.photometricInterpretations.join(', ')}</span>
              </li>
              <li>
                Dimensions: <span className="mono">{DIMENSION_REQUIREMENTS.minWidth}x{DIMENSION_REQUIREMENTS.minHeight}</span> to{' '}
                <span className="mono">{DIMENSION_REQUIREMENTS.maxWidth}x{DIMENSION_REQUIREMENTS.maxHeight}</span> (&lt;= 17M px, aspect {DIMENSION_REQUIREMENTS.minAspectRatio}–{DIMENSION_REQUIREMENTS.maxAspectRatio})
              </li>
              <li>{DICOM_ELIGIBILITY_CRITERIA.frameRequirement}</li>
            </ul>
            <p style={{ margin: '8px 0 0', color: 'var(--text-muted)' }}>
              {DICOM_ELIGIBILITY_CRITERIA.metadataLimitation}
            </p>
          </div>

          <div>
            <div style={{ fontWeight: 600, color: 'var(--text-primary)', marginBottom: 6 }}>
              Verified Transfer Syntaxes (Python Runtime Decoders)
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 3 }}>
              {SUPPORTED_DICOM_TRANSFER_SYNTAXES.map((ts) => (
                <li key={ts.uid}>
                  <span className="mono" style={{ color: 'var(--accent-cyan)' }}>{ts.uid}</span> — {ts.name} ({ts.compression})
                </li>
              ))}
            </ul>
            <div style={{ fontWeight: 600, color: '#fca5a5', marginTop: 8, marginBottom: 4 }}>
              Unsupported Transfer Syntaxes (Rejected 415)
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 3 }}>
              {UNSUPPORTED_DICOM_TRANSFER_SYNTAXES.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      </details>
    </div>
  );
};
