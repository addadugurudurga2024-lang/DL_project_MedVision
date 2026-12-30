import React, { useMemo, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  FileCode2,
  GitBranch,
  Search,
} from 'lucide-react';
import { Badge } from '../components/ui/Badge';
import { Card } from '../components/ui/Card';
import { DisclaimerBanner } from '../components/ui/States';
import { PROJECT_PHASES } from '../constants/researchData';

export const ProjectJourneyPage: React.FC = () => {
  const prefersReduced = useReducedMotion();
  const [expandedId, setExpandedId] = useState<string>('phase-8');
  const [searchTerm, setSearchTerm] = useState<string>('');

  const filteredPhases = useMemo(() => {
    const q = searchTerm.trim().toLowerCase();
    if (!q) {
      return PROJECT_PHASES;
    }
    return PROJECT_PHASES.filter(
      (p) =>
        p.title.toLowerCase().includes(q) ||
        p.phaseNumber.toLowerCase().includes(q) ||
        p.summary.toLowerCase().includes(q) ||
        p.technologies.some((t) => t.toLowerCase().includes(q))
    );
  }, [searchTerm]);

  const jumpToPhase = (id: string) => {
    setExpandedId(id);
    const el = document.getElementById(`journey-${id}`);
    el?.scrollIntoView({ behavior: prefersReduced ? 'auto' : 'smooth', block: 'start' });
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Header + Search */}
      <Card glass glow="violet" padding="22px">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 14, flexWrap: 'wrap', marginBottom: 16 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
              <GitBranch size={19} style={{ color: 'var(--accent-violet)' }} />
              <h2 style={{ margin: 0, fontSize: '1.25rem', fontWeight: 700 }}>
                MedVision AI — End-to-End Engineering Journey
              </h2>
            </div>
            <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
              Documented engineering milestones from Phase 0 infrastructure through Phase 8.2 hardening,
              with Phase 9 UI marked <span className="mono">IN PROGRESS</span>.
            </p>
          </div>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              background: 'var(--bg-void)',
              border: '1px solid var(--border-subtle)',
              borderRadius: 10,
              padding: '0 12px',
              minWidth: 240,
            }}
          >
            <Search size={14} style={{ color: 'var(--text-muted)' }} />
            <input
              type="text"
              aria-label="Filter project phases"
              placeholder="Search phases or tech (e.g. Grad-CAM)..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              style={{
                width: '100%',
                background: 'transparent',
                border: 'none',
                color: 'var(--text-primary)',
                padding: '9px 0',
                fontSize: '0.84rem',
                outline: 'none',
              }}
            />
          </div>
        </div>

        {/* Desktop Horizontal Phase Navigator */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(112px, 1fr))',
            gap: 8,
          }}
        >
          {PROJECT_PHASES.map((phase) => {
            const active = expandedId === phase.id;
            const inProgress = phase.status === 'IN PROGRESS';
            return (
              <button
                key={phase.id}
                type="button"
                onClick={() => jumpToPhase(phase.id)}
                style={{
                  textAlign: 'left',
                  padding: '9px 10px',
                  borderRadius: '10px',
                  cursor: 'pointer',
                  background: active
                    ? 'rgba(167, 139, 250, 0.16)'
                    : 'rgba(17, 26, 43, 0.85)',
                  border: active
                    ? '1px solid var(--accent-violet)'
                    : inProgress
                      ? '1px solid rgba(94, 231, 242, 0.4)'
                      : '1px solid var(--border-subtle)',
                  color: 'var(--text-primary)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 3,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.73rem' }}>
                  <span className="mono" style={{ color: inProgress ? 'var(--accent-cyan)' : 'var(--accent-violet)', fontWeight: 600 }}>
                    {phase.phaseNumber}
                  </span>
                  {inProgress ? (
                    <Clock size={12} style={{ color: 'var(--accent-cyan)' }} />
                  ) : (
                    <CheckCircle2 size={12} style={{ color: 'var(--status-green)' }} />
                  )}
                </div>
                <div style={{ fontSize: '0.74rem', fontWeight: 500, color: 'var(--text-secondary)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                  {phase.title}
                </div>
              </button>
            );
          })}
        </div>
      </Card>

      {/* Vertical Detailed Timeline */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 14, position: 'relative' }}>
        {filteredPhases.map((phase, index) => {
          const isExpanded = expandedId === phase.id;
          const inProgress = phase.status === 'IN PROGRESS';

          return (
            <motion.div
              key={phase.id}
              id={`journey-${phase.id}`}
              initial={prefersReduced ? undefined : { opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={prefersReduced ? { duration: 0 } : { delay: index * 0.03, duration: 0.25 }}
            >
              <Card
                padding="0"
                glow={inProgress ? 'cyan' : isExpanded ? 'violet' : 'none'}
              >
                <button
                  type="button"
                  aria-expanded={isExpanded}
                  onClick={() => setExpandedId(isExpanded ? '' : phase.id)}
                  style={{
                    width: '100%',
                    textAlign: 'left',
                    background: 'transparent',
                    border: 'none',
                    padding: '18px 22px',
                    color: 'var(--text-primary)',
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 16,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'flex-start', gap: 14, minWidth: 0 }}>
                    <div
                      style={{
                        width: 40,
                        height: 40,
                        borderRadius: '11px',
                        background: inProgress ? 'var(--accent-cyan-dim)' : 'var(--status-green-dim)',
                        border: `1px solid ${
                          inProgress ? 'rgba(94, 231, 242, 0.35)' : 'rgba(34, 197, 94, 0.32)'
                        }`,
                        color: inProgress ? 'var(--accent-cyan)' : 'var(--status-green)',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        flexShrink: 0,
                      }}
                    >
                      {inProgress ? <Clock size={18} /> : <CheckCircle2 size={18} />}
                    </div>

                    <div style={{ minWidth: 0 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 4 }}>
                        <span className="mono" style={{ fontSize: '0.8rem', fontWeight: 700, color: 'var(--accent-cyan)' }}>
                          {phase.phaseNumber}
                        </span>
                        <h3 style={{ margin: 0, fontSize: '1.06rem', fontWeight: 600 }}>
                          {phase.title}
                        </h3>
                        <Badge
                          tone={
                            phase.status === 'IN PROGRESS'
                              ? 'cyan'
                              : phase.status === 'AUDITED'
                                ? 'blue'
                                : phase.status === 'IMPLEMENTED'
                                  ? 'violet'
                                  : phase.status === 'KNOWN LIMITATION'
                                    ? 'amber'
                                    : 'green'
                          }
                          pulse={inProgress}
                          dot={inProgress}
                        >
                          {phase.status}
                        </Badge>
                        <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                          {phase.dateLabel}
                        </span>
                      </div>
                      <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
                        {phase.summary}
                      </p>
                    </div>
                  </div>

                  <div style={{ color: 'var(--text-secondary)', flexShrink: 0 }}>
                    {isExpanded ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
                  </div>
                </button>

                {isExpanded && (
                  <div
                    style={{
                      padding: '0 22px 22px',
                      borderTop: '1px solid var(--border-subtle)',
                      paddingTop: 18,
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 16,
                    }}
                  >
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 16 }}>
                      <div>
                        <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginBottom: 4 }}>
                          Technical Objective
                        </div>
                        <p style={{ margin: 0, fontSize: '0.87rem', color: 'var(--text-primary)' }}>
                          {phase.objective}
                        </p>

                        <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: 14, marginBottom: 6 }}>
                          Technologies &amp; Methods
                        </div>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                          {phase.technologies.map((tech) => (
                            <Badge key={tech} tone="blue">
                              {tech}
                            </Badge>
                          ))}
                        </div>
                      </div>

                      <div>
                        <div style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginBottom: 6 }}>
                          Verified Achievements &amp; Milestones
                        </div>
                        <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.85rem', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 6 }}>
                          {phase.achievements.map((ach) => (
                            <li key={ach}>{ach}</li>
                          ))}
                        </ul>
                      </div>
                    </div>

                    {phase.note && (
                      <div
                        style={{
                          padding: '12px 14px',
                          borderRadius: '10px',
                          background: 'rgba(245, 158, 11, 0.08)',
                          border: '1px solid rgba(245, 158, 11, 0.28)',
                          fontSize: '0.82rem',
                          color: '#fde68a',
                        }}
                      >
                        {phase.note}
                      </div>
                    )}

                    {/* Phase 8 Sub-Stages (8.1 & 8.2) */}
                    {phase.subStages && (
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 12 }}>
                        {phase.subStages.map((sub) => (
                          <div
                            key={sub.id}
                            style={{
                              padding: '14px',
                              borderRadius: '12px',
                              background: 'var(--surface-2)',
                              border: '1px solid var(--border-subtle)',
                            }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, gap: 8 }}>
                              <strong style={{ fontSize: '0.88rem', color: 'var(--accent-cyan)' }}>{sub.title}</strong>
                              <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                                {sub.dateLabel}
                              </span>
                            </div>
                            <ul style={{ margin: 0, paddingLeft: 16, fontSize: '0.81rem', color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                              {sub.highlights.map((h) => (
                                <li key={h}>{h}</li>
                              ))}
                            </ul>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Verified Phase 6 Grad-CAM Validation Artifact Showcase */}
                    {phase.hasRealArtifactPreview && (
                      <div
                        style={{
                          padding: '16px',
                          borderRadius: '12px',
                          background: 'rgba(7, 11, 20, 0.6)',
                          border: '1px solid rgba(167, 139, 250, 0.35)',
                        }}
                      >
                        <div style={{ fontWeight: 600, fontSize: '0.9rem', marginBottom: 6, color: 'var(--accent-violet)' }}>
                          Verified Phase 6 Artifact Example (NIH Validation Sample 00000045_000.png)
                        </div>
                        <p style={{ margin: '0 0 12px', fontSize: '0.81rem', color: 'var(--text-secondary)' }}>
                          Source: <span className="mono">artifacts/explainability/single_image_validation/</span> ·
                          Class: <strong>Cardiomegaly</strong> · Logit: <span className="mono">0.14893</span> · Sigmoid: <span className="mono">0.537164</span> · Target Layer: <span className="mono">model.features.norm5</span>
                        </p>
                        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 280px))', gap: 12 }}>
                          <figure style={{ margin: 0 }}>
                            <img
                              src="/assets/gradcam_validation_heatmap.png"
                              alt="Phase 6 verified Grad-CAM standalone heatmap artifact"
                              style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-subtle)' }}
                            />
                            <figcaption style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: 4 }}>
                              Grad-CAM Spatial Activation Map ([7x7] upsampled; raw radiograph pixels excluded from public repository)
                            </figcaption>
                          </figure>
                        </div>
                      </div>
                    )}

                    {/* Evidence Sources */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                      <FileCode2 size={14} />
                      <span>Local evidence:</span>
                      {phase.evidenceSources.map((src) => (
                        <span
                          key={src}
                          className="mono"
                          style={{
                            padding: '2px 7px',
                            borderRadius: 6,
                            background: 'var(--surface-2)',
                            border: '1px solid var(--border-subtle)',
                            color: 'var(--text-secondary)',
                          }}
                        >
                          {src}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </Card>
            </motion.div>
          );
        })}
      </div>

      <DisclaimerBanner compact />
    </div>
  );
};
