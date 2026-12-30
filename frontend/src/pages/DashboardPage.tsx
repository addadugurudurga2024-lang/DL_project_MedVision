import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { motion, useReducedMotion } from 'framer-motion';
import {
  Activity,
  ArrowRight,
  Cpu,
  Database,
  Eye,
  GitBranch,
  History,
  Layers,
  RefreshCw,
  ScanLine,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { ResearchWorkflowViz } from '../components/showcase/ResearchWorkflowViz';
import { AnimatedNumber } from '../components/ui/AnimatedNumber';
import { Badge, type BadgeTone } from '../components/ui/Badge';
import { Button } from '../components/ui/Button';
import { Card } from '../components/ui/Card';
import { DisclaimerBanner, EmptyState, ErrorState, LoadingState } from '../components/ui/States';
import { staggerContainerVariants } from '../constants/motion';
import { useBackendStatus } from '../hooks/useBackendStatus';
import { useHistory } from '../hooks/useHistory';
import {
  formatMs,
  formatScorePercent,
  formatUtcTimestamp,
  getTopPrediction,
} from '../utils/formatters';

export const DashboardPage: React.FC = () => {
  const navigate = useNavigate();
  const prefersReduced = useReducedMotion();
  const {
    lifecycle,
    apiReachable,
    modelReady,
    databaseReady,
    health,
    readiness,
    modelInfo,
    latencyMs,
    statusMessage,
    isChecking,
    refreshNow,
  } = useBackendStatus();

  const recentHistory = useHistory(5);

  const lifecycleTone: BadgeTone =
    lifecycle === 'ready'
      ? 'green'
      : lifecycle === 'warming_up' || lifecycle === 'connecting' || lifecycle === 'busy' || lifecycle === 'degraded'
        ? 'amber'
        : 'red';

  const lifecycleLabel =
    lifecycle === 'ready'
      ? 'Ready'
      : lifecycle === 'warming_up'
        ? 'Warming Up'
        : lifecycle === 'connecting'
          ? 'Connecting'
          : lifecycle === 'busy'
            ? 'Busy'
            : lifecycle === 'degraded'
              ? 'Degraded'
              : 'Offline';

  const metricCards = [
    {
      label: 'Deep Learning Model',
      valueText: modelInfo?.model_name ?? 'DenseNet-121',
      detail: modelInfo
        ? `${modelInfo.model_version} • ${modelInfo.device.toUpperCase()}`
        : 'Epoch 1 Baseline (weights=None)',
      icon: Cpu,
      tone: 'cyan' as const,
      numberValue: modelInfo?.parameter_count ?? 6_957_956,
      numberSuffix: ' params',
    },
    {
      label: 'Supported Classes',
      valueText: modelInfo ? `${modelInfo.num_classes} Pathologies` : '4 Pathologies',
      detail: (modelInfo?.label_order ?? ['Cardiomegaly', 'Effusion', 'Pneumonia', 'Pneumothorax']).join(' · '),
      icon: Layers,
      tone: 'blue' as const,
    },
    {
      label: 'Image Validation',
      valueText: '4-Tier Fail-Closed',
      detail: 'Signature · Raster/DICOM · PHI Strip · Screening Gate',
      icon: ShieldCheck,
      tone: 'green' as const,
    },
    {
      label: 'Explainability',
      valueText: 'Grad-CAM',
      detail: `Target: ${modelInfo?.gradcam_target_layer ?? 'model.features.norm5'}`,
      icon: Eye,
      tone: 'violet' as const,
    },
    {
      label: 'Analysis Engine',
      valueText: 'Sigmoid Multi-Label',
      detail: `FastAPI + CPU inference_mode() • ${modelInfo ? `${modelInfo.torch_num_threads} threads` : '4 CPU threads'}`,
      icon: Sparkles,
      tone: 'cyan' as const,
    },
    {
      label: 'Research Dataset',
      valueText: 'NIH ChestX-ray14',
      detail: '112,120 scans · 30,805 patients (4 modeled classes)',
      icon: Database,
      tone: 'blue' as const,
    },
  ];

  const quickActions = [
    {
      title: 'Analyze an Image',
      desc: 'Upload DICOM or radiograph through Phase 7 screening & DenseNet-121 inference.',
      to: '/analysis/new',
      icon: ScanLine,
      tone: 'cyan' as const,
    },
    {
      title: 'Explore Grad-CAM',
      desc: 'Generate class-specific spatial attribution heatmaps with interactive alpha blending.',
      to: '/explain',
      icon: Eye,
      tone: 'violet' as const,
    },
    {
      title: 'View History',
      desc: 'Browse MongoDB-persisted analysis scores, timings, and sanitized metadata.',
      to: '/history',
      icon: History,
      tone: 'blue' as const,
    },
    {
      title: 'Explore the Model',
      desc: 'Inspect DenseNet-121 blocks, parameter layout, and multi-label sigmoid behavior.',
      to: '/model-lab',
      icon: Cpu,
      tone: 'cyan' as const,
    },
    {
      title: 'Explore Project Journey',
      desc: 'Walk through verified milestones from Phase 0 environment setup to Phase 9 UI.',
      to: '/project-journey',
      icon: GitBranch,
      tone: 'violet' as const,
    },
  ];

  return (
    <motion.div
      variants={prefersReduced ? undefined : staggerContainerVariants}
      initial="initial"
      animate="animate"
      style={{ display: 'flex', flexDirection: 'column', gap: 22 }}
    >
      {/* Hero Header */}
      <Card glass glow="cyan" padding="24px">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 20,
            flexWrap: 'wrap',
          }}
        >
          <div style={{ maxWidth: 680 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8, flexWrap: 'wrap' }}>
              <Badge tone="cyan" dot pulse>
                MedVision AI · Intelligence Behind Medical Imaging
              </Badge>
              <Badge tone="violet">Educational &amp; Research Prototype</Badge>
            </div>
            <h2 style={{ fontSize: '1.75rem', fontWeight: 700, letterSpacing: '-0.02em', marginBottom: 8 }}>
              Medical Intelligence Workspace
            </h2>
            <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: '0.96rem' }}>
              Explore model inference, explainability, research progress, and system health.
            </p>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <Button
              size="lg"
              variant="primary"
              onClick={() => navigate('/analysis/new')}
              leftIcon={<ScanLine size={17} />}
              rightIcon={<ArrowRight size={16} />}
            >
              Start New Analysis
            </Button>
            <Button
              size="lg"
              variant="secondary"
              onClick={() => navigate('/model-lab')}
              leftIcon={<Cpu size={17} />}
            >
              Explore Model Lab
            </Button>
          </div>
        </div>
      </Card>

      {/* A. Live AI System Status Panel */}
      <Card padding="22px">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
            marginBottom: 16,
            flexWrap: 'wrap',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Activity size={19} style={{ color: 'var(--accent-cyan)' }} />
            <div>
              <h2 style={{ margin: 0, fontSize: '1.08rem', fontWeight: 600 }}>AI System Status Panel</h2>
              <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                {statusMessage}
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Badge
              tone={lifecycleTone}
              dot
              pulse={lifecycle === 'ready' || lifecycle === 'warming_up'}
            >
              {lifecycleLabel}
            </Badge>
            <Button
              size="sm"
              variant="ghost"
              isLoading={isChecking}
              onClick={() => void refreshNow()}
              leftIcon={<RefreshCw size={14} />}
            >
              Poll Now
            </Button>
          </div>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(185px, 1fr))',
            gap: 12,
          }}
        >
          <div style={{ padding: '12px 14px', borderRadius: 12, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>API Connection</div>
            <div style={{ fontWeight: 600, marginTop: 4, color: apiReachable ? 'var(--status-green)' : 'var(--status-amber)' }}>
              {apiReachable ? 'Connected' : lifecycle === 'warming_up' ? 'Cold Import Wait' : 'Unreachable'}
            </div>
            <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', marginTop: 2 }}>
              {latencyMs !== null ? `API Round-Trip Time: ${latencyMs} ms` : 'Polling /health'}
            </div>
          </div>

          <div style={{ padding: '12px 14px', borderRadius: 12, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Model Readiness</div>
            <div style={{ fontWeight: 600, marginTop: 4, color: modelReady ? 'var(--status-green)' : 'var(--text-secondary)' }}>
              {modelReady ? 'Loaded & SHA Verified' : lifecycle === 'warming_up' ? 'Warming Up' : 'Not Ready'}
            </div>
            <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', marginTop: 2 }}>
              {modelInfo ? `${modelInfo.model_name} (${modelInfo.device})` : 'DenseNet-121 (cpu)'}
            </div>
          </div>

          <div style={{ padding: '12px 14px', borderRadius: 12, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>MongoDB Persistence</div>
            <div style={{ fontWeight: 600, marginTop: 4, color: databaseReady ? 'var(--status-green)' : 'var(--text-secondary)' }}>
              {readiness ? (databaseReady ? 'Ping Verified' : 'Unavailable') : 'Pending Check'}
            </div>
            <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', marginTop: 2 }}>
              {readiness ? `${readiness.database_name} · idx=${String(readiness.indexes_initialized)}` : 'analysis_history'}
            </div>
          </div>

          <div style={{ padding: '12px 14px', borderRadius: 12, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Runtime &amp; Version</div>
            <div className="mono" style={{ fontWeight: 600, marginTop: 4 }}>
              {health ? `v${health.version}` : '—'}
            </div>
            <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-secondary)', marginTop: 2 }}>
              {health ? `${health.platform} · Py ${health.python_version}` : '127.0.0.1:8000'}
            </div>
          </div>
        </div>
      </Card>

      {/* B. Main Metrics Cards */}
      <section aria-label="Platform capabilities overview">
        <div className="mv-grid-auto-fit">
          {metricCards.map((item) => {
            const Icon = item.icon;
            return (
              <Card key={item.label} interactive padding="18px">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 10 }}>
                  <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', fontWeight: 500 }}>
                    {item.label}
                  </span>
                  <div
                    style={{
                      width: 34,
                      height: 34,
                      borderRadius: 10,
                      background: `var(--accent-${item.tone === 'green' ? 'cyan' : item.tone}-dim)`,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      color:
                        item.tone === 'violet'
                          ? 'var(--accent-violet)'
                          : item.tone === 'blue'
                            ? 'var(--accent-blue)'
                            : item.tone === 'green'
                              ? 'var(--status-green)'
                              : 'var(--accent-cyan)',
                    }}
                  >
                    <Icon size={17} />
                  </div>
                </div>
                <div style={{ fontSize: '1.18rem', fontWeight: 700, marginBottom: 4 }}>{item.valueText}</div>
                {'numberValue' in item && item.numberValue ? (
                  <div className="mono" style={{ fontSize: '0.8rem', color: 'var(--accent-cyan)', marginBottom: 4 }}>
                    <AnimatedNumber value={item.numberValue} suffix={item.numberSuffix} />
                  </div>
                ) : null}
                <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>{item.detail}</div>
              </Card>
            );
          })}
        </div>
      </section>

      {/* C. Quick Actions */}
      <section aria-label="Quick actions">
        <h2 style={{ fontSize: '1.08rem', fontWeight: 600, marginBottom: 12 }}>Quick Actions</h2>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 14 }}>
          {quickActions.map((act) => {
            const Icon = act.icon;
            return (
              <Link key={act.to} to={act.to}>
                <Card interactive padding="18px" style={{ height: '100%' }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 10 }}>
                    <Icon
                      size={20}
                      style={{
                        color:
                          act.tone === 'violet'
                            ? 'var(--accent-violet)'
                            : act.tone === 'blue'
                              ? 'var(--accent-blue)'
                              : 'var(--accent-cyan)',
                      }}
                    />
                    <ArrowRight size={15} style={{ color: 'var(--text-muted)' }} />
                  </div>
                  <div style={{ fontWeight: 600, fontSize: '0.96rem', marginBottom: 4 }}>{act.title}</div>
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)' }}>{act.desc}</div>
                </Card>
              </Link>
            );
          })}
        </div>
      </section>

      {/* D. Interactive Research Workflow */}
      <ResearchWorkflowViz />

      {/* E. Recent Analysis Activity */}
      <Card padding="22px">
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
            marginBottom: 16,
            flexWrap: 'wrap',
          }}
        >
          <div>
            <h2 style={{ margin: 0, fontSize: '1.1rem', fontWeight: 600 }}>Recent Analysis Activity</h2>
            <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
              Live metadata persisted in MongoDB (<span className="mono">GET /api/v1/history</span>)
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <Button
              size="sm"
              variant="ghost"
              isLoading={recentHistory.refreshing}
              onClick={() => void recentHistory.loadPage(0, 5, true)}
              leftIcon={<RefreshCw size={14} />}
            >
              Refresh
            </Button>
            <Link to="/history">
              <Button size="sm" variant="secondary" rightIcon={<ArrowRight size={14} />}>
                View All
              </Button>
            </Link>
          </div>
        </div>

        {recentHistory.loading ? (
          <LoadingState title="Fetching recent analyses from MongoDB..." rows={4} />
        ) : recentHistory.error ? (
          <ErrorState
            title="Could not load recent analysis history"
            message={recentHistory.error.userFriendlyMessage}
            errorCode={recentHistory.error.errorCode}
            onRetry={() => void recentHistory.loadPage(0, 5, true)}
          />
        ) : recentHistory.items.length === 0 ? (
          <EmptyState
            title="No analyses persisted yet"
            description="Submit a chest radiograph through the New Analysis workspace to record real DenseNet-121 model output scores in MongoDB."
            action={
              <Button variant="primary" onClick={() => navigate('/analysis/new')} leftIcon={<ScanLine size={15} />}>
                Run First Analysis
              </Button>
            }
          />
        ) : (
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.88rem' }}>
              <thead>
                <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)', textAlign: 'left' }}>
                  <th style={{ padding: '10px 12px', fontWeight: 600 }}>Analysis ID</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600 }}>Timestamp</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600 }}>Status</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600 }}>Highest Model Score</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600 }}>Latency</th>
                  <th style={{ padding: '10px 12px', fontWeight: 600, textAlign: 'right' }}>Action</th>
                </tr>
              </thead>
              <tbody>
                {recentHistory.items.map((item) => {
                  const top = getTopPrediction(item.predictions);
                  return (
                    <tr key={item.analysis_id} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                      <td className="mono" style={{ padding: '12px', fontSize: '0.82rem', color: 'var(--accent-cyan)' }}>
                        {item.analysis_id}
                      </td>
                      <td style={{ padding: '12px', color: 'var(--text-secondary)' }}>
                        {formatUtcTimestamp(item.created_at)}
                      </td>
                      <td style={{ padding: '12px' }}>
                        <Badge tone={item.inference_eligible ? 'green' : 'amber'}>
                          {item.screening_decision ?? item.execution_status}
                        </Badge>
                      </td>
                      <td style={{ padding: '12px' }}>
                        {top ? (
                          <span>
                            <strong>{top.label}</strong>{' '}
                            <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                              ({formatScorePercent(top.score)})
                            </span>
                          </span>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td className="mono" style={{ padding: '12px', color: 'var(--text-secondary)' }}>
                        {formatMs(item.processing_duration_ms)}
                      </td>
                      <td style={{ padding: '12px', textAlign: 'right' }}>
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => navigate(`/analysis/${item.analysis_id}`)}
                          rightIcon={<ArrowRight size={14} />}
                        >
                          Open
                        </Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <DisclaimerBanner compact />
    </motion.div>
  );
};
