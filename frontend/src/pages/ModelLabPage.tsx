import React, { useMemo, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { Cpu, Layers, RefreshCw, ShieldCheck, Sparkles } from 'lucide-react';
import { Badge } from '../components/ui/Badge';
import { Button } from '../components/ui/Button';
import { Card } from '../components/ui/Card';
import { DisclaimerBanner, ErrorState, LoadingState } from '../components/ui/States';
import { DENSENET_ARCHITECTURE_LAYERS } from '../constants/researchData';
import { useModelInfo } from '../hooks/useModelInfo';
import { formatMs } from '../utils/formatters';

const STAGE_ACCENT: Record<string, string> = {
  input: '#5ee7f2',
  stem: '#7c8cff',
  dense: '#5ee7f2',
  transition: '#9baac0',
  norm: '#a78bfa',
  head: '#7c8cff',
  output: '#22c55e',
};

export const ModelLabPage: React.FC = () => {
  const prefersReduced = useReducedMotion();
  const { data: modelInfo, loading, error, refetch } = useModelInfo();

  const [selectedLayerId, setSelectedLayerId] = useState<string>('norm5');
  const [demoLogits, setDemoLogits] = useState<[number, number, number, number]>([1.15, 0.85, -0.9, -0.35]);

  const selectedLayer =
    DENSENET_ARCHITECTURE_LAYERS.find((l) => l.id === selectedLayerId) ??
    DENSENET_ARCHITECTURE_LAYERS[9];

  const activationComparison = useMemo(() => {
    const labels = modelInfo?.label_order ?? [
      'Cardiomegaly',
      'Effusion',
      'Pneumonia',
      'Pneumothorax',
    ];
    const sigmoids = demoLogits.map((z) => 1 / (1 + Math.exp(-z)));
    const maxZ = Math.max(...demoLogits);
    const exps = demoLogits.map((z) => Math.exp(z - maxZ));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    const softmaxes = exps.map((e) => e / sumExp);

    return labels.map((label, idx) => ({
      label,
      logit: demoLogits[idx],
      sigmoid: sigmoids[idx],
      softmax: softmaxes[idx],
    }));
  }, [demoLogits, modelInfo]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* A. Live Model Overview */}
      {loading && !modelInfo ? (
        <LoadingState title="Fetching DenseNet-121 metadata from backend..." rows={4} />
      ) : error && !modelInfo ? (
        <ErrorState
          title="Could not fetch live model metadata"
          message={error.userFriendlyMessage}
          errorCode={error.errorCode}
          onRetry={() => void refetch()}
        />
      ) : null}

      <Card glass glow="cyan" padding="22px">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, marginBottom: 16, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Cpu size={20} style={{ color: 'var(--accent-cyan)' }} />
            <div>
              <h2 style={{ margin: 0, fontSize: '1.2rem', fontWeight: 700 }}>
                {modelInfo?.model_name ?? 'DenseNet-121'} — Architecture Explorer
              </h2>
              <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
                Educational architecture explorer populated from live <span className="mono">GET /api/v1/model/info</span> telemetry.
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <Badge tone={modelInfo?.model_ready ? 'green' : 'amber'} dot pulse={Boolean(modelInfo?.model_ready)}>
              {modelInfo?.model_ready ? 'CPU Model Loaded' : 'Standby'}
            </Badge>
            <Button size="sm" variant="ghost" onClick={() => void refetch()} leftIcon={<RefreshCw size={14} />}>
              Refresh
            </Button>
          </div>
        </div>

        {modelInfo && (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(185px, 1fr))', gap: 12 }}>
            <div style={{ padding: '12px 14px', borderRadius: 10, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Architecture</div>
              <div style={{ fontWeight: 600, fontSize: '0.86rem', marginTop: 4 }}>{modelInfo.architecture}</div>
            </div>
            <div style={{ padding: '12px 14px', borderRadius: 10, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Model Parameters</div>
              <div className="mono" style={{ fontWeight: 700, color: 'var(--accent-cyan)', marginTop: 4 }}>
                {modelInfo.parameter_count.toLocaleString()}
              </div>
              <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                DenseNet-121 architecture count ({modelInfo.device})
              </div>
            </div>
            <div style={{ padding: '12px 14px', borderRadius: 10, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Input Contract</div>
              <div className="mono" style={{ fontWeight: 600, marginTop: 4 }}>
                [{modelInfo.input_channels}, {modelInfo.input_size[0]}, {modelInfo.input_size[1]}] {modelInfo.preprocessing.color_mode}
              </div>
              <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                mean={modelInfo.preprocessing.normalization_mean[0]} · std={modelInfo.preprocessing.normalization_std[0]}
              </div>
            </div>
            <div style={{ padding: '12px 14px', borderRadius: 10, background: 'var(--surface-2)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Version &amp; Checkpoint</div>
              <div className="mono" style={{ fontWeight: 600, marginTop: 4 }}>
                {modelInfo.model_version} · {modelInfo.device.toUpperCase()}
              </div>
              <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--status-green)' }}>
                SHA-256 verified: {String(modelInfo.checkpoint_verified)} ({formatMs(modelInfo.load_time_ms)})
              </div>
            </div>
          </div>
        )}
      </Card>

      {/* B & D. Interactive DenseNet-121 Simplified Architecture Diagram + Layer Explorer */}
      <Card padding="22px">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 12, flexWrap: 'wrap' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Layers size={18} style={{ color: 'var(--accent-violet)' }} />
              <h3 style={{ margin: 0, fontSize: '1.08rem', fontWeight: 600 }}>
                Interactive DenseNet-121 Block Explorer (Educational Representation)
              </h3>
            </div>
            <p style={{ margin: '4px 0 0', fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
              Click any stage in this simplified topological diagram to inspect tensor shapes, dense connectivity, and where Grad-CAM hooks attach.
            </p>
          </div>
          <Badge tone="violet">Read-Only Educational View</Badge>
        </div>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(150px, 1fr))',
            gap: 10,
            marginBottom: 18,
          }}
        >
          {DENSENET_ARCHITECTURE_LAYERS.map((layer) => {
            const active = layer.id === selectedLayerId;
            const accent = STAGE_ACCENT[layer.stageType] ?? '#5ee7f2';
            return (
              <motion.button
                key={layer.id}
                type="button"
                onClick={() => setSelectedLayerId(layer.id)}
                whileHover={prefersReduced ? undefined : { y: -2 }}
                style={{
                  textAlign: 'left',
                  padding: '11px 12px',
                  borderRadius: '11px',
                  cursor: 'pointer',
                  background: active ? 'rgba(94, 231, 242, 0.12)' : 'var(--surface-2)',
                  border: active ? `1px solid ${accent}` : '1px solid var(--border-subtle)',
                  boxShadow: active ? `0 0 16px -6px ${accent}` : 'none',
                  color: 'var(--text-primary)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 4,
                }}
              >
                <span style={{ fontSize: '0.82rem', fontWeight: 600 }}>{layer.shortLabel}</span>
                <span className="mono" style={{ fontSize: '0.72rem', color: accent }}>
                  {layer.outputShape}
                </span>
              </motion.button>
            );
          })}
        </div>

        {/* Selected Layer Detail Panel */}
        <div
          style={{
            padding: '18px',
            borderRadius: '12px',
            background: 'rgba(7, 11, 20, 0.6)',
            border: '1px solid var(--border-strong)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 10, flexWrap: 'wrap' }}>
            <div style={{ fontWeight: 700, fontSize: '1rem', color: STAGE_ACCENT[selectedLayer.stageType] }}>
              {selectedLayer.name}
            </div>
            <Badge tone="cyan" mono>
              Output: {selectedLayer.outputShape}
            </Badge>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 14, fontSize: '0.85rem' }}>
            <div>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginBottom: 3 }}>Purpose</div>
              <div style={{ color: 'var(--text-primary)' }}>{selectedLayer.purpose}</div>
            </div>
            <div>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginBottom: 3 }}>Receives</div>
              <div style={{ color: 'var(--text-secondary)' }}>{selectedLayer.receives}</div>
            </div>
            <div>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginBottom: 3 }}>Contributes</div>
              <div style={{ color: 'var(--text-secondary)' }}>{selectedLayer.contributes}</div>
            </div>
            <div>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginBottom: 3 }}>Pipeline Position</div>
              <div style={{ color: 'var(--text-secondary)' }}>{selectedLayer.positionNote}</div>
            </div>
          </div>
        </div>
      </Card>

      {/* C. Multi-Label Sigmoid vs Softmax Illustrative Simulation */}
      <Card padding="22px">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 10, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Sparkles size={18} style={{ color: 'var(--accent-cyan)' }} />
            <h3 style={{ margin: 0, fontSize: '1.08rem', fontWeight: 600 }}>
              Multi-Label Sigmoid vs. Multi-Class Softmax (Illustrative Simulation)
            </h3>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <Badge tone="amber">Illustrative Simulation</Badge>
            <Badge tone="green">MedVision Uses Sigmoid (No Softmax)</Badge>
          </div>
        </div>
        <p style={{ margin: '0 0 16px', fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
          <strong>Synthetic Logits — Not Real Model Predictions.</strong> Thoracic conditions can co-occur
          on the same radiograph. Softmax forces scores to compete and sum to 100%, whereas MedVision&apos;s
          independent sigmoid activations allow multiple classes to score high simultaneously. Adjust the
          synthetic logit sliders below to compare both mathematical behaviors:
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
          {activationComparison.map((row, idx) => (
            <div
              key={row.label}
              style={{
                padding: '14px',
                borderRadius: '12px',
                background: 'var(--surface-2)',
                border: '1px solid var(--border-subtle)',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 600, fontSize: '0.9rem' }}>
                <span>{row.label}</span>
                <span className="mono" style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                  z = {row.logit.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                aria-label={`Simulated logit for ${row.label}`}
                min={-3}
                max={3}
                step={0.05}
                value={demoLogits[idx]}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setDemoLogits((prev) => {
                    const next: [number, number, number, number] = [...prev] as [number, number, number, number];
                    next[idx] = val;
                    return next;
                  });
                }}
                style={{ width: '100%', accentColor: '#5ee7f2' }}
              />
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem' }}>
                <span style={{ color: 'var(--accent-cyan)' }}>Simulated Sigmoid</span>
                <span className="mono" style={{ fontWeight: 700, color: 'var(--accent-cyan)' }}>
                  {(row.sigmoid * 100).toFixed(1)}%
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                <span>Simulated Softmax</span>
                <span className="mono">{(row.softmax * 100).toFixed(1)}%</span>
              </div>
            </div>
          ))}
        </div>

        <div style={{ marginTop: 12, display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.78rem', color: 'var(--text-muted)' }}>
          <ShieldCheck size={14} style={{ color: 'var(--status-green)' }} />
          <span>
            Synthetic logits only — illustrative simulation that does not run live model inference or alter DenseNet-121 weights.
          </span>
        </div>
      </Card>

      <DisclaimerBanner compact />
    </div>
  );
};
