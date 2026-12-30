import React, { useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { ArrowRight, GitBranch } from 'lucide-react';
import {
  OPTIONAL_EXPLAINABILITY_NODE,
  RESEARCH_WORKFLOW_NODES,
} from '../../constants/researchData';
import { Badge } from '../ui/Badge';
import { Card } from '../ui/Card';

const ACCENT_HEX: Record<'cyan' | 'blue' | 'violet' | 'green', string> = {
  cyan: '#5ee7f2',
  blue: '#7c8cff',
  violet: '#a78bfa',
  green: '#22c55e',
};

export const ResearchWorkflowViz: React.FC = () => {
  const prefersReduced = useReducedMotion();
  const [selectedId, setSelectedId] = useState<string>(RESEARCH_WORKFLOW_NODES[1].id);

  const allNodes = [...RESEARCH_WORKFLOW_NODES, OPTIONAL_EXPLAINABILITY_NODE];
  const selectedNode = allNodes.find((n) => n.id === selectedId) ?? RESEARCH_WORKFLOW_NODES[0];

  return (
    <Card padding="22px">
      <div
        style={{
          display: 'flex',
          alignItems: 'flex-start',
          justifyContent: 'space-between',
          gap: 12,
          marginBottom: 18,
          flexWrap: 'wrap',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4, flexWrap: 'wrap' }}>
            <h2 style={{ margin: 0, fontSize: '1.12rem', fontWeight: 600 }}>
              Primary Inference Pipeline &amp; Optional Explainability Branch
            </h2>
            <Badge tone="cyan">Implemented Architecture</Badge>
          </div>
          <p style={{ margin: 0, fontSize: '0.88rem', color: 'var(--text-secondary)' }}>
            Select or hover any stage below. Primary analysis runs Steps 01–07; Grad-CAM runs separately on demand via{' '}
            <span className="mono">POST /api/v1/explain</span>.
          </p>
        </div>
      </div>

      {/* Horizontal Primary Flow Track */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))',
          gap: 10,
          alignItems: 'stretch',
        }}
      >
        {RESEARCH_WORKFLOW_NODES.map((node, index) => {
          const active = node.id === selectedId;
          const color = ACCENT_HEX[node.accent];

          return (
            <motion.button
              key={node.id}
              type="button"
              onClick={() => setSelectedId(node.id)}
              onMouseEnter={() => setSelectedId(node.id)}
              initial={prefersReduced ? undefined : { opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={prefersReduced ? { duration: 0 } : { delay: index * 0.04, duration: 0.25 }}
              style={{
                textAlign: 'left',
                position: 'relative',
                padding: '13px 12px',
                borderRadius: '12px',
                cursor: 'pointer',
                background: active
                  ? 'linear-gradient(160deg, rgba(94, 231, 242, 0.12), rgba(167, 139, 250, 0.08))'
                  : 'var(--surface-2)',
                border: active ? `1px solid ${color}` : '1px solid var(--border-subtle)',
                boxShadow: active ? `0 0 18px -6px ${color}` : 'none',
                color: 'var(--text-primary)',
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between',
                gap: 6,
                transition: 'border-color 150ms ease, background 150ms ease, box-shadow 150ms ease',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <span className="mono" style={{ fontSize: '0.72rem', color, fontWeight: 600 }}>
                  STEP {node.step}
                </span>
                {index < RESEARCH_WORKFLOW_NODES.length - 1 && (
                  <ArrowRight size={13} style={{ color: 'var(--text-muted)' }} aria-hidden="true" />
                )}
              </div>
              <div>
                <div style={{ fontWeight: 600, fontSize: '0.88rem', marginBottom: 2 }}>{node.title}</div>
                <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>{node.subtitle}</div>
              </div>
            </motion.button>
          );
        })}
      </div>

      {/* Separate Optional Post-Analysis Explainability Branch */}
      <div
        style={{
          marginTop: 12,
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          flexWrap: 'wrap',
        }}
      >
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            fontSize: '0.76rem',
            color: 'var(--accent-violet)',
            fontWeight: 600,
          }}
        >
          <GitBranch size={14} aria-hidden="true" />
          <span>Optional Post-Analysis Branch:</span>
        </div>
        <button
          type="button"
          onClick={() => setSelectedId(OPTIONAL_EXPLAINABILITY_NODE.id)}
          onMouseEnter={() => setSelectedId(OPTIONAL_EXPLAINABILITY_NODE.id)}
          style={{
            flex: 1,
            minWidth: 240,
            textAlign: 'left',
            padding: '10px 14px',
            borderRadius: '12px',
            cursor: 'pointer',
            background:
              selectedId === OPTIONAL_EXPLAINABILITY_NODE.id
                ? 'linear-gradient(160deg, rgba(167, 139, 250, 0.16), rgba(94, 231, 242, 0.06))'
                : 'rgba(167, 139, 250, 0.06)',
            border:
              selectedId === OPTIONAL_EXPLAINABILITY_NODE.id
                ? `1px solid ${ACCENT_HEX.violet}`
                : '1px dashed rgba(167, 139, 250, 0.4)',
            color: 'var(--text-primary)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
            flexWrap: 'wrap',
          }}
        >
          <div>
            <span className="mono" style={{ fontSize: '0.72rem', color: ACCENT_HEX.violet, fontWeight: 600, marginRight: 8 }}>
              ON-DEMAND
            </span>
            <strong style={{ fontSize: '0.88rem' }}>{OPTIONAL_EXPLAINABILITY_NODE.title}</strong>
          </div>
          <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
            {OPTIONAL_EXPLAINABILITY_NODE.subtitle}
          </span>
        </button>
      </div>

      {/* Active Node Inspection Bar */}
      <motion.div
        key={selectedNode.id}
        initial={prefersReduced ? undefined : { opacity: 0, y: 4 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.18 }}
        style={{
          marginTop: 14,
          padding: '14px 16px',
          borderRadius: '12px',
          background: 'rgba(7, 11, 20, 0.55)',
          border: '1px solid var(--border-subtle)',
          display: 'flex',
          alignItems: 'flex-start',
          justifyContent: 'space-between',
          gap: 16,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ flex: 1, minWidth: 240 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 4, flexWrap: 'wrap' }}>
            <span style={{ fontWeight: 600, fontSize: '0.94rem', color: ACCENT_HEX[selectedNode.accent] }}>
              {selectedNode.isOptionalBranch ? 'Optional:' : `${selectedNode.step}.`} {selectedNode.title}
            </span>
            <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              {selectedNode.backendRef}
            </span>
          </div>
          <p style={{ margin: 0, fontSize: '0.87rem', color: 'var(--text-secondary)' }}>
            {selectedNode.description}
          </p>
        </div>
      </motion.div>
    </Card>
  );
};
