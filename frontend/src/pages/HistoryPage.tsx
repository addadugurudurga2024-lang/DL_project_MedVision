import React, { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ArrowLeft,
  ArrowRight,
  Eye,
  Filter,
  RefreshCw,
  ScanLine,
  Search,
  Trash2,
} from 'lucide-react';
import { toast } from 'sonner';
import { Badge } from '../components/ui/Badge';
import { Button } from '../components/ui/Button';
import { Card } from '../components/ui/Card';
import { Modal } from '../components/ui/Modal';
import { DisclaimerBanner, EmptyState, ErrorState, LoadingState } from '../components/ui/States';
import { DEFAULT_HISTORY_LIMIT, TARGET_CLASSES } from '../constants/config';
import { useHistory } from '../hooks/useHistory';
import type { HistoryItem } from '../types/api';
import { ApiError } from '../utils/errorMapper';
import {
  formatMs,
  formatScorePercent,
  formatUtcTimestamp,
  getTopPrediction,
} from '../utils/formatters';

export const HistoryPage: React.FC = () => {
  const navigate = useNavigate();
  const {
    items,
    totalCount,
    limit,
    offset,
    loading,
    refreshing,
    error,
    loadPage,
    removeRecord,
  } = useHistory(DEFAULT_HISTORY_LIMIT);

  const [searchId, setSearchId] = useState('');
  const [classFilter, setClassFilter] = useState<string>('ALL');
  const [statusFilter, setStatusFilter] = useState<string>('ALL');
  const [dateFilter, setDateFilter] = useState<string>('');

  const [deleteTarget, setDeleteTarget] = useState<HistoryItem | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);

  const filteredItems = useMemo(() => {
    return items.filter((item) => {
      if (
        searchId.trim() &&
        !item.analysis_id.toLowerCase().includes(searchId.trim().toLowerCase())
      ) {
        return false;
      }
      if (statusFilter !== 'ALL') {
        const statusText = (item.screening_decision ?? item.execution_status).toUpperCase();
        if (statusText !== statusFilter) {
          return false;
        }
      }
      if (classFilter !== 'ALL') {
        const top = getTopPrediction(item.predictions);
        if (!top || top.label !== classFilter) {
          return false;
        }
      }
      if (dateFilter && !item.created_at.startsWith(dateFilter)) {
        return false;
      }
      return true;
    });
  }, [items, searchId, statusFilter, classFilter, dateFilter]);

  const confirmDelete = async () => {
    if (!deleteTarget) {
      return;
    }
    setIsDeleting(true);
    try {
      await removeRecord(deleteTarget.analysis_id);
      toast.success(`Deleted ${deleteTarget.analysis_id} from MongoDB`);
      setDeleteTarget(null);
    } catch (err) {
      const msg =
        err instanceof ApiError
          ? err.userFriendlyMessage
          : 'Could not delete record from MongoDB.';
      toast.error(msg);
    } finally {
      setIsDeleting(false);
    }
  };

  const currentPage = Math.floor(offset / limit) + 1;
  const totalPages = Math.max(1, Math.ceil(totalCount / limit));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <style>{`
        .mv-history-desktop { display: block; }
        .mv-history-mobile { display: none; }
        @media (max-width: 820px) {
          .mv-history-desktop { display: none; }
          .mv-history-mobile { display: flex; flex-direction: column; gap: 12px; }
        }
      `}</style>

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
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <h2 style={{ margin: 0, fontSize: '1.22rem', fontWeight: 700 }}>
                MongoDB Analysis History
              </h2>
              <Badge tone="cyan" mono>
                Total DB Records: {totalCount}
              </Badge>
            </div>
            <p style={{ margin: '4px 0 0', fontSize: '0.84rem', color: 'var(--text-secondary)' }}>
              Stores sanitized metadata and model output scores only (raw X-ray binaries &amp; PHI are never saved).
            </p>
          </div>

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <Button
              size="sm"
              variant="secondary"
              isLoading={refreshing}
              onClick={() => void loadPage(offset, limit, true)}
              leftIcon={<RefreshCw size={14} />}
            >
              Refresh
            </Button>
            <Button
              size="sm"
              variant="primary"
              onClick={() => navigate('/analysis/new')}
              leftIcon={<ScanLine size={14} />}
            >
              New Analysis
            </Button>
          </div>
        </div>

        {/* Client-side Filter Bar (explicitly scoped to currently fetched page) */}
        <div
          style={{
            padding: '14px',
            borderRadius: '12px',
            background: 'var(--surface-2)',
            border: '1px solid var(--border-subtle)',
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))',
            gap: 10,
            marginBottom: 16,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, background: 'var(--bg-void)', border: '1px solid var(--border-subtle)', borderRadius: 9, padding: '0 10px' }}>
            <Search size={14} style={{ color: 'var(--text-muted)' }} />
            <input
              type="text"
              aria-label="Search by Analysis ID on current page"
              placeholder="Filter ID (current page)..."
              value={searchId}
              onChange={(e) => setSearchId(e.target.value)}
              style={{
                width: '100%',
                background: 'transparent',
                border: 'none',
                color: 'var(--text-primary)',
                padding: '8px 0',
                fontSize: '0.84rem',
                outline: 'none',
              }}
            />
          </div>

          <select
            aria-label="Filter by highest-scoring class on current page"
            value={classFilter}
            onChange={(e) => setClassFilter(e.target.value)}
            style={{
              background: 'var(--bg-void)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-primary)',
              borderRadius: 9,
              padding: '8px 10px',
              fontSize: '0.84rem',
            }}
          >
            <option value="ALL">All Top Classes (page)</option>
            {TARGET_CLASSES.map((c) => (
              <option key={c} value={c}>
                Top: {c}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by screening decision on current page"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            style={{
              background: 'var(--bg-void)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-primary)',
              borderRadius: 9,
              padding: '8px 10px',
              fontSize: '0.84rem',
            }}
          >
            <option value="ALL">All Statuses (page)</option>
            <option value="ACCEPT">ACCEPT</option>
            <option value="COMPLETED">completed</option>
          </select>

          <input
            type="date"
            aria-label="Filter by UTC date prefix on current page"
            value={dateFilter}
            onChange={(e) => setDateFilter(e.target.value)}
            style={{
              background: 'var(--bg-void)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--text-primary)',
              borderRadius: 9,
              padding: '8px 10px',
              fontSize: '0.84rem',
            }}
          />
        </div>

        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12, fontSize: '0.78rem', color: 'var(--text-muted)', flexWrap: 'wrap', gap: 8 }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Filter size={13} />
            Filters apply to the currently loaded page ({items.length} loaded · limit={limit}).
          </span>
          {(searchId || classFilter !== 'ALL' || statusFilter !== 'ALL' || dateFilter) && (
            <button
              type="button"
              onClick={() => {
                setSearchId('');
                setClassFilter('ALL');
                setStatusFilter('ALL');
                setDateFilter('');
              }}
              style={{
                background: 'transparent',
                border: 'none',
                color: 'var(--accent-cyan)',
                cursor: 'pointer',
                fontSize: '0.78rem',
                padding: 0,
              }}
            >
              Clear page filters
            </button>
          )}
        </div>

        {loading ? (
          <LoadingState title="Loading analysis history from MongoDB..." rows={5} />
        ) : error ? (
          <ErrorState
            title="Failed to retrieve MongoDB history"
            message={error.userFriendlyMessage}
            errorCode={error.errorCode}
            onRetry={() => void loadPage(offset, limit, true)}
          />
        ) : items.length === 0 ? (
          <EmptyState
            title="No analysis records found"
            description="Your MongoDB analysis_history collection is currently empty. Run a chest radiograph analysis to record real results."
            action={
              <Button variant="primary" onClick={() => navigate('/analysis/new')} leftIcon={<ScanLine size={15} />}>
                Start New Analysis
              </Button>
            }
          />
        ) : filteredItems.length === 0 ? (
          <EmptyState
            title="No matches on this page"
            description="Adjust your page filter criteria or inspect another page."
          />
        ) : (
          <>
            {/* Desktop Table */}
            <div className="mv-history-desktop" style={{ overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.87rem' }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)', textAlign: 'left' }}>
                    <th style={{ padding: '10px 12px' }}>Analysis ID</th>
                    <th style={{ padding: '10px 12px' }}>Date / Time</th>
                    <th style={{ padding: '10px 12px' }}>Status</th>
                    <th style={{ padding: '10px 12px' }}>Top Output Score</th>
                    <th style={{ padding: '10px 12px' }}>Duration</th>
                    <th style={{ padding: '10px 12px', textAlign: 'right' }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredItems.map((item) => {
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
                          <div style={{ display: 'inline-flex', gap: 8 }}>
                            <Button
                              size="sm"
                              variant="secondary"
                              onClick={() => navigate(`/analysis/${item.analysis_id}`)}
                              leftIcon={<Eye size={13} />}
                            >
                              View
                            </Button>
                            <Button
                              size="sm"
                              variant="danger"
                              onClick={() => setDeleteTarget(item)}
                              aria-label={`Delete ${item.analysis_id}`}
                              leftIcon={<Trash2 size={13} />}
                            >
                              Delete
                            </Button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Mobile Card View */}
            <div className="mv-history-mobile">
              {filteredItems.map((item) => {
                const top = getTopPrediction(item.predictions);
                return (
                  <div
                    key={item.analysis_id}
                    style={{
                      padding: '14px',
                      borderRadius: '12px',
                      background: 'var(--surface-2)',
                      border: '1px solid var(--border-subtle)',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 10,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                      <span className="mono" style={{ fontSize: '0.82rem', color: 'var(--accent-cyan)' }}>
                        {item.analysis_id}
                      </span>
                      <Badge tone={item.inference_eligible ? 'green' : 'amber'}>
                        {item.screening_decision ?? item.execution_status}
                      </Badge>
                    </div>
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                      {formatUtcTimestamp(item.created_at)} · {formatMs(item.processing_duration_ms)}
                    </div>
                    <div style={{ fontSize: '0.86rem' }}>
                      Top score:{' '}
                      <strong>{top ? `${top.label} (${formatScorePercent(top.score)})` : '—'}</strong>
                    </div>
                    <div style={{ display: 'flex', gap: 8 }}>
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() => navigate(`/analysis/${item.analysis_id}`)}
                        leftIcon={<Eye size={13} />}
                        style={{ flex: 1 }}
                      >
                        View Details
                      </Button>
                      <Button
                        size="sm"
                        variant="danger"
                        onClick={() => setDeleteTarget(item)}
                        leftIcon={<Trash2 size={13} />}
                      >
                        Delete
                      </Button>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Pagination Footer */}
            <div
              style={{
                marginTop: 18,
                paddingTop: 14,
                borderTop: '1px solid var(--border-subtle)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 12,
                flexWrap: 'wrap',
              }}
            >
              <span className="mono" style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                Page {currentPage} of {totalPages} · Showing offset {offset}–{offset + items.length} of {totalCount}
              </span>
              <div style={{ display: 'flex', gap: 8 }}>
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={offset === 0 || refreshing}
                  onClick={() => void loadPage(Math.max(0, offset - limit), limit, true)}
                  leftIcon={<ArrowLeft size={14} />}
                >
                  Previous
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={offset + limit >= totalCount || refreshing}
                  onClick={() => void loadPage(offset + limit, limit, true)}
                  rightIcon={<ArrowRight size={14} />}
                >
                  Next
                </Button>
              </div>
            </div>
          </>
        )}
      </Card>

      <DisclaimerBanner compact />

      {/* Explicit Delete Confirmation Modal */}
      <Modal
        isOpen={Boolean(deleteTarget)}
        onClose={() => {
          if (!isDeleting) {
            setDeleteTarget(null);
          }
        }}
        title="Permanently Delete Analysis Record?"
        subtitle={deleteTarget ? `Record ID: ${deleteTarget.analysis_id}` : undefined}
        footer={
          <>
            <Button
              variant="ghost"
              disabled={isDeleting}
              onClick={() => setDeleteTarget(null)}
            >
              Cancel
            </Button>
            <Button
              variant="danger"
              isLoading={isDeleting}
              onClick={() => void confirmDelete()}
              leftIcon={<Trash2 size={15} />}
            >
              Delete Permanently
            </Button>
          </>
        }
      >
        <p style={{ margin: '0 0 10px', fontSize: '0.9rem', color: 'var(--text-primary)' }}>
          Deleting an analysis removes its saved history record (
          <span className="mono">DELETE /api/v1/history/{deleteTarget?.analysis_id}</span>). The
          original uploaded image was not stored.
        </p>
        <p style={{ margin: 0, fontSize: '0.83rem', color: 'var(--text-secondary)' }}>
          Model weights, dataset files, and other history records remain untouched. This action cannot be undone.
        </p>
      </Modal>
    </div>
  );
};
