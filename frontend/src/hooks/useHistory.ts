import { useCallback, useEffect, useState } from 'react';
import { DEFAULT_HISTORY_LIMIT } from '../constants/config';
import { deleteHistoryRecord, fetchHistoryList } from '../services/historyService';
import type { HistoryItem } from '../types/api';
import { ApiError } from '../utils/errorMapper';

export function useHistory(initialLimit: number = DEFAULT_HISTORY_LIMIT) {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [totalCount, setTotalCount] = useState<number>(0);
  const [limit, setLimit] = useState<number>(initialLimit);
  const [offset, setOffset] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [error, setError] = useState<ApiError | null>(null);

  const loadPage = useCallback(
    async (nextOffset: number = offset, nextLimit: number = limit, isRefresh = false) => {
      if (isRefresh) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }
      setError(null);

      try {
        const res = await fetchHistoryList({ limit: nextLimit, offset: nextOffset });
        setItems(res.data.items);
        setTotalCount(res.data.total_count);
        setLimit(res.data.limit);
        setOffset(res.data.offset);
      } catch (err) {
        setError(
          err instanceof ApiError
            ? err
            : new ApiError({
                message: 'Failed to retrieve history.',
                statusCode: 0,
                errorCode: 'NETWORK_ERROR',
              })
        );
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [limit, offset]
  );

  useEffect(() => {
    loadPage(0, initialLimit, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialLimit]);

  const removeRecord = useCallback(
    async (analysisId: string) => {
      await deleteHistoryRecord(analysisId);
      const remainingAfterDelete = items.length - 1;
      const targetOffset =
        remainingAfterDelete === 0 && offset > 0 ? Math.max(0, offset - limit) : offset;
      await loadPage(targetOffset, limit, true);
    },
    [items.length, limit, loadPage, offset]
  );

  return {
    items,
    totalCount,
    limit,
    offset,
    loading,
    refreshing,
    error,
    loadPage,
    removeRecord,
  };
}
