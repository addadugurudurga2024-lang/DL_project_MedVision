import { useBackendStatusContext } from '../app/providers/BackendStatusContext';

export function useBackendStatus() {
  return useBackendStatusContext();
}
