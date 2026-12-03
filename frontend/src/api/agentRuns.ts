import { createRequestJson, normalizeApiBaseUrl, streamSseJson, type ApiClientOptions } from './client'
import type { ProblemType } from './problem'
import type { TrainingDataset } from './training'

export type AgentRunStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'

export interface CreateAgentRunInput {
  dataset_id: string
  target_col: string
  problem_type: ProblemType
  n_trials: number
  cv_folds: number
}

export interface AgentRun extends CreateAgentRunInput {
  run_id: string
  status: AgentRunStatus
  cancel_requested: boolean
  stage: string | null
  last_seq: number
  created_at: string
  updated_at: string
  error: string | null
  result: { metrics: Record<string, unknown>; model_id?: string | null } | null
}

export interface AgentRunEvent {
  seq: number
  run_id: string
  stage: string | null
  status: string
  message: string
}

export function createAgentRunsApi(options: ApiClientOptions) {
  const requestJson = createRequestJson({ ...options, label: 'Agent Run' })
  const baseUrl = normalizeApiBaseUrl(options.baseUrl)
  const runPath = (runId: string) => `/api/agent-runs/${encodeURIComponent(runId)}`

  return {
    getDataset: (datasetId: string) =>
      requestJson<TrainingDataset>(`/api/training/datasets/${encodeURIComponent(datasetId)}`),
    create: (input: CreateAgentRunInput, idempotencyKey: string) => requestJson<AgentRun>('/api/agent-runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Idempotency-Key': idempotencyKey },
      body: JSON.stringify(input),
    }),
    get: (runId: string, signal?: AbortSignal) => requestJson<AgentRun>(runPath(runId), { signal }),
    streamEvents: (runId: string, cursor: number, onEvent: (event: AgentRunEvent) => void, signal: AbortSignal) =>
      streamSseJson<AgentRunEvent>(`${baseUrl}${runPath(runId)}/events?cursor=${cursor}`, {
        fetcher: options.fetcher,
        signal,
        onEvent,
      }),
    cancel: (runId: string) => requestJson<AgentRun>(`${runPath(runId)}/cancel`, { method: 'POST' }),
  }
}

export const agentRunsApi = createAgentRunsApi({
  baseUrl: import.meta.env.VITE_API_BASE_URL ?? '',
})
