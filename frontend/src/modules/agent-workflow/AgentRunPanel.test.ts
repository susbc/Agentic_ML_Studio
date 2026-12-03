import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import ElementPlus from 'element-plus'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { AgentRun, AgentRunEvent } from '@/api/agentRuns'
import AgentRunPanel from './views/AgentRunPanel.vue'

const mocks = vi.hoisted(() => ({
  uploadDataset: vi.fn(),
  getDataset: vi.fn(),
  create: vi.fn(),
  get: vi.fn(),
  streamEvents: vi.fn(),
  cancel: vi.fn(),
}))

vi.mock('@/api/agentRuns', () => ({ agentRunsApi: mocks }))
vi.mock('@/api/training', () => ({ trainingApi: { uploadDataset: mocks.uploadDataset } }))

const storageKey = 'agentic_ml_studio_last_csv_run'
const queued: AgentRun = {
  run_id: 'run_1',
  dataset_id: 'dataset_1',
  target_col: 'target',
  problem_type: 'auto',
  n_trials: 10,
  cv_folds: 3,
  status: 'queued',
  cancel_requested: false,
  stage: null,
  last_seq: 0,
  created_at: '2026-12-02T00:00:00Z',
  updated_at: '2026-12-02T00:00:00Z',
  error: null,
  result: null,
}
const dataEvent: AgentRunEvent = {
  run_id: queued.run_id,
  seq: 1,
  stage: 'data',
  status: 'completed',
  message: '读取数据完成',
}
const evaluationEvent: AgentRunEvent = {
  run_id: queued.run_id,
  seq: 2,
  stage: 'evaluation',
  status: 'completed',
  message: '模型评估完成',
}

function button(wrapper: VueWrapper, text: string) {
  const match = wrapper.findAll('button').find((candidate) => candidate.text().trim() === text)
  if (!match) throw new Error(`Missing button: ${text}`)
  return match
}

describe('AgentRunPanel', () => {
  let wrapper: VueWrapper | undefined

  beforeEach(() => {
    localStorage.removeItem(storageKey)
    sessionStorage.removeItem('agentic_ml_studio_pending_csv_run')
    vi.resetAllMocks()
  })

  afterEach(() => {
    wrapper?.unmount()
    vi.useRealTimers()
  })

  it('uploads a CSV and reuses the submission key when a response is lost', async () => {
    mocks.uploadDataset.mockResolvedValue({ dataset_id: queued.dataset_id, target_col: queued.target_col })
    mocks.create.mockRejectedValueOnce(new Error('网络连接中断')).mockResolvedValueOnce(queued)
    mocks.streamEvents.mockImplementation((_, __, onEvent: (event: AgentRunEvent) => void) => {
      onEvent({ ...dataEvent, status: 'queued', message: '建模任务已排队' })
      return new Promise<void>(() => {})
    })
    wrapper = mount(AgentRunPanel, { global: { plugins: [ElementPlus] } })

    const file = new File(['feature,target\n1,2'], 'examples.csv', { type: 'text/csv' })
    const input = wrapper.get<HTMLInputElement>('input[type=file]')
    Object.defineProperty(input.element, 'files', { value: [file] })
    await input.trigger('change')
    await button(wrapper, '上传 CSV').trigger('click')
    await flushPromises()

    expect(mocks.uploadDataset).toHaveBeenCalledWith({ file, targetCol: '', problemType: 'auto' })
    await button(wrapper, '运行多智能体工作流').trigger('click')
    await flushPromises()
    expect(wrapper.text()).toContain('网络连接中断')

    wrapper.unmount()
    wrapper = mount(AgentRunPanel, { global: { plugins: [ElementPlus] } })
    await wrapper.get('input[aria-label="多智能体数据集 ID"]').setValue(queued.dataset_id)
    mocks.getDataset.mockResolvedValue({ target_col: queued.target_col })
    await button(wrapper, '运行多智能体工作流').trigger('click')
    await flushPromises()
    expect(mocks.getDataset).toHaveBeenCalledWith(queued.dataset_id)
    expect(mocks.create).toHaveBeenCalledTimes(2)
    expect(mocks.create.mock.calls[1]).toEqual(mocks.create.mock.calls[0])
    expect(mocks.create.mock.calls[0]?.[0]).toEqual({
      dataset_id: 'dataset_1', target_col: 'target', problem_type: 'auto', n_trials: 10, cv_folds: 3,
    })
    expect(mocks.create.mock.calls[0]?.[1]).toMatch(/^[a-f0-9-]{36}$/)
    expect(localStorage.getItem(storageKey)).toBe(queued.run_id)
    expect(wrapper.get('.agent-run-heading .el-tag').text()).toBe('排队中')
    expect(button(wrapper, '运行多智能体工作流').attributes('disabled')).toBeDefined()
  })

  it('restores a saved run, reconnects at the last event and reads the final result', async () => {
    vi.useFakeTimers()
    localStorage.setItem(storageKey, queued.run_id)
    const running = { ...queued, status: 'running', stage: 'data', last_seq: 1 }
    mocks.get
      .mockResolvedValueOnce(running)
      .mockResolvedValueOnce(running)
      .mockResolvedValueOnce({
        ...running,
        status: 'completed',
        stage: 'evaluation',
        last_seq: 2,
        result: { model_id: 'workflow:task_1', metrics: { rmse: 0.25 } },
      })
    mocks.streamEvents
      .mockImplementationOnce(async (_, __, onEvent: (event: AgentRunEvent) => void) => {
        onEvent(dataEvent)
        throw new Error('disconnected')
      })
      .mockImplementationOnce(async (_, __, onEvent: (event: AgentRunEvent) => void) => {
        onEvent(dataEvent)
        onEvent(evaluationEvent)
        throw new Error('disconnected after final event')
      })

    wrapper = mount(AgentRunPanel, { global: { plugins: [ElementPlus] } })
    await flushPromises()
    expect(wrapper.text()).toContain('事件连接中断')
    expect(mocks.streamEvents.mock.calls[0]?.slice(0, 2)).toEqual([queued.run_id, 0])

    await vi.advanceTimersByTimeAsync(2000)
    await flushPromises()

    expect(mocks.streamEvents.mock.calls[1]?.slice(0, 2)).toEqual([queued.run_id, 1])
    expect(wrapper.text().match(/读取数据完成/g)).toHaveLength(1)
    expect(wrapper.text()).toContain('模型评估完成')
    expect(wrapper.text()).toContain('workflow:task_1')
    expect(wrapper.text()).toContain('0.25')
    expect(wrapper.text()).not.toContain('事件连接中断')
  })
})
