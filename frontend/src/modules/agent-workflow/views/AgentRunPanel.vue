<template>
  <section class="panel agent-run-panel">
    <div class="agent-run-heading">
      <h3>CSV 多智能体工作流</h3>
      <el-tag v-if="run" :type="statusTagType" effect="light">{{ displayStatus }}</el-tag>
    </div>

    <el-form class="dataset-form" label-position="top" :disabled="setupLocked" @submit.prevent>
      <el-form-item label="CSV 文件">
        <input
          ref="fileInput"
          class="file-input"
          type="file"
          accept=".csv,text/csv"
          aria-label="多智能体 CSV 文件"
          :disabled="setupLocked"
          @change="selectFile"
        />
        <el-button :loading="pending === 'upload'" :disabled="setupLocked || !selectedFile" @click="uploadDataset">上传 CSV</el-button>
        <el-button v-if="selectedFile" :disabled="setupLocked" link @click="clearFile">清除文件</el-button>
      </el-form-item>
      <el-form-item label="数据集 ID">
        <el-input v-model="datasetId" placeholder="上传后自动填入，也可粘贴已有 ID" aria-label="多智能体数据集 ID" clearable />
      </el-form-item>
      <el-form-item label="目标列">
        <el-input v-model="targetCol" placeholder="留空时使用数据集的目标列" aria-label="多智能体目标列" clearable />
      </el-form-item>
      <div class="run-options">
        <el-form-item label="问题类型">
          <el-select v-model="problemType" aria-label="多智能体问题类型">
            <el-option label="自动识别" value="auto" />
            <el-option label="二分类" value="binary_classification" />
            <el-option label="多分类" value="multiclass_classification" />
            <el-option label="回归" value="regression" />
          </el-select>
        </el-form-item>
        <el-form-item label="Trial 数">
          <el-input-number v-model="nTrials" aria-label="多智能体 Trial 数" :min="10" :max="100" :precision="0" controls-position="right" />
        </el-form-item>
        <el-form-item label="CV 折数">
          <el-input-number v-model="cvFolds" aria-label="多智能体 CV 折数" :min="3" :max="10" :precision="0" controls-position="right" />
        </el-form-item>
        <el-button
          type="primary"
          :loading="pending === 'start'"
          :disabled="setupLocked || !datasetId.trim() || selectedFile !== null || nTrials == null || cvFolds == null"
          @click="startRun"
        >
          运行多智能体工作流
        </el-button>
      </div>
    </el-form>

    <el-alert v-if="actionError" type="error" :title="actionError" show-icon :closable="false" />

    <div class="run-lookup">
      <el-input
        v-model="runLookup"
        placeholder="运行 ID"
        aria-label="查找多智能体运行"
        :disabled="pending !== null || runActive"
        @keyup.enter="openRun()"
      />
      <el-button
        :loading="pending === 'open'"
        :disabled="pending !== null || runActive || !runLookup.trim()"
        @click="openRun()"
      >
        查看运行
      </el-button>
      <el-button
        v-if="runActive"
        type="danger"
        plain
        :loading="pending === 'cancel'"
        :disabled="pending !== null || run?.cancel_requested"
        @click="cancelRun"
      >
        取消运行
      </el-button>
    </div>

    <template v-if="run">
      <div class="run-context">
        <span>运行 ID <strong>{{ run.run_id }}</strong></span>
        <span>数据集 <strong>{{ run.dataset_id }}</strong></span>
        <span>目标列 <strong>{{ run.target_col }}</strong></span>
      </div>
      <ol class="run-stages" aria-label="多智能体运行阶段">
        <li
          v-for="([stage, label], index) in stages"
          :key="stage"
          :class="stageState(index)"
          :aria-current="index === currentStageIndex && runActive ? 'step' : undefined"
        >
          {{ label }}
        </li>
      </ol>
      <el-alert v-if="reconnecting" type="warning" title="事件连接中断，正在重新连接。" show-icon :closable="false" />
      <el-alert v-if="run.error" type="error" :title="run.error" show-icon :closable="false" />
      <el-table v-if="events.length" :data="visibleEvents" row-key="seq" max-height="240" aria-label="多智能体运行事件">
        <el-table-column label="阶段" width="130">
          <template #default="{ row }">{{ stageName(row.stage) }}</template>
        </el-table-column>
        <el-table-column label="状态" width="105">
          <template #default="{ row }">{{ statusLabels[row.status] ?? row.status }}</template>
        </el-table-column>
        <el-table-column prop="message" label="事件" />
      </el-table>

      <section v-if="run.result" class="run-result" aria-label="多智能体留出集评估">
        <h4>留出集评估</h4>
        <p v-if="run.result.model_id">模型 ID <strong>{{ run.result.model_id }}</strong></p>
        <dl class="run-metrics">
          <div v-for="(value, metric) in run.result.metrics" :key="metric">
            <dt>{{ metric }}</dt>
            <dd>{{ formatMetric(value) }}</dd>
          </div>
        </dl>
      </section>
    </template>
  </section>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef } from 'vue'

import { agentRunsApi, type AgentRun, type AgentRunEvent, type CreateAgentRunInput } from '@/api/agentRuns'
import type { ProblemType } from '@/api/problem'
import { trainingApi } from '@/api/training'

const LAST_RUN_STORAGE_KEY = 'agentic_ml_studio_last_csv_run'
const SUBMISSION_STORAGE_KEY = 'agentic_ml_studio_pending_csv_run'
const RECONNECT_DELAY_MS = 2000
const stages = [
  ['data', '读取数据'],
  ['eda', '数据分析'],
  ['features', '特征策略'],
  ['automl', 'AutoML 配置'],
  ['training', '模型训练'],
  ['evaluation', '模型评估'],
] as const
const stageLabels = new Map<string, string>(stages)
const statusLabels: Record<string, string> = {
  queued: '排队中',
  running: '运行中',
  started: '已开始',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
  cancelling: '取消中',
  skipped: '已跳过',
}

const fileInput = ref<HTMLInputElement | null>(null)
const selectedFile = shallowRef<File | null>(null)
const datasetId = ref('')
const targetCol = ref('')
const problemType = ref<ProblemType>('auto')
const nTrials = ref<number | undefined>(10)
const cvFolds = ref<number | undefined>(3)
const runLookup = ref('')
const run = shallowRef<AgentRun | null>(null)
const events = ref<AgentRunEvent[]>([])
const pending = ref<'upload' | 'start' | 'open' | 'cancel' | null>(null)
const actionError = ref('')
const reconnecting = ref(false)
let cursor = 0
let stream: AbortController | null = null
let retryTimer: number | undefined
let mounted = false
let pendingSubmission: { payload: string; key: string } | null = null

const runActive = computed(() => run.value?.status === 'queued' || run.value?.status === 'running')
const setupLocked = computed(() => runActive.value || pending.value !== null)
const latestEvent = computed(() => events.value.at(-1))
const displayStatus = computed(() => {
  if (!run.value) return ''
  if (runActive.value && run.value.cancel_requested) return statusLabels.cancelling
  return run.value.status === 'queued' && latestEvent.value?.status !== 'queued' && stageLabels.has(latestEvent.value?.stage ?? '')
    ? statusLabels.running
    : statusLabels[run.value.status]
})
const statusTagType = computed(() => {
  if (run.value?.status === 'completed') return 'success'
  if (run.value?.status === 'failed') return 'danger'
  if (runActive.value) return 'primary'
  return 'info'
})
const currentStageIndex = computed(() => {
  const latest = latestEvent.value
  const recordedStage = run.value?.stage
  const stage = latest && latest.seq >= (run.value?.last_seq ?? 0) ? latest.stage ?? recordedStage : recordedStage
  return stages.findIndex(([key]) => key === stage)
})
const visibleEvents = computed(() => events.value.slice(-100).reverse())

function stageState(index: number) {
  if (run.value?.status === 'completed' || index < currentStageIndex.value) return 'is-complete'
  if (index !== currentStageIndex.value) return undefined
  if (run.value?.status === 'failed') return 'is-failed'
  return runActive.value ? 'is-active' : undefined
}

function stageName(stage: string | null) {
  return stage ? stageLabels.get(stage) ?? stage : '运行'
}

function formatMetric(value: unknown) {
  if (typeof value === 'number') return Number.isFinite(value) ? value.toLocaleString('en-US', { maximumFractionDigits: 6 }) : '—'
  return typeof value === 'string' || typeof value === 'boolean' ? String(value) : '—'
}

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}

function selectFile(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0] ?? null
  actionError.value = ''
  if (file && !file.name.toLowerCase().endsWith('.csv')) {
    input.value = ''
    selectedFile.value = null
    actionError.value = '请选择 CSV 文件。'
    return
  }
  selectedFile.value = file
}

function clearFile() {
  selectedFile.value = null
  if (fileInput.value) fileInput.value.value = ''
}

async function uploadDataset() {
  if (setupLocked.value || !selectedFile.value) return
  pending.value = 'upload'
  actionError.value = ''
  try {
    const dataset = await trainingApi.uploadDataset({
      file: selectedFile.value,
      targetCol: targetCol.value,
      problemType: problemType.value,
    })
    datasetId.value = dataset.dataset_id
    targetCol.value = dataset.target_col
    clearFile()
  } catch (error) {
    actionError.value = errorMessage(error)
  } finally {
    pending.value = null
  }
}

function newSubmissionKey() {
  if (crypto.randomUUID) return crypto.randomUUID()
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  bytes[6] = (bytes[6]! & 0x0f) | 0x40
  bytes[8] = (bytes[8]! & 0x3f) | 0x80
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('')
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-')
}

function rememberSubmission(value: typeof pendingSubmission) {
  pendingSubmission = value
  try {
    if (value) sessionStorage.setItem(SUBMISSION_STORAGE_KEY, JSON.stringify(value))
    else sessionStorage.removeItem(SUBMISSION_STORAGE_KEY)
  } catch {
    // The current page can still reuse the key when storage is disabled.
  }
}

async function startRun() {
  const id = datasetId.value.trim()
  if (setupLocked.value || !id || selectedFile.value || nTrials.value == null || cvFolds.value == null) return
  pending.value = 'start'
  actionError.value = ''
  try {
    const target = targetCol.value.trim() || (await agentRunsApi.getDataset(id)).target_col
    const input: CreateAgentRunInput = {
      dataset_id: id,
      target_col: target,
      problem_type: problemType.value,
      n_trials: nTrials.value,
      cv_folds: cvFolds.value,
    }
    const payload = JSON.stringify(input)
    const submission = pendingSubmission?.payload === payload ? pendingSubmission : { payload, key: newSubmissionKey() }
    rememberSubmission(submission)
    const snapshot = await agentRunsApi.create(input, submission.key)
    rememberSubmission(null)
    rememberRun(snapshot.run_id)
    if (mounted) adoptRun(snapshot)
  } catch (error) {
    actionError.value = errorMessage(error)
  } finally {
    pending.value = null
  }
}

async function openRun() {
  const id = runLookup.value.trim()
  if (!id || setupLocked.value) return
  pending.value = 'open'
  actionError.value = ''
  try {
    const snapshot = await agentRunsApi.get(id)
    if (mounted) {
      rememberRun(snapshot.run_id)
      adoptRun(snapshot)
    }
  } catch (error) {
    actionError.value = errorMessage(error)
  } finally {
    pending.value = null
  }
}

async function cancelRun() {
  const current = run.value
  if (!current || !runActive.value || current.cancel_requested || pending.value) return
  pending.value = 'cancel'
  actionError.value = ''
  try {
    applySnapshot(await agentRunsApi.cancel(current.run_id))
  } catch (error) {
    actionError.value = errorMessage(error)
  } finally {
    pending.value = null
  }
}

function rememberRun(id: string) {
  try {
    localStorage.setItem(LAST_RUN_STORAGE_KEY, id)
  } catch {
    // Manual lookup remains available when browser storage is disabled.
  }
}

function adoptRun(snapshot: AgentRun) {
  stopFollowing()
  run.value = snapshot
  runLookup.value = snapshot.run_id
  events.value = []
  cursor = 0
  reconnecting.value = false
  stream = new AbortController()
  void followRun(snapshot.run_id, stream.signal)
}

function applySnapshot(snapshot: AgentRun) {
  if (run.value?.run_id === snapshot.run_id && snapshot.last_seq >= run.value.last_seq) {
    run.value = snapshot
  }
}

function stopFollowing() {
  stream?.abort()
  stream = null
  window.clearTimeout(retryTimer)
  retryTimer = undefined
}

async function followRun(id: string, signal: AbortSignal) {
  if (signal.aborted || !run.value || (!runActive.value && cursor >= run.value.last_seq)) return
  let interrupted = false
  try {
    await agentRunsApi.streamEvents(id, cursor, (event) => {
      if (signal.aborted || event.run_id !== id || !Number.isSafeInteger(event.seq) || event.seq <= cursor) return
      cursor = event.seq
      events.value.push(event)
      reconnecting.value = false
    }, signal)
  } catch {
    interrupted = true
  }
  if (signal.aborted) return
  try {
    const snapshot = await agentRunsApi.get(id, signal)
    if (!signal.aborted) applySnapshot(snapshot)
  } catch {
    interrupted = true
  }
  if (signal.aborted || !run.value) return
  const shouldRetry = runActive.value || cursor < run.value.last_seq
  reconnecting.value = interrupted && shouldRetry
  if (shouldRetry) {
    retryTimer = window.setTimeout(() => void followRun(id, signal), RECONNECT_DELAY_MS)
  }
}

onMounted(() => {
  mounted = true
  try {
    const stored = JSON.parse(sessionStorage.getItem(SUBMISSION_STORAGE_KEY) ?? 'null')
    if (typeof stored?.payload === 'string' && typeof stored?.key === 'string') pendingSubmission = stored
  } catch {
    // An invalid stored submission can be replaced by a new one.
  }
  try {
    runLookup.value = localStorage.getItem(LAST_RUN_STORAGE_KEY) ?? ''
  } catch {
    // Opening a run by ID remains available.
  }
  if (runLookup.value) void openRun()
})

onBeforeUnmount(() => {
  mounted = false
  stopFollowing()
})
</script>

<style scoped>
.agent-run-panel {
  display: grid;
  gap: 14px;
}

.agent-run-heading,
.run-options,
.run-lookup,
.run-context {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 16px;
}

.agent-run-heading {
  justify-content: space-between;
}

.agent-run-heading h3,
.run-result h4 {
  margin: 0;
}

.dataset-form {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr));
  gap: 14px 18px;
}

.dataset-form :deep(.el-form-item) {
  margin: 0;
}

.dataset-form :deep(.el-form-item__content) {
  gap: 8px;
}

.file-input {
  box-sizing: border-box;
  min-width: 0;
  max-width: 100%;
  flex: 1 1 180px;
  padding: 5px;
  border: 1px solid #d0dced;
}

.run-options {
  grid-column: 1 / -1;
  align-items: flex-end;
}

.run-options :deep(.el-select) {
  min-width: 136px;
}

.run-lookup :deep(.el-input) {
  width: min(100%, 320px);
}

.run-lookup :deep(.el-button + .el-button) {
  margin-left: 0;
}

.run-context {
  color: var(--workbench-muted, #51658e);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.run-context strong,
.run-result strong {
  color: var(--workbench-ink, #08143b);
}

.run-stages,
.run-metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(105px, 1fr));
  gap: 8px;
  margin: 0;
  padding: 0;
}

.run-stages li,
.run-metrics > div {
  list-style: none;
  border: 1px solid #d0dced;
  border-radius: 8px;
  padding: 8px 10px;
  background: #f6f9ff;
  color: var(--workbench-muted, #51658e);
  font-size: 13px;
}

.run-stages .is-active {
  border-color: #7eafff;
  background: #e5f0ff;
  color: #174a9b;
  font-weight: 700;
}

.run-stages .is-complete {
  border-color: #b4decf;
  background: #edf9f3;
  color: #19624c;
}

.run-stages .is-failed {
  border-color: #f3c8c3;
  background: #fff2ef;
  color: #a82525;
}

.run-result p {
  margin: 8px 0;
  overflow-wrap: anywhere;
}

.run-metrics dd {
  margin: 4px 0 0;
  color: var(--workbench-ink, #08143b);
  font-size: 16px;
  font-weight: 700;
}
</style>
