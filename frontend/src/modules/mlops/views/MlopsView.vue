<template>
  <section class="workspace-theme mlops-workspace">
    <div class="section-heading mlops-heading">
      <div>
        <h2>MLOps 监控</h2>
        <p>展示调度器状态、PSI 漂移报告、模型健康、巡检日志，并支持触发重训任务。</p>
      </div>
      <el-button type="primary" :loading="loading" :disabled="changingSource || savingThresholds" @click="loadAll">刷新监控</el-button>
    </div>

    <el-alert v-if="errorMessage" type="error" :title="errorMessage" show-icon :closable="false" />

    <section class="status-strip">
      <div class="status-item">
        <span>调度器</span>
        <strong>{{ status ? (status.scheduler_running ? '运行中' : '未运行') : '—' }}</strong>
      </div>
      <div class="status-item">
        <span>下次巡检</span>
        <strong>{{ nextRunLabel }}</strong>
      </div>
      <div class="status-item">
        <span>待执行重训</span>
        <strong>{{ status ? pendingCount : '—' }}</strong>
      </div>
      <div class="status-item">
        <span>{{ historyId ? '当时重训建议' : '重训建议' }}</span>
        <strong>{{ retrainAdvice }}</strong>
      </div>
    </section>

    <div class="mlops-grid">
      <section class="panel">
        <div class="panel-title">
          <h3>PSI 漂移检测</h3>
          <span>{{ selectedId || '点击模型健康列表中的模型查看报告' }}</span>
        </div>
        <div class="inline-form">
          <el-input
            v-model="modelVersion"
            placeholder="模型 ID（留空巡检全部模型）"
            aria-label="巡检模型版本"
            clearable
          />
          <el-button plain :disabled="!selectedId" :loading="querying" @click="loadDrift()">查询</el-button>
          <el-button type="primary" plain :loading="inspecting" :disabled="changingSource" @click="runInspect">立即巡检</el-button>
          <el-button
            type="warning"
            plain
            :loading="retraining"
            :disabled="!canRetrain"
            :aria-describedby="retrainDisabledReason ? 'retrain-disabled-reason' : undefined"
            @click="triggerRetrain"
          >
            触发重训
          </el-button>
        </div>
        <p v-if="retrainDisabledReason" id="retrain-disabled-reason" class="report-note" role="status">
          无法触发重训，{{ retrainDisabledReason }}
        </p>
        <div class="inspection-options">
          <span>巡检天数</span>
          <el-input-number
            v-model="inspectDays"
            aria-label="巡检天数"
            :min="1"
            :max="30"
            :precision="0"
            size="small"
            :disabled="!!currentBinding && !currentBinding.time_column"
          />
          <span role="status">{{ currentBindingLabel }}</span>
        </div>
        <div class="inline-form bind-form">
          <el-select
            v-model="connectionId"
            aria-label="巡检源连接"
            filterable
            placeholder="巡检源连接（启用）"
            :loading="loadingConnections"
          >
            <el-option
              v-for="connection in connections"
              :key="connection.id"
              :label="`${connection.name}（${connection.db_type}）`"
              :value="connection.id"
            />
          </el-select>
          <el-select
            v-model="tableName"
            aria-label="巡检源表"
            filterable
            placeholder="巡检源表"
            :loading="loadingTables"
          >
            <el-option v-for="table in tableOptions" :key="table" :label="table" :value="table" />
          </el-select>
          <el-input v-model="bindTimeColumn" placeholder="时间列（可选）" aria-label="巡检源时间列" clearable />
          <el-button plain :disabled="!canBindSource" @click="bindSource">绑定为巡检源</el-button>
          <el-button plain :disabled="!canUnbindSource" @click="unbindSource">解除绑定</el-button>
        </div>
        <div class="inline-form threshold-form">
          <span class="threshold-label">PSI 阈值（轻微 / 严重）</span>
          <el-input-number
            v-model="thresholdLow"
            aria-label="轻微漂移阈值"
            controls-position="right"
            :disabled="settingsState !== 'ready' || savingThresholds"
            :step="0.05"
          />
          <el-input-number
            v-model="thresholdHigh"
            aria-label="严重漂移阈值"
            controls-position="right"
            :disabled="settingsState !== 'ready' || savingThresholds"
            :step="0.05"
          />
          <el-button plain :loading="savingThresholds" :disabled="!thresholdPayload" @click="saveThresholds">保存阈值</el-button>
        </div>
        <p v-if="settingsState === 'error'" class="report-note" role="status">PSI 阈值读取失败，请刷新监控后重试</p>
        <p v-else-if="settingsState === 'ready' && !thresholdPayload" class="report-note" role="status">
          PSI 阈值须满足 0 &lt; 轻微 &lt; 严重 ≤ 100
        </p>
        <section
          v-if="historyId || driftReport?.inspection_id || driftReport?.timestamp || driftReport?.sampling"
          ref="reportHeader"
          class="report-header"
          :class="{ 'report-history': historyId }"
          tabindex="-1"
          aria-label="巡检详情"
        >
          <div class="report-heading">
            <strong>{{ historyId ? '历史巡检（只读）' : '最近巡检' }}</strong>
            <span>{{ driftReport?.source }} {{ driftReport?.timestamp?.replace('T', ' ') }}</span>
            <el-button v-if="historyId" type="primary" link @click="loadDrift()">返回最新报告</el-button>
          </div>
          <span>巡检编号 {{ historyId || driftReport?.inspection_id || '未记录' }}</span>
          <span v-if="driftReport?.workflow_run_id">工作流版本 {{ driftReport.workflow_run_id }}</span>
          <span v-if="driftReport?.sampling">{{ samplingLabel(driftReport.sampling) }}</span>
          <span v-else-if="driftReport">未记录采样信息</span>
          <span v-if="reportThresholds">
            当次 PSI 阈值　轻微 ≥ {{ reportThresholds.low }}　严重 ≥ {{ reportThresholds.high }}
          </span>
          <span v-else-if="reportCounts.total">当次阈值不可用，缺少等级的特征按默认值 0.1 / 0.2 判断</span>
          <span v-if="querying" role="status">正在读取巡检记录</span>
        </section>
        <p v-if="driftReport?.message" class="report-note" role="status">
          {{ driftReport.message }}
          <span v-if="driftReport.last_success_at">
            上次成功巡检 {{ driftReport.last_success_at.slice(0, 19).replace('T', ' ') }}
          </span>
        </p>
        <div v-if="driftReport" class="summary-grid">
          <span>已评估特征 {{ reportCounts.total }}</span>
          <span>漂移 {{ reportCounts.drifted }}</span>
          <span>严重 {{ reportCounts.critical }}</span>
        </div>
        <el-table :data="psiRows" height="300" :empty-text="emptyReportText">
          <el-table-column prop="feature" label="特征" />
          <el-table-column label="PSI" width="120">
            <template #default="{ row }">{{ row.psi?.toFixed(4) ?? '—' }}</template>
          </el-table-column>
          <el-table-column label="状态" width="152">
            <template #default="{ row }">
              <el-tag :type="row.tag" effect="light">{{ row.label }}</el-tag>
              <small v-if="row.samples != null" class="metric-name">有效样本 {{ row.samples }} 条</small>
            </template>
          </el-table-column>
        </el-table>
      </section>

      <section class="panel">
        <div class="panel-title">
          <h3>模型健康</h3>
          <span>{{ healthUnavailable ? '模型健康暂不可用' : `${healthRows.length} 个模型` }}</span>
        </div>
        <el-table :data="healthRows" height="386" @row-click="selectModel">
          <el-table-column label="模型" min-width="120">
            <template #default="{ row }">
              <button type="button" class="model-link" :title="row.模型" @click.stop="selectModel(row)">
                {{ row.模型 }}
              </button>
            </template>
          </el-table-column>
          <el-table-column label="最佳指标" width="110">
            <template #default="{ row }">
              <span class="metric-value">{{ row.最佳指标 ?? '-' }}</span>
              <small v-if="row.指标名" class="metric-name">{{ row.指标名 }}</small>
            </template>
          </el-table-column>
          <el-table-column prop="健康度" label="健康度" width="100" />
          <el-table-column label="留存预测样本数" width="128" align="right">
            <template #default="{ row }">{{ row.留存预测样本数 ?? row.调用次数 ?? '—' }}</template>
          </el-table-column>
        </el-table>
      </section>
    </div>

    <section class="panel">
      <div class="panel-title">
        <h3>巡检日志</h3>
        <div class="log-actions">
          <el-select
            v-model="logModel"
            aria-label="日志模型"
            clearable
            filterable
            placeholder="全部模型"
            @change="loadLogs()"
          >
            <el-option v-for="model in logModels" :key="model" :label="model" :value="model" />
          </el-select>
          <span>日志条数</span>
          <el-input-number v-model="logCount" aria-label="日志条数" :min="1" :max="100" :precision="0" controls-position="right" />
          <el-button plain :loading="logsLoading" @click="loadLogs()">刷新日志</el-button>
        </div>
      </div>
      <el-table :data="logs" height="320">
        <el-table-column label="时间" width="190">
          <template #default="{ row }">
            <span :title="row.timestamp">{{ row.时间 }}</span>
            <small v-if="row.inspection_id" class="metric-name log-id" :title="row.inspection_id">{{ row.inspection_id }}</small>
          </template>
        </el-table-column>
        <el-table-column prop="事件" label="事件" width="140" />
        <el-table-column label="结果" width="120">
          <template #default="{ row }">
            <el-tag :type="logTagType(row.结果)" effect="light">
              {{ row.结果 === '重训' ? '建议重训' : row.结果 }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="详情" label="详情" min-width="260" />
        <el-table-column label="巡检记录" width="120" fixed="right">
          <template #default="{ row }">
            <el-button
              v-if="row.model_id && row.inspection_id"
              type="primary" link :title="row.inspection_id"
              @click="viewHistory(row.model_id, row.inspection_id)"
            >查看报告</el-button>
            <span v-else>—</span>
          </template>
        </el-table-column>
      </el-table>
      <div v-if="logOffset || hasMoreLogs" class="log-pages">
        <span v-if="logs.length" aria-live="polite">第 {{ logOffset + 1 }}–{{ logOffset + logs.length }} 条</span>
        <el-button plain size="small" :disabled="logsLoading || !logOffset" @click="loadLogs(Math.max(0, logOffset - (logCount ?? 7)))">
          上一页
        </el-button>
        <el-button plain size="small" :disabled="logsLoading || !hasMoreLogs" @click="loadLogs(logOffset + logs.length)">
          下一页
        </el-button>
      </div>
    </section>

    <section v-if="status?.retrain_jobs?.length" class="panel">
      <div class="panel-title">
        <h3>重训任务</h3>
        <span>{{ pendingCount }} 个待执行 · {{ runningCount }} 个执行中</span>
        <el-button plain @click="refreshSchedule">刷新任务</el-button>
      </div>
      <el-table :data="status.retrain_jobs" max-height="320" row-key="job_id">
        <el-table-column label="模型" min-width="180">
          <template #default="{ row }">
            {{ row.model_id }}
            <small class="metric-name">{{ row.kind === 'manual' ? '手动重训' : '自动重训' }}</small>
          </template>
        </el-table-column>
        <el-table-column label="重训状态" width="135">
          <template #default="{ row }">
            <el-tag :type="jobTagType(row.status)" effect="light">
              {{ jobLabels[row.status] ?? row.status }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column label="任务时间" width="225">
          <template #default="{ row }">
            <span v-if="row.next_run">计划 {{ formatTime(row.next_run) }}</span>
            <small class="metric-name">更新 {{ formatTime(row.updated_at) }}</small>
          </template>
        </el-table-column>
        <el-table-column label="详情" prop="message" min-width="200" />
        <el-table-column label="关联巡检" width="120" fixed="right">
          <template #default="{ row }">
            <div v-if="row.inspection_id || row.review_inspection_id" class="linked-reports">
              <el-button
                v-if="row.inspection_id"
                type="primary" link :title="row.inspection_id"
                @click="viewHistory(row.model_id, row.inspection_id)"
              >{{ row.review_inspection_id && row.review_inspection_id !== row.inspection_id ? '触发报告' : '查看报告' }}</el-button>
              <el-button
                v-if="row.review_inspection_id && row.review_inspection_id !== row.inspection_id"
                type="primary" link :title="row.review_inspection_id"
                @click="viewHistory(row.model_id, row.review_inspection_id)"
              >复核报告</el-button>
            </div>
            <span v-else>—</span>
          </template>
        </el-table-column>
      </el-table>
    </section>
  </section>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import { ElMessage } from 'element-plus/es/components/message/index.mjs'

import {
  mlopsApi,
  type DriftReport,
  type InspectionLogRow,
  type InspectionSampling,
  type MlopsStatus,
  type ModelHealthRow,
  type OnlineSourceBinding,
} from '@/api/mlops'
import { useDatabaseTableSource } from '@/shared/composables/useDatabaseTableSource'

type ConfigState = 'loading' | 'ready' | 'error'

interface PsiRow {
  feature: string
  psi?: number
  tag: 'success' | 'warning' | 'danger' | 'info'
  label: string
  samples?: number
}

const skipReasons: Record<string, string> = {
  missing_column: '缺少字段',
  all_missing: '全部缺失',
  insufficient_samples: '有效样本不足',
  invalid_values: '包含非法值',
  invalid_baseline: '基线异常',
}

const jobLabels: Record<string, string> = {
  queued: '待执行',
  running: '执行中',
  retrained: '已保存新模型',
  not_improved: '未优于原模型',
  unsupported: '不支持重训',
  no_data: '数据不可用',
  model_missing: '模型不存在',
  retrain_failed: '重训失败',
  skipped: '已跳过',
  cancelled: '已取消',
  interrupted: '已中断',
}

const loading = ref(false)
const retraining = ref(false)
const inspecting = ref(false)
const querying = ref(false)
let reportRequest = 0
let logRequest = 0
let statusRequest = 0
let healthRequest = 0
const errorMessage = ref('')
const modelVersion = ref('')
const selectedId = computed(() => modelVersion.value.trim())
const historyId = ref('')
const reportHeader = ref<HTMLElement>()
const inspectDays = ref(7)
const logCount = ref(7)
const logModel = ref('')
const logOffset = ref(0)
const hasMoreLogs = ref(false)
const logsLoading = ref(false)
const status = ref<MlopsStatus | null>(null)
const pendingCount = computed(() => status.value?.retrain_jobs?.filter((job) => job.status === 'queued').length ?? 0)
const runningCount = computed(() => status.value?.retrain_jobs?.filter((job) => job.status === 'running').length ?? 0)
const driftReport = ref<DriftReport | null>(null)
const healthRows = ref<ModelHealthRow[]>([])
const healthUnavailable = ref(false)
const logModels = computed(() => healthRows.value.flatMap((row) => row.模型 ? [row.模型] : []))
const logs = ref<InspectionLogRow[]>([])
const sourceState = ref<ConfigState>('loading')
const sourceFailure = ref('')
const changingSource = ref(false)
const onlineSources = ref<Record<string, OnlineSourceBinding>>({})
const sourceErrors = ref<Record<string, string>>({})
const bindTimeColumn = ref('')
const settingsState = ref<ConfigState>('loading')
const savingThresholds = ref(false)
const thresholdLow = ref<number>()
const thresholdHigh = ref<number>()
const thresholdPayload = computed(() => {
  const low = thresholdLow.value
  const high = thresholdHigh.value
  if (settingsState.value !== 'ready' || low == null || high == null || !(0 < low && low < high && high <= 100)) return null
  return { psi_threshold_low: low, psi_threshold_high: high }
})
const {
  connections,
  connectionId,
  tableName,
  tableOptions,
  loadingConnections,
  loadingTables,
  canImportTable,
  loadConnections,
} = useDatabaseTableSource()

const selectedHealth = computed(() =>
  selectedId.value ? healthRows.value.find((row) => row.模型 === selectedId.value) : undefined,
)
const retrainDisabledReason = computed(() => {
  if (historyId.value) return '正在查看历史巡检，请先返回最新报告'
  if (!selectedHealth.value) return ''
  if (selectedHealth.value.重训不可用原因) return selectedHealth.value.重训不可用原因
  if (status.value?.retrain_jobs?.some((job) => job.model_id === selectedId.value
    && (job.status === 'running' || (job.status === 'queued' && job.kind === 'manual')))) {
    return '已有手动任务排队或正在重训，请刷新任务查看进度'
  }
  return /^(manual|automl):/.test(selectedId.value) ? '' : '仅手动训练和 AutoML 模型支持重训'
})
const canRetrain = computed(() =>
  !!selectedHealth.value && !retrainDisabledReason.value && !!driftReport.value
  && !querying.value && !inspecting.value && !retraining.value && !changingSource.value,
)
const canChangeSource = computed(() => sourceState.value === 'ready' && !changingSource.value && !inspecting.value)
const canBindSource = computed(() => canChangeSource.value && !!selectedHealth.value && canImportTable.value && !loadingTables.value)
const currentBinding = computed(() =>
  Object.hasOwn(onlineSources.value, selectedId.value) ? onlineSources.value[selectedId.value] : undefined,
)
const bindingError = computed(() =>
  Object.hasOwn(sourceErrors.value, selectedId.value) ? sourceErrors.value[selectedId.value] : undefined,
)
const canUnbindSource = computed(() => canChangeSource.value && !!(currentBinding.value || bindingError.value))
const currentBindingLabel = computed(() => {
  if (sourceState.value === 'loading') return '正在读取巡检源配置'
  if (sourceState.value === 'error') return `巡检源配置读取失败，${sourceFailure.value}`
  if (!selectedId.value) return '留空巡检全部模型，无时间列的绑定表不限时间'
  if (bindingError.value) return bindingError.value
  const binding = currentBinding.value
  if (!binding) return '未绑定（使用预测日志）'
  const timePart = binding.time_column ? `，时间列 ${binding.time_column}` : '，未设时间列，不限时间'
  return `${binding.table_name}（连接 ${binding.connection_id}${timePart}）`
})

watch(selectedId, () => {
  // A → B → A 时也要丢弃第一次查询 A 的迟到响应。
  reportRequest++
  historyId.value = ''
  driftReport.value = null
  querying.value = false
  errorMessage.value = ''
}, { flush: 'sync' })

const retrainAdvice = computed(() => {
  if (!selectedId.value && healthUnavailable.value) return '—'
  if (!selectedId.value) return `${healthRows.value.filter((row) => row.健康度 === '需重训').length} 个模型需重训`
  const report = driftReport.value
  if (!report) return '待查询'
  if (!reportCounts.value.total) return '无法评估'
  if (Object.keys(report.skipped_features ?? {}).length) return '部分可评估'
  return report.summary?.needs_retrain ? '需要' : '暂无'
})

const emptyReportText = computed(() => {
  if (querying.value) return '正在查询漂移报告'
  if (driftReport.value) return '暂无可评估特征'
  return selectedId.value ? '点击查询查看当前模型报告' : '选择模型查看特征漂移'
})

const nextRunLabel = computed(() => {
  const value = status.value?.next_run
  if (!value) return '-'
  const parts = value.match(/^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})/)
  return parts ? `${parts[1]} ${parts[2]}` : value
})

function formatTime(value?: string | null) {
  return value?.replace('T', ' ').replace(/\.\d+/, '') ?? ''
}

function samplingLabel(sampling: InspectionSampling) {
  const database = sampling.source === 'database'
  const parts = [database ? ['数据库表', sampling.table_name].filter(Boolean).join(' ') : '预测日志']
  if (sampling.time_column) parts.push(`时间列 ${sampling.time_column}`)
  if (sampling.start && sampling.end) {
    parts.push(`${formatTime(sampling.start)} 至 ${formatTime(sampling.end)}`)
  } else if (database && !sampling.time_column) {
    parts.push('不限时间')
  } else if (sampling.days) {
    parts.push(`近 ${sampling.days} 天`)
  }
  parts.push(`采样 ${sampling.rows} 行`)
  if (sampling.limit) parts.push(`上限 ${sampling.limit} 行`)
  return parts.join(' · ')
}

const reportThresholds = computed(() => {
  const thresholds = driftReport.value?.thresholds
  if (!thresholds || !Number.isFinite(thresholds.low) || !Number.isFinite(thresholds.high)) return null
  return thresholds.low >= 0 && thresholds.low < thresholds.high ? thresholds : null
})

const psiRows = computed<PsiRow[]>(() => {
  const report = driftReport.value
  if (!report) return []
  // 缺少历史阈值时，与巡检日志和通知统一使用原始默认值。
  const { low, high } = reportThresholds.value ?? { low: 0.1, high: 0.2 }
  const rows: PsiRow[] = []
  for (const [feature, info] of Object.entries(report.features ?? {})) {
    const psi = typeof info?.psi === 'number' && Number.isFinite(info.psi) ? info.psi : undefined
    // 历史报告优先使用巡检时的结论，避免设置更新或小数舍入改变标签。
    const severity = info?.severity
    const level = severity && ['critical', 'warning', 'normal'].includes(severity)
      ? severity
      : psi == null ? 'unknown' : psi >= high ? 'critical' : psi >= low ? 'warning' : 'normal'
    if (level === 'critical') rows.push({ feature, psi, tag: 'danger', label: '严重漂移' })
    else if (level === 'warning') rows.push({ feature, psi, tag: 'warning', label: '轻微漂移' })
    else if (level === 'normal') rows.push({ feature, psi, tag: 'success', label: '稳定' })
    else rows.push({ feature, psi, tag: 'info', label: '无法评估' })
  }
  for (const [feature, item] of Object.entries(report.skipped_features ?? {})) {
    rows.push({ feature, tag: 'info', label: skipReasons[item?.reason] ?? '无法评估', samples: item?.n_samples })
  }
  return rows
})

const reportCounts = computed(() => {
  const summary = driftReport.value?.summary
  const rows = psiRows.value
  const critical = summary?.critical_features ?? rows.filter((item) => item.tag === 'danger').length
  const drifted = summary?.drifted_features ?? rows.filter((item) => ['danger', 'warning'].includes(item.tag)).length
  return {
    total: summary?.total_features ?? Object.keys(driftReport.value?.features ?? {}).length,
    critical,
    drifted: Math.max(critical, drifted),
  }
})

async function loadAll() {
  if (loading.value || changingSource.value || savingThresholds.value) return
  loading.value = true
  errorMessage.value = ''
  try {
    const results = await Promise.allSettled([
      loadStatus(), loadDrift(historyId.value), loadHealth(), loadLogs(), loadOnlineSources(), loadSettings(),
      loadConnections().then((message) => { if (message) throw new Error(message) }),
    ])
    const failure = results.find((result) => result.status === 'rejected')
    if (failure) errorMessage.value = failure.reason instanceof Error ? failure.reason.message : 'MLOps 数据加载失败'
  } finally {
    loading.value = false
  }
}

async function loadSettings() {
  settingsState.value = 'loading'
  try {
    const settings = await mlopsApi.getSettings()
    thresholdLow.value = settings.psi_threshold_low
    thresholdHigh.value = settings.psi_threshold_high
    settingsState.value = 'ready'
  } catch {
    thresholdLow.value = thresholdHigh.value = undefined
    settingsState.value = 'error'
  }
}

async function saveThresholds() {
  if (!thresholdPayload.value || savingThresholds.value) return
  savingThresholds.value = true
  errorMessage.value = ''
  try {
    const settings = await mlopsApi.updateSettings(thresholdPayload.value)
    thresholdLow.value = settings.psi_threshold_low
    thresholdHigh.value = settings.psi_threshold_high
    ElMessage.success('PSI 阈值已更新，下次巡检生效')
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : '阈值保存失败'
  } finally {
    savingThresholds.value = false
  }
}

async function loadOnlineSources() {
  sourceState.value = 'loading'
  try {
    const response = await mlopsApi.getOnlineSources()
    onlineSources.value = response.sources
    sourceErrors.value = response.errors ?? {}
    sourceState.value = 'ready'
  } catch (error) {
    onlineSources.value = {}
    sourceErrors.value = {}
    sourceFailure.value = error instanceof Error ? error.message : '请刷新监控后重试'
    sourceState.value = 'error'
  }
}

async function refreshAfterBindingChange(model: string) {
  // 绑定变更会影响最新巡检结论和重训可用性，已打开的历史报告仍对应原数据源。
  await Promise.all([
    loadOnlineSources(),
    refreshSchedule(),
    selectedId.value === model && !historyId.value && (driftReport.value || querying.value) && loadDrift(),
    loadHealth().catch(() => ElMessage.warning('绑定已更新，重训可用性暂时无法刷新')),
  ])
}

async function bindSource() {
  const model = selectedId.value
  if (!canBindSource.value) return
  const table = tableName.value
  changingSource.value = true
  errorMessage.value = ''
  try {
    await mlopsApi.bindOnlineSource(model, {
      connection_id: connectionId.value,
      table_name: table,
      ...(bindTimeColumn.value.trim() ? { time_column: bindTimeColumn.value.trim() } : {}),
    })
    await refreshAfterBindingChange(model)
    ElMessage.success(`已绑定 ${table} 为 ${model} 的巡检源`)
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : '绑定巡检源失败'
  } finally {
    changingSource.value = false
  }
}

async function unbindSource() {
  const model = selectedId.value
  if (!model || !canUnbindSource.value) return
  changingSource.value = true
  errorMessage.value = ''
  try {
    await mlopsApi.unbindOnlineSource(model)
    await refreshAfterBindingChange(model)
    ElMessage.success(`已解除 ${model} 的巡检源绑定`)
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : '解除绑定失败'
  } finally {
    changingSource.value = false
  }
}

async function loadStatus() {
  const request = ++statusRequest
  try {
    const response = await mlopsApi.getStatus()
    if (request === statusRequest) status.value = response
  } catch (error) {
    if (request !== statusRequest) return
    status.value = null
    throw error
  }
}

async function refreshSchedule() {
  try {
    await loadStatus()
  } catch {
    ElMessage.warning('调度器状态暂时无法刷新')
  }
}

function selectModel(row: ModelHealthRow) {
  if (!row.模型) return
  modelVersion.value = row.模型
  void loadDrift()
}

function viewHistory(model: string, inspectionId: string) {
  modelVersion.value = model
  void loadDrift(inspectionId)
  void nextTick(() => reportHeader.value?.focus())
}

async function loadDrift(inspectionId = '') {
  const model = selectedId.value
  if (!model) return
  const request = ++reportRequest
  historyId.value = inspectionId
  querying.value = true
  errorMessage.value = ''
  driftReport.value = null
  try {
    const report = inspectionId
      ? await mlopsApi.getDriftReport(model, inspectionId)
      : await mlopsApi.getDriftReport(model)
    if (request !== reportRequest) return
    if (report.model_id && report.model_id !== model) throw new Error('报告模型与当前选择不一致，请重新查询')
    if (inspectionId && (report.inspection_id !== inspectionId || report.model_id !== model)) {
      throw new Error('巡检编号与所选记录不一致，请刷新日志后重试')
    }
    driftReport.value = report
  } catch (error) {
    if (request === reportRequest) errorMessage.value = error instanceof Error ? error.message : '查询漂移报告失败'
  } finally {
    if (request === reportRequest) querying.value = false
  }
}

async function loadHealth() {
  const request = ++healthRequest
  try {
    const response = await mlopsApi.getModelHealth()
    if (request === healthRequest) {
      healthRows.value = response.models
      healthUnavailable.value = false
    }
  } catch (error) {
    if (request !== healthRequest) return
    healthRows.value = []
    healthUnavailable.value = true
    throw error
  }
}

async function loadLogs(offset = 0) {
  const request = ++logRequest
  logsLoading.value = true
  try {
    const limit = logCount.value ?? 7
    const response = offset
      ? await mlopsApi.getLogs(limit, logModel.value || undefined, offset)
      : logModel.value ? await mlopsApi.getLogs(limit, logModel.value) : await mlopsApi.getLogs(limit)
    if (request !== logRequest) return
    logs.value = response.logs
    logOffset.value = offset
    hasMoreLogs.value = !!response.has_more
  } catch (error) {
    if (request === logRequest) {
      if (!offset) {
        logs.value = []
        logOffset.value = 0
        hasMoreLogs.value = false
      }
      ElMessage.error(error instanceof Error ? error.message : '巡检日志加载失败')
    }
  } finally {
    if (request === logRequest) logsLoading.value = false
  }
}

async function triggerRetrain() {
  if (!canRetrain.value) return
  const model = selectedId.value
  retraining.value = true
  errorMessage.value = ''
  try {
    const response = await mlopsApi.triggerRetrain(model, true)
    ElMessage.success(response.message ?? `${model} 重训任务已触发`)
    await refreshSchedule()
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : '触发重训失败'
  } finally {
    retraining.value = false
  }
}

async function runInspect() {
  if (inspecting.value || changingSource.value) return
  inspecting.value = true
  errorMessage.value = ''
  try {
    const requested = selectedId.value
    const days = inspectDays.value ?? 7
    const input = requested ? { model_id: requested, days } : { days }
    const response = await mlopsApi.runInspect(input)
    if (response.reports > 0) {
      ElMessage.success(`巡检 ${response.inspected} 个模型，产出 ${response.reports} 份报告`)
    }
    const skipped = response.results.filter((item) => item.status !== 'ok' || Object.keys(item.skipped_features ?? {}).length)
    if (skipped.length) {
      const detail = skipped.length <= 3 ? skipped.map((item) => `${item.model_id}：${item.message}`).join('；') : ''
      ElMessage.warning(detail && detail.length <= 180 ? detail : `${skipped.length} 个模型未完成全部评估，请查看巡检日志`)
    }
    if (!response.reports && !skipped.length) {
      ElMessage.info('暂无可巡检模型')
    }
    // 新结果替换巡检完成前发出的最新查询，保持历史报告只读。
    await Promise.all([
      !historyId.value && (!requested || requested === selectedId.value) && loadDrift(),
      loadHealth().catch(() => ElMessage.warning('巡检已完成，模型健康暂时无法刷新')),
      loadLogs(), refreshSchedule(),
    ])
  } catch (error) {
    errorMessage.value = error instanceof Error ? error.message : '巡检失败'
  } finally {
    inspecting.value = false
  }
}

function logTagType(value: string) {
  if (['重训', '建议重训', '严重漂移', '巡检失败'].includes(value)) return 'danger'
  if (value === '告警') return 'warning'
  return value === '正常' ? 'success' : 'info'
}

function jobTagType(value: string) {
  if (value === 'retrained') return 'success'
  if (['retrain_failed', 'interrupted'].includes(value)) return 'danger'
  if (['no_data', 'model_missing', 'unsupported'].includes(value)) return 'warning'
  return value === 'running' ? 'primary' : 'info'
}

onMounted(loadAll)
</script>

<style scoped>
.mlops-workspace {
  display: flex;
  flex-direction: column;
  gap: 18px;
  container-type: inline-size;
}

.mlops-heading,
.panel-title {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 14px;
}

.status-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
}

.status-item,
.panel {
  border: 1px solid #dbe3ef;
  border-radius: 8px;
  background: #ffffff;
  box-shadow: 0 14px 40px rgba(15, 23, 42, 0.06);
}

.status-item {
  padding: 16px;
}

.status-item span {
  display: block;
  color: #64748b;
  font-size: 12px;
}

.status-item strong {
  display: block;
  overflow-wrap: anywhere;
  margin-top: 5px;
  color: #0f172a;
  font-size: 20px;
}

.mlops-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(512px, 40%);
  gap: 18px;
}

.panel {
  min-width: 0;
  padding: 18px;
}

.panel-title {
  align-items: center;
  margin-bottom: 14px;
}

.panel-title h3 {
  flex-shrink: 0;
  margin: 0;
  color: #111827;
  font-size: 16px;
}

.panel-title span {
  color: #64748b;
  font-size: 12px;
  overflow-wrap: anywhere;
}

.inline-form,
.inspection-options,
.log-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

.bind-form,
.threshold-form {
  margin-top: 10px;
  flex-wrap: wrap;
}

.inline-form > :deep(.el-button + .el-button) {
  margin-left: 0;
}

.bind-form > :deep(.el-select),
.bind-form > :deep(.el-input) {
  flex: 1 1 165px;
}

.log-actions :deep(.el-select) {
  width: 210px;
}

.log-actions :deep(.el-input-number) {
  width: 100px;
}

.log-id {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.log-pages {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 12px;
  color: #64748b;
  font-size: 12px;
}

.linked-reports {
  display: grid;
  justify-items: start;
  gap: 4px;
}

.linked-reports :deep(.el-button),
.log-pages :deep(.el-button) {
  margin: 0;
}

.inspection-options,
.report-note {
  margin: 10px 0;
  color: #64748b;
  font-size: 12px;
  flex-wrap: wrap;
  overflow-wrap: anywhere;
}

.threshold-label {
  color: #64748b;
  font-size: 12px;
}

.model-link {
  display: block;
  width: 100%;
  padding: 0;
  border: 0;
  background: none;
  color: var(--el-color-primary);
  text-align: left;
  font: inherit;
  cursor: pointer;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.metric-value {
  display: block;
}

.metric-name {
  display: block;
  color: #64748b;
  font-size: 11px;
  line-height: 1.4;
}

.report-header {
  display: grid;
  gap: 5px;
  margin-top: 14px;
  border-left: 3px solid #94a3b8;
  padding: 10px 12px;
  background: #f8fafc;
  color: #475569;
  font-size: 12px;
  line-height: 1.6;
  overflow-wrap: anywhere;
  scroll-margin-top: 56px;
}

.report-history {
  background: #eff6ff;
  border-left-color: var(--el-color-primary);
}

.report-heading {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
}

.report-heading strong {
  color: #0f172a;
  font-size: 14px;
}

.report-heading :deep(.el-button) {
  margin-left: auto;
}

.summary-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin: 14px 0;
}

.summary-grid span {
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 10px;
  color: #334155;
  background: #f8fafc;
}

@container (max-width: 1100px) {
  .mlops-grid {
    grid-template-columns: minmax(0, 1fr);
  }
}

@container (max-width: 810px) {
  .status-strip {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

@container (max-width: 630px) {
  .mlops-heading,
  .panel-title,
  .inline-form,
  .log-actions {
    flex-wrap: wrap;
  }

  .log-actions :deep(.el-select) {
    width: 100%;
  }

  .threshold-form :deep(.el-input-number) {
    width: 132px;
  }
}

@container (max-width: 400px) {
  .status-strip,
  .summary-grid {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
