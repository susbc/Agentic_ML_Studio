<template>
  <span class="update-announcement" role="status">{{ announcement }}</span>
  <div v-if="update" class="update-banner">
    <Megaphone class="update-banner-icon" :size="18" :stroke-width="1.8" aria-hidden="true" />
    <p class="update-banner-text" aria-hidden="true">{{ announcement }}</p>
    <a
      class="update-banner-link"
      :href="update.downloadUrl"
      :title="update.assetName"
      target="_blank"
      rel="noopener noreferrer"
    >下载安装包</a>
    <a
      v-if="update.releaseUrl"
      class="update-banner-notes"
      :href="update.releaseUrl"
      target="_blank"
      rel="noopener noreferrer"
    >发布说明</a>
    <button type="button" class="update-banner-close" aria-label="关闭更新提示" @click="dismiss">
      <X :size="16" :stroke-width="1.8" aria-hidden="true" />
    </button>
  </div>
</template>

<script setup lang="ts">
import { Megaphone, X } from 'lucide-vue-next'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

import { authorizedFetch, normalizeApiBaseUrl } from '@/api/client'

interface UpdateStatus {
  update_available: boolean
  current_version: string
  latest_version: string | null
  url: string | null
  asset_name: string | null
  release_url: string | null
}

interface InstallerUpdate {
  currentVersion: string
  latestVersion: string
  assetName: string
  downloadUrl: string
  releaseUrl: string | null
}

const DISMISS_STORAGE_KEY = 'agentic_ml_studio_update_dismissed'
const STARTUP_CHECK_DELAY_MS = 8_000
const UPDATE_POLL_INTERVAL_MS = 60_000
const baseUrl = normalizeApiBaseUrl(import.meta.env.VITE_API_BASE_URL ?? '')

const update = ref<InstallerUpdate | null>(null)
const announcement = computed(() => update.value
  ? `发现新版本 v${update.value.latestVersion}（当前 v${update.value.currentVersion}）`
  : '')
const lifetime = new AbortController()
let dismissedVersion = ''
let nextDelay = STARTUP_CHECK_DELAY_MS
let pollTimer: number | undefined

function releaseLink(value: string | null | undefined, path: string): string | null {
  try {
    const url = new URL(value ?? '')
    return url.origin === 'https://github.com' && !url.username && !url.password && url.pathname.includes(path)
      ? url.href
      : null
  } catch {
    return null
  }
}

function readDismissedVersion(): string {
  try {
    return localStorage.getItem(DISMISS_STORAGE_KEY) ?? ''
  } catch {
    return '' // localStorage 不可用时视为未关闭过
  }
}

function dismiss(): void {
  const latest = update.value?.latestVersion
  if (latest) {
    dismissedVersion = latest
    try {
      localStorage.setItem(DISMISS_STORAGE_KEY, latest)
    } catch {
      // localStorage 不可用时仅本次会话隐藏
    }
  }
  update.value = null
}

async function readUpdate(): Promise<void> {
  try {
    const response = await authorizedFetch(`${baseUrl}/api/update`, {
      signal: lifetime.signal,
      cache: 'no-store',
    })
    if (!response.ok) {
      return
    }
    const payload = (await response.json()) as UpdateStatus | null
    if (lifetime.signal.aborted) {
      return
    }
    const downloadUrl = releaseLink(payload?.url, '/releases/download/')
    update.value = null
    if (payload?.update_available === true && payload.current_version && payload.latest_version &&
        payload.asset_name && downloadUrl && payload.latest_version !== dismissedVersion &&
        payload.latest_version !== readDismissedVersion()) {
      update.value = {
        currentVersion: payload.current_version,
        latestVersion: payload.latest_version,
        assetName: payload.asset_name,
        downloadUrl,
        releaseUrl: releaseLink(payload.release_url, '/releases/tag/'),
      }
    }
  } catch {
    // 临时离线时保留上一次从本机 API 确认的结果。
  } finally {
    if (!lifetime.signal.aborted) {
      pollTimer = window.setTimeout(() => void readUpdate(), nextDelay)
      nextDelay = UPDATE_POLL_INTERVAL_MS
    }
  }
}

onMounted(() => void readUpdate())
onBeforeUnmount(() => {
  lifetime.abort()
  window.clearTimeout(pollTimer)
})
</script>

<style scoped>
/* 顶部通栏：作为 AppShell 网格的首个子元素横跨两列，隐藏时（v-if）不占位。 */
.update-banner {
  grid-column: 1 / -1;
  z-index: 20;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
  padding: 10px 22px;
  border-bottom: 1px solid var(--workbench-border, #c7ddff);
  background: linear-gradient(130deg, #f7fbff, #edf5ff);
  box-shadow: 0 9px 18px rgba(46, 111, 228, 0.07);
  color: #132450;
  font-size: 14px;
}

.update-announcement {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

.update-banner-icon {
  flex: 0 0 auto;
  color: #287dff;
}

.update-banner-text {
  margin: 0;
  min-width: 0;
  overflow-wrap: anywhere;
}

.update-banner-link {
  flex: 0 0 auto;
  padding: 5px 14px;
  border-radius: 999px;
  background: #195fc9;
  color: #fff;
  font-weight: 600;
  line-height: 1.4;
  transition: background 0.2s ease;
}

.update-banner-link:hover {
  background: #174f9f;
}

.update-banner-notes {
  color: #174f9f;
  text-decoration: underline;
  text-underline-offset: 3px;
}

.update-banner a:focus-visible,
.update-banner button:focus-visible {
  outline: 2px solid #174f9f;
  outline-offset: 3px;
}

.update-banner-close {
  flex: 0 0 auto;
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: #51658e;
  cursor: pointer;
}

.update-banner-close:hover {
  background: rgba(40, 125, 255, 0.12);
  color: #132450;
}
</style>
