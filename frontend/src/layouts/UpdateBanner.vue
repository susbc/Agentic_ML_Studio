<template>
  <div v-if="update" class="update-banner" role="status">
    <Megaphone class="update-banner-icon" :size="18" :stroke-width="1.8" aria-hidden="true" />
    <p class="update-banner-text">发现新版本 v{{ update.latest_version }}（当前 v{{ update.current_version }}）</p>
    <a class="update-banner-link" :href="update.url ?? undefined" target="_blank" rel="noopener noreferrer">下载更新</a>
    <button type="button" class="update-banner-close" aria-label="关闭更新提示" @click="dismiss">
      <X :size="16" :stroke-width="1.8" aria-hidden="true" />
    </button>
  </div>
</template>

<script setup lang="ts">
import { Megaphone, X } from 'lucide-vue-next'
import { onMounted, ref } from 'vue'

import { authorizedFetch } from '@/api/client'

/** GET /api/update 的响应形状（backend/api/update.py 钉死）。 */
interface UpdateStatus {
  update_available: boolean
  current_version: string
  latest_version: string | null
  url: string | null
  name: string | null
  published_at: string | null
}

const DISMISS_STORAGE_KEY = 'agentic_ml_studio_update_dismissed'

const update = ref<UpdateStatus | null>(null)

function readDismissedVersion(): string {
  try {
    return localStorage.getItem(DISMISS_STORAGE_KEY) ?? ''
  } catch {
    return '' // localStorage 不可用时视为未关闭过
  }
}

function dismiss(): void {
  const latest = update.value?.latest_version
  if (latest) {
    try {
      localStorage.setItem(DISMISS_STORAGE_KEY, latest)
    } catch {
      // localStorage 不可用时仅本次会话隐藏
    }
  }
  update.value = null
}

onMounted(async () => {
  try {
    const baseUrl = import.meta.env.VITE_API_BASE_URL ?? ''
    const response = await authorizedFetch(`${baseUrl}/api/update`)
    if (!response.ok) {
      return
    }
    const payload = (await response.json()) as UpdateStatus
    if (!payload.update_available || !payload.latest_version || !payload.url) {
      return
    }
    if (readDismissedVersion() === payload.latest_version) {
      return
    }
    update.value = payload
  } catch {
    // 更新检查失败（离线/超时/非 JSON）→ 横幅静默缺席，不影响应用使用
  }
})
</script>

<style scoped>
/* 顶部通栏：作为 AppShell 网格的首个子元素横跨两列，隐藏时（v-if）不占位。 */
.update-banner {
  grid-column: 1 / -1;
  z-index: 20;
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 22px;
  border-bottom: 1px solid var(--workbench-border, #c7ddff);
  background: linear-gradient(130deg, #f7fbff, #edf5ff);
  box-shadow: 0 9px 18px rgba(46, 111, 228, 0.07);
  color: #132450;
  font-size: 14px;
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
  background: #287dff;
  color: #fff;
  font-weight: 600;
  line-height: 1.4;
  transition: background 0.2s ease;
}

.update-banner-link:hover {
  background: #689fff;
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
