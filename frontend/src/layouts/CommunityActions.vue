<template>
  <div class="community-actions" role="group" aria-label="赞助与合作">
    <button type="button" aria-haspopup="dialog" aria-controls="community-dialog" @click="openPanel('sponsor')">
      <Heart :size="17" aria-hidden="true" />
      赞助
    </button>
    <button type="button" aria-haspopup="dialog" aria-controls="community-dialog" @click="openPanel('collaboration')">
      <Handshake :size="17" aria-hidden="true" />
      合作
    </button>
  </div>

  <dialog
    id="community-dialog"
    ref="dialog"
    class="community-dialog"
    aria-labelledby="community-dialog-title"
    @click.self="dialog?.close()"
  >
    <div v-if="activePanel" class="dialog-content">
      <header class="dialog-header">
        <h2 id="community-dialog-title">{{ activePanel.title }}</h2>
        <button type="button" class="dialog-close" aria-label="关闭弹窗" autofocus @click="dialog?.close()">
          <X :size="20" aria-hidden="true" />
        </button>
      </header>

      <div class="qr-grid">
        <figure v-for="code in activePanel.codes" :key="code.image" class="qr-card">
          <figcaption>
            <strong>{{ code.label }}</strong>
            <span>{{ code.hint }}</span>
          </figcaption>
          <img :src="code.image" :alt="`${code.label}二维码`" />
        </figure>
      </div>
    </div>
  </dialog>
</template>

<script setup lang="ts">
import { Handshake, Heart, X } from 'lucide-vue-next'
import { nextTick, ref } from 'vue'

import alipayPayment from '@/assets/community/alipay-payment.jpg'
import qqGroup from '@/assets/community/qq-group.png'
import wechatContact from '@/assets/community/wechat-contact.jpg'
import wechatPayment from '@/assets/community/wechat-payment.jpg'

const panels = {
  sponsor: {
    title: '赞助项目',
    codes: [
      { label: '微信收款', hint: '用微信扫一扫付款', image: wechatPayment },
      { label: '支付宝收款', hint: '用支付宝扫一扫付款', image: alipayPayment },
    ],
  },
  collaboration: {
    title: '合作交流',
    codes: [
      { label: '作者微信', hint: '用微信扫一扫添加作者', image: wechatContact },
      { label: '作者 QQ 群', hint: '用 QQ 扫一扫加入群聊', image: qqGroup },
    ],
  },
}

type PanelName = keyof typeof panels

const dialog = ref<HTMLDialogElement | null>(null)
const activePanel = ref<(typeof panels)[PanelName]>()

async function openPanel(name: PanelName) {
  activePanel.value = panels[name]
  await nextTick()
  dialog.value?.showModal()
}
</script>

<style scoped>
.community-actions {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  flex-shrink: 0;
  padding-top: 12px;
  border-top: 1px solid var(--workbench-border);
}

.community-actions button {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  min-height: 40px;
  border: 1px solid var(--workbench-border);
  border-radius: 10px;
  background: rgba(255, 255, 255, 0.85);
  color: #31456c;
  font: inherit;
  font-size: 0.9rem;
  font-weight: 600;
  cursor: pointer;
}

.community-actions button:hover,
.dialog-close:hover {
  background: #e8f1ff;
  color: #0753e8;
}

.community-actions button:focus-visible,
.dialog-close:focus-visible {
  outline: 2px solid #0753e8;
  outline-offset: 2px;
}

.community-dialog {
  width: min(562px, calc(100% - 32px));
  max-height: calc(100% - 32px);
  padding: 0;
  border: 1px solid var(--workbench-border);
  border-radius: var(--workbench-radius);
  background: #f8fbff;
  color: var(--workbench-ink);
  box-shadow: 0 20px 64px rgba(8, 20, 59, 0.26);
  overscroll-behavior: contain;
}

.community-dialog::backdrop {
  background: rgba(8, 20, 59, 0.48);
}

.dialog-content {
  padding: 20px;
}

.dialog-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 16px;
}

.dialog-header h2 {
  margin: 0;
  font-size: 1.35rem;
  line-height: 1.3;
}

.dialog-close {
  display: grid;
  place-items: center;
  width: 36px;
  height: 36px;
  padding: 0;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: var(--workbench-muted);
  cursor: pointer;
}

.qr-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr));
  gap: 12px;
}

.qr-card {
  display: grid;
  justify-items: center;
  align-content: start;
  gap: 8px;
  margin: 0;
  padding: 12px;
  border: 1px solid #dbe8fa;
  border-radius: 12px;
  background: #fff;
  text-align: center;
}

.qr-card figcaption {
  display: grid;
  gap: 2px;
}

.qr-card figcaption span {
  color: var(--workbench-muted);
  font-size: 0.83rem;
}

.qr-card img {
  display: block;
  width: min(100%, 232px);
  aspect-ratio: 1;
  object-fit: contain;
}
</style>
