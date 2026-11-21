import { flushPromises, mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import UpdateBanner from './UpdateBanner.vue'

const DISMISS_KEY = 'agentic_ml_studio_update_dismissed'

/** Task 5 钉死的 GET /api/update 响应形状（后端并行开发，测试内 mock fetch）。 */
const availablePayload = {
  update_available: true,
  current_version: '3.0.0',
  latest_version: '3.1.0',
  url: 'https://release',
  name: 'v3.1.0',
  published_at: '2026-11-20T00:00:00Z',
}

const unavailablePayload = {
  update_available: false,
  current_version: '3.0.0',
  latest_version: null,
  url: null,
  name: null,
  published_at: null,
}

function stubUpdateFetch(payload: unknown) {
  const fetcher = vi.fn<typeof fetch>(async () => new Response(JSON.stringify(payload), { status: 200 }))
  vi.stubGlobal('fetch', fetcher)
  return fetcher
}

function mountBanner() {
  return mount(UpdateBanner)
}

describe('UpdateBanner', () => {
  beforeEach(() => {
    localStorage.clear()
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    localStorage.clear()
  })

  it('renders the new version banner with an exact copy and a blank-target download link', async () => {
    const fetcher = stubUpdateFetch(availablePayload)
    const wrapper = mountBanner()
    await flushPromises()

    expect(fetcher).toHaveBeenCalled()
    expect(String(fetcher.mock.calls[0]?.[0])).toContain('/api/update')
    expect(wrapper.text()).toContain('发现新版本 v3.1.0')
    expect(wrapper.text()).toContain('当前 v3.0.0')

    const link = wrapper.find('a.update-banner-link')
    expect(link.exists()).toBe(true)
    expect(link.attributes('href')).toBe('https://release')
    expect(link.attributes('target')).toBe('_blank')
    expect(link.text()).toBe('下载更新')
  })

  it('hides the banner on dismiss and persists the dismissed version to localStorage', async () => {
    stubUpdateFetch(availablePayload)
    const wrapper = mountBanner()
    await flushPromises()
    expect(wrapper.find('.update-banner').exists()).toBe(true)

    await wrapper.find('button[aria-label="关闭更新提示"]').trigger('click')

    expect(wrapper.find('.update-banner').exists()).toBe(false)
    expect(localStorage.getItem(DISMISS_KEY)).toBe('3.1.0')
  })

  it('stays hidden when the same latest version was dismissed before mount', async () => {
    localStorage.setItem(DISMISS_KEY, '3.1.0')
    stubUpdateFetch(availablePayload)
    const wrapper = mountBanner()
    await flushPromises()

    expect(wrapper.find('.update-banner').exists()).toBe(false)
    expect(wrapper.text()).not.toContain('发现新版本')
  })

  it('shows again when the dismissed version is older than the latest release', async () => {
    localStorage.setItem(DISMISS_KEY, '3.0.1')
    stubUpdateFetch(availablePayload)
    const wrapper = mountBanner()
    await flushPromises()

    expect(wrapper.find('.update-banner').exists()).toBe(true)
    expect(wrapper.text()).toContain('发现新版本 v3.1.0')
    expect(wrapper.text()).toContain('当前 v3.0.0')
  })

  it('renders an empty container without uncaught errors when the fetch rejects', async () => {
    const fetcher = vi.fn<typeof fetch>(async () => {
      throw new Error('network unreachable')
    })
    vi.stubGlobal('fetch', fetcher)
    const onError = vi.fn()
    window.addEventListener('error', onError)

    const wrapper = mountBanner()
    await flushPromises()

    expect(fetcher).toHaveBeenCalled()
    expect(wrapper.find('.update-banner').exists()).toBe(false)
    expect(wrapper.text()).toBe('')
    expect(onError).not.toHaveBeenCalled()
    window.removeEventListener('error', onError)
  })

  it('renders an empty container when update_available is false', async () => {
    stubUpdateFetch(unavailablePayload)
    const wrapper = mountBanner()
    await flushPromises()

    expect(wrapper.find('.update-banner').exists()).toBe(false)
    expect(wrapper.text()).toBe('')
  })
})
