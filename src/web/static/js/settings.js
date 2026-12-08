// Sidebar proxy settings, translation backend settings, model readiness, and local UI memory.

import { byId, createModelCombobox, showToast } from './dom.js';
import { requestJson } from './api.js';

const UI_MEMORY_KEY = 'jav_sub.ui_prefs.v2';

export function formatGlossaryForTextarea(raw) {
  const text = String(raw || '').trim();
  if (!text) return '';
  if (text.includes('\n')) return text;
  return text
    .split(/[,，;；]+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .join('\n');
}

export function syncSegmentedModeUi(modeValue) {
  const seg = byId('mode-segmented');
  if (!seg || typeof seg.querySelectorAll !== 'function') return;
  for (const btn of seg.querySelectorAll('.seg-btn')) {
    const active = btn.dataset.mode === modeValue;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
  }
}

export function syncSubtitleModeLabels(targetLang) {
  const modeSelect = byId('r-mode');
  if (!modeSelect) return;
  const lang = (targetLang || '简体中文').trim() || '简体中文';
  const optZh = modeSelect.querySelector('option[value="zh"]');
  const optBi = modeSelect.querySelector('option[value="bilingual"]');
  if (optZh) optZh.textContent = lang;
  if (optBi) optBi.textContent = `双语（日文 + ${lang}）`;
  const seg = byId('mode-segmented');
  if (seg && typeof seg.querySelector === 'function') {
    const segZh = seg.querySelector('[data-mode="zh"]');
    if (segZh) segZh.textContent = lang;
  }
}

export function loadFormPreferences() {
  try {
    const raw = localStorage.getItem(UI_MEMORY_KEY);
    if (!raw) return;
    const prefs = JSON.parse(raw);
    const modeEl = byId('r-mode');
    const outDirEl = byId('f-output-dir');
    if (modeEl && ['zh', 'bilingual', 'ja_only'].includes(prefs.mode)) {
      modeEl.value = prefs.mode;
      syncSegmentedModeUi(prefs.mode);
    }
    if (outDirEl && typeof prefs.outputDir === 'string') {
      outDirEl.value = prefs.outputDir;
    }
  } catch {
    // Ignore storage access errors
  }
}

export function saveFormPreferences() {
  try {
    const modeEl = byId('r-mode');
    const outDirEl = byId('f-output-dir');
    localStorage.setItem(
      UI_MEMORY_KEY,
      JSON.stringify({
        mode: modeEl ? modeEl.value : 'zh',
        outputDir: outDirEl ? outDirEl.value.trim() : '',
      })
    );
  } catch {
    // Ignore storage access errors
  }
}

let readinessHasWarnings = false;
let latestSidebarModelUpdate = null;

function updateReadinessPanelVisibility() {
  const panel = byId('panel-model-requirements');
  const badge = byId('model-update-badge');
  const box = byId('sidebar-model-update');
  const textEl = byId('sidebar-model-update-text');
  const progWrap = byId('sidebar-model-progress-wrap');
  const progBar = byId('sidebar-model-progress-bar');
  const btnUpdate = byId('btn-sidebar-model-update');
  const btnCancel = byId('btn-sidebar-model-cancel');
  const btnDismiss = byId('btn-sidebar-model-dismiss');
  if (!panel) return;

  const st = latestSidebarModelUpdate;
  const isBusy = Boolean(st && (st.state === 'downloading' || st.state === 'verifying'));
  const showModel = Boolean(st && (isBusy || st.show_sidebar_notice));

  if (badge) {
    badge.hidden = !showModel;
    badge.textContent = isBusy ? (st.state === 'verifying' ? '校验中' : '更新中') : '模型可更新';
  }
  if (box) {
    box.hidden = !showModel;
  }
  if (showModel && st) {
    if (textEl) {
      textEl.textContent = isBusy
        ? (st.message || '正在更新语音识别模型...')
        : (st.notice_summary || st.message || '语音识别模型有新版本可用，当前旧版仍可正常使用。');
    }
    if (progWrap && progBar) {
      progWrap.hidden = !isBusy;
      if (isBusy) {
        progBar.style.width = `${Math.max(0, Math.min(100, Number(st.progress || 0)))}%`;
      }
    }
    if (btnUpdate) btnUpdate.hidden = isBusy || !st.can_update;
    if (btnCancel) btnCancel.hidden = st.state !== 'downloading';
    if (btnDismiss) btnDismiss.hidden = isBusy;
  }

  panel.hidden = !readinessHasWarnings && !showModel;
}

export function syncModelUpdatePanel(modelUpdateState) {
  latestSidebarModelUpdate = modelUpdateState || null;
  updateReadinessPanelVisibility();
}

export async function refreshModelRequirements(probeCuda = false) {
  const panel = byId('panel-model-requirements');
  const notice = byId('model-requirements-notice');
  if (!panel || !notice) return;
  try {
    const { data } = await requestJson(`/api/model-requirements?probe_cuda=${probeCuda ? 'true' : 'false'}`);
    const missing = (data.items || []).filter((it) => !it.ready);
    const cudaWarn = (data.cuda && data.cuda.warning) || '';
    notice.textContent = '';
    if (cudaWarn) {
      const warnDiv = document.createElement('div');
      warnDiv.className = 'readiness-warn';
      warnDiv.textContent = cudaWarn;
      notice.appendChild(warnDiv);
    }
    if (missing.length) {
      const infoDiv = document.createElement('div');
      const labels = missing.map((m) => `${m.label} (${m.size_hint})`).join('、');
      infoDiv.textContent = data.auto_download
        ? `首次运行相应阶段时将自动下载：${labels}`
        : `缺少本地组件（已关闭自动下载）：${labels}`;
      notice.appendChild(infoDiv);
    }
    readinessHasWarnings = Boolean(missing.length || cudaWarn);
    if (data.asr_model_update) {
      latestSidebarModelUpdate = data.asr_model_update;
    }
    updateReadinessPanelVisibility();
  } catch {
    // Non-blocking readiness check
  }
}

export function initSettingsController() {
  const backendSel = byId('translation-backend');
  const openaiBox = byId('openai-backend-fields');
  const llamaBox = byId('llamacpp-backend-fields');
  const apiKeyInput = byId('api-key');
  const btnShowKey = byId('btn-show-key');
  const apiKeyPreview = byId('api-key-preview');
  const baseUrlInput = byId('api-base-url');
  const modelInput = byId('api-model');
  const modelList = byId('api-model-list');
  const modelPreview = byId('api-model-preview');
  const btnFetchModels = byId('btn-fetch-models');
  const effortSel = byId('api-reasoning-effort');
  const workersInput = byId('t-translation-max-workers');
  const targetLangSel = byId('api-target-lang');
  const glossaryInput = byId('api-glossary');
  const btnSave = byId('btn-save-translation');
  const translationSummaryTag = byId('translation-summary-tag');
  const modeSel = byId('r-mode');
  const filterVocCheckbox = byId('filter-vocalisations');

  const proxyEnabled = byId('proxy-enabled');
  const proxyProto = byId('proxy-protocol');
  const proxyHost = byId('proxy-host');
  const proxyPort = byId('proxy-port');
  const proxyTag = byId('proxy-status-tag');
  const btnProxyTest = byId('btn-proxy-test');
  const proxyResult = byId('proxy-test-result');

  const combobox = createModelCombobox(modelInput, modelList);
  let dirtyFields = new Set();
  let testingProxy = false;
  let savingFilterVoc = false;

  function syncBackendVisibility() {
    const isApi = backendSel.value === 'openai';
    openaiBox.hidden = !isApi;
    llamaBox.hidden = isApi;
    syncTranslationSummary();
  }

  function syncDirtyUi() {
    const hasDirty = dirtyFields.size > 0;
    btnSave.classList.toggle('btn-save-dirty', hasDirty);
    btnSave.textContent = hasDirty ? '保存翻译设置（未保存）' : '保存翻译设置';
  }

  function syncTranslationSummary() {
    if (!translationSummaryTag) return;
    const filterOn = Boolean(filterVocCheckbox && filterVocCheckbox.checked);
    if (modeSel && modeSel.value === 'ja_only') {
      translationSummaryTag.textContent = filterOn ? '仅日文 · 过滤' : '仅日文 · 已跳过';
      translationSummaryTag.dataset.on = filterOn ? 'on' : 'off';
      return;
    }
    const engineLabel = backendSel.value === 'openai' ? 'API' : '本地';
    const langMap = { '简体中文': '简中', '繁體中文': '繁中', English: 'EN' };
    const langShort = langMap[targetLangSel.value] || targetLangSel.value || '简中';
    translationSummaryTag.textContent = filterOn
      ? `${engineLabel} · ${langShort} · 过滤`
      : `${engineLabel} · ${langShort}`;
    translationSummaryTag.dataset.on = 'on';
  }

  function updateProxyUiState() {
    const on = Boolean(proxyEnabled.checked);
    const host = proxyHost.value.trim();
    const port = proxyPort.value.trim();
    const hasEndpoint = Boolean(host && port);
    proxyTag.dataset.on = on && hasEndpoint ? 'on' : 'off';
    proxyTag.textContent = on && hasEndpoint ? `${proxyProto.value} :${port}` : '未启用';
    proxyTag.title = on && hasEndpoint ? `${proxyProto.value}://${host}:${port}` : '未启用网络代理';
    proxyProto.disabled = testingProxy;
    proxyHost.disabled = testingProxy;
    proxyPort.disabled = testingProxy;
    proxyEnabled.disabled = testingProxy;
    btnProxyTest.disabled = testingProxy || !hasEndpoint;
  }

  function clearProxyTestFeedback() {
    proxyResult.textContent = '';
    proxyResult.className = 'test-feedback';
  }

  for (const el of [backendSel, apiKeyInput, baseUrlInput, modelInput, effortSel, workersInput, targetLangSel, glossaryInput]) {
    const markDirty = () => {
      dirtyFields.add(el.id);
      syncDirtyUi();
    };
    el.addEventListener('input', markDirty);
    el.addEventListener('change', markDirty);
  }

  backendSel.addEventListener('change', syncBackendVisibility);
  targetLangSel.addEventListener('change', () => {
    syncSubtitleModeLabels(targetLangSel.value);
    syncTranslationSummary();
  });
  if (modeSel) {
    modeSel.addEventListener('change', syncTranslationSummary);
  }

  filterVocCheckbox.addEventListener('change', async () => {
    const nextVal = Boolean(filterVocCheckbox.checked);
    savingFilterVoc = true;
    filterVocCheckbox.disabled = true;
    try {
      const { data } = await requestJson('/api/settings', {
        method: 'POST',
        body: { SUBTITLE_FILTER_VOCALISATIONS: nextVal },
      });
      filterVocCheckbox.checked = Boolean(data.filter_vocalisations);
      syncTranslationSummary();
      showToast(
        filterVocCheckbox.checked ? '已开启纯喘息 / 语气词过滤' : '已关闭纯喘息 / 语气词过滤',
        'ok'
      );
    } catch (err) {
      filterVocCheckbox.checked = !nextVal;
      syncTranslationSummary();
      showToast(err.message, 'error');
    } finally {
      savingFilterVoc = false;
      filterVocCheckbox.disabled = false;
    }
  });

  btnShowKey.addEventListener('click', () => {
    apiKeyInput.type = apiKeyInput.type === 'password' ? 'text' : 'password';
  });

  for (const el of [proxyProto, proxyHost, proxyPort]) {
    el.addEventListener('input', () => {
      clearProxyTestFeedback();
      updateProxyUiState();
    });
  }

  proxyEnabled.addEventListener('change', async () => {
    clearProxyTestFeedback();
    if (proxyEnabled.checked && (!proxyHost.value.trim() || !proxyPort.value.trim())) {
      proxyEnabled.checked = false;
      updateProxyUiState();
      showToast('请先填写代理主机与端口后再开启代理开关', 'warn');
      return;
    }
    try {
      const payload = proxyEnabled.checked
        ? {
            PROXY_ENABLED: true,
            PROXY_PROTOCOL: proxyProto.value,
            PROXY_HOST: proxyHost.value.trim(),
            PROXY_PORT: proxyPort.value.trim(),
          }
        : { PROXY_ENABLED: false };
      await requestJson('/api/settings', { method: 'POST', body: payload });
      updateProxyUiState();
      showToast(proxyEnabled.checked ? '网络代理已启用' : '网络代理已关闭', 'ok');
    } catch (err) {
      proxyEnabled.checked = !proxyEnabled.checked;
      updateProxyUiState();
      showToast(err.message, 'error');
    }
  });

  btnProxyTest.addEventListener('click', async () => {
    testingProxy = true;
    clearProxyTestFeedback();
    proxyResult.textContent = '正在测试...';
    updateProxyUiState();
    try {
      const { data } = await requestJson('/api/proxy/test', {
        method: 'POST',
        body: {
          protocol: proxyProto.value,
          host: proxyHost.value.trim(),
          port: proxyPort.value.trim(),
        },
      });
      proxyEnabled.checked = true;
      proxyResult.textContent = data.message;
      proxyResult.className = `test-feedback ${data.ok ? 'ok' : 'err'}`;
    } catch (err) {
      proxyResult.textContent = err.message;
      proxyResult.className = 'test-feedback err';
    } finally {
      testingProxy = false;
      updateProxyUiState();
    }
  });

  btnFetchModels.addEventListener('click', async () => {
    btnFetchModels.disabled = true;
    try {
      if (apiKeyInput.value.trim() || dirtyFields.has('api-base-url')) {
        await saveTranslationSettings(false);
      }
      const q = encodeURIComponent(baseUrlInput.value.trim());
      const { data } = await requestJson(`/api/models?base_url=${q}`, { noCoalesce: true });
      const models = data.models || [];
      combobox.setOptions(models);
      modelInput.disabled = false;
      modelInput.focus();
      showToast(`已获取 ${models.length} 个可用模型`, 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnFetchModels.disabled = false;
    }
  });

  async function saveTranslationSettings(notify = true) {
    const workers = Math.max(1, Math.min(64, Number(workersInput.value || 4)));
    const payload = {
      TRANSLATION_BACKEND: backendSel.value,
      OPENAI_COMPATIBILITY_BASE_URL: baseUrlInput.value.trim(),
      LLM_MODEL_NAME: modelInput.value.trim(),
      LLM_REASONING_EFFORT: effortSel.value,
      TRANSLATION_MAX_WORKERS: workers,
      TARGET_LANG: targetLangSel.value,
      TRANSLATION_GLOSSARY: glossaryInput.value.trim(),
    };
    if (apiKeyInput.value.trim()) {
      payload.API_KEY = apiKeyInput.value.trim();
    }
    const { data } = await requestJson('/api/settings', { method: 'POST', body: payload });
    dirtyFields.clear();
    syncDirtyUi();
    apiKeyInput.value = '';
    applyLoadedSettings(data);
    await refreshModelRequirements(false);
    if (notify) showToast('翻译设置已保存', 'ok');
  }

  btnSave.addEventListener('click', async () => {
    btnSave.disabled = true;
    try {
      await saveTranslationSettings(true);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnSave.disabled = false;
    }
  });

  function applyLoadedSettings(data) {
    if (!dirtyFields.has('translation-backend')) {
      backendSel.value = data.translation_backend || 'llamacpp';
      syncBackendVisibility();
    }
    apiKeyPreview.textContent = data.has_api_key ? `当前已保存密钥：${data.api_key_preview}` : '尚未保存密钥';
    if (!dirtyFields.has('api-base-url')) {
      baseUrlInput.value = data.base_url || 'https://openrouter.ai/api/v1';
    }
    if (!dirtyFields.has('api-model')) {
      modelInput.value = data.model || '';
      modelInput.disabled = !data.has_api_key && !data.model;
    }
    modelPreview.textContent = data.model ? `当前模型：${data.model}` : '';
    if (!dirtyFields.has('api-reasoning-effort')) {
      effortSel.value = data.reasoning_effort || 'low';
    }
    if (!dirtyFields.has('t-translation-max-workers')) {
      workersInput.value = String(data.max_workers || 4);
    }
    if (!dirtyFields.has('api-target-lang')) {
      targetLangSel.value = data.target_lang || '简体中文';
      syncSubtitleModeLabels(targetLangSel.value);
    }
    if (!dirtyFields.has('api-glossary')) {
      glossaryInput.value = formatGlossaryForTextarea(data.glossary || '');
    }

    if (!savingFilterVoc) {
      filterVocCheckbox.checked = Boolean(data.filter_vocalisations);
    }

    if (!testingProxy) {
      proxyProto.value = data.proxy_protocol || 'http';
      if (data.proxy_host) proxyHost.value = data.proxy_host;
      if (data.proxy_port) proxyPort.value = data.proxy_port;
      proxyEnabled.checked = Boolean(data.proxy_enabled);
      updateProxyUiState();
    }
    syncTranslationSummary();
    syncDirtyUi();
  }

  return {
    async loadInitial() {
      loadFormPreferences();
      const { data } = await requestJson('/api/settings');
      applyLoadedSettings(data);
      void refreshModelRequirements(true);
    },
    async flushIfDirty() {
      if (dirtyFields.size > 0) {
        await saveTranslationSettings(false);
      }
    },
    getMaxWorkers() {
      return Math.max(1, Math.min(64, Number(workersInput.value || 4)));
    },
  };
}
