// Sidebar proxy settings, translation backend settings, model readiness, and local UI memory.

import { byId, createModelCombobox, showToast } from './dom.js';
import { requestJson } from './api.js';

const UI_MEMORY_KEY = 'jav_sub.ui_prefs.v2';

export const DEFAULT_TERM_MALE = '肉棒';
export const DEFAULT_TERM_FEMALE = '小穴';
export const SPICY_STYLE_PROMPT =
  '亲密对白直白撩人、色气且有情欲张力，多用地道成人字幕口语与自然语气词；日常剧情对话保持自然通顺。';

export function normalizeStyleText(raw) {
  const text = String(raw || '').replace(/\r\n?/g, '\n').trim();
  if (!text) return '';
  return text
    .split('\n')
    .map((ln) => ln.trim())
    .filter(Boolean)
    .join(' ');
}

export function resolveStylePreset(styleText) {
  const norm = normalizeStyleText(styleText);
  if (!norm) return 'default';
  if (norm === SPICY_STYLE_PROMPT) return 'spicy';
  return 'custom';
}

export function isChineseTargetLang(targetLang) {
  const norm = String(targetLang || '').trim().toLowerCase();
  return ['中文', 'chinese', '简体', '繁體', '繁体', 'zh'].some((tok) => norm.includes(tok));
}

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
  const stylePresetSel = byId('api-style-preset');
  const btnToggleStyleTune = byId('btn-toggle-style-tune');
  const styleTuneDot = byId('style-tune-dot');
  const tunePanel = byId('translation-tune-panel');
  const styleInput = byId('api-translation-style');
  const btnResetStyle = byId('btn-reset-style');
  const termsField = byId('translation-terms-field');
  const termMaleInput = byId('api-term-male');
  const termFemaleInput = byId('api-term-female');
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
  let tuneAutoOpened = false;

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

  function setTunePanelOpen(open) {
    tunePanel.hidden = !open;
    btnToggleStyleTune.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  function syncStyleUi() {
    const isZh = isChineseTargetLang(targetLangSel.value);
    termsField.hidden = !isZh;
    const normStyle = normalizeStyleText(styleInput.value);
    const male = termMaleInput.value.trim();
    const female = termFemaleInput.value.trim();
    const hasGlossary = Boolean(glossaryInput.value.trim());
    const termsCustomized = isZh && (male !== DEFAULT_TERM_MALE || female !== DEFAULT_TERM_FEMALE);
    const styleCustomized = resolveStylePreset(normStyle) === 'custom';
    btnResetStyle.hidden = !(normStyle !== '' || termsCustomized);
    styleTuneDot.hidden = !(styleCustomized || termsCustomized || hasGlossary);
  }

  const translationBindings = [
    { el: backendSel, key: 'TRANSLATION_BACKEND', load: (d) => d.translation_backend || 'llamacpp', read: (el) => el.value, afterLoad: syncBackendVisibility },
    { el: baseUrlInput, key: 'OPENAI_COMPATIBILITY_BASE_URL', load: (d) => d.base_url || 'https://openrouter.ai/api/v1' },
    { el: modelInput, key: 'LLM_MODEL_NAME', load: (d) => d.model || '', afterLoad: (d) => { modelInput.disabled = !d.has_api_key && !d.model; } },
    { el: effortSel, key: 'LLM_REASONING_EFFORT', load: (d) => d.reasoning_effort || 'low', read: (el) => el.value },
    { el: workersInput, key: 'TRANSLATION_MAX_WORKERS', load: (d) => String(d.max_workers || 4), read: (el) => Math.max(1, Math.min(64, Number(el.value || 4))) },
    { el: targetLangSel, key: 'TARGET_LANG', load: (d) => d.target_lang || '简体中文', read: (el) => el.value, afterLoad: () => syncSubtitleModeLabels(targetLangSel.value) },
    { el: styleInput, key: 'TRANSLATION_STYLE', load: (d) => d.translation_style ?? '', afterLoad: () => { stylePresetSel.value = resolveStylePreset(styleInput.value); }, styleField: true },
    { el: termMaleInput, key: 'TRANSLATION_TERM_MALE', load: (d) => d.term_male ?? DEFAULT_TERM_MALE, styleField: true },
    { el: termFemaleInput, key: 'TRANSLATION_TERM_FEMALE', load: (d) => d.term_female ?? DEFAULT_TERM_FEMALE, styleField: true },
    { el: glossaryInput, key: 'TRANSLATION_CUSTOM_GLOSSARY', load: (d) => formatGlossaryForTextarea(d.custom_glossary ?? ''), styleField: true },
  ];

  for (const b of [{ el: apiKeyInput }, ...translationBindings]) {
    const markDirty = () => {
      dirtyFields.add(b.el.id);
      syncDirtyUi();
      if (b.styleField) {
        if (b.el === styleInput) stylePresetSel.value = resolveStylePreset(styleInput.value);
        syncStyleUi();
      }
    };
    b.el.addEventListener('input', markDirty);
    b.el.addEventListener('change', markDirty);
  }

  stylePresetSel.addEventListener('change', () => {
    const choice = stylePresetSel.value;
    if (choice === 'custom') {
      if (tunePanel.hidden) {
        tuneAutoOpened = true;
        setTunePanelOpen(true);
      }
      styleInput.focus();
      syncStyleUi();
      return;
    }
    styleInput.value = choice === 'spicy' ? SPICY_STYLE_PROMPT : '';
    if (tuneAutoOpened) {
      tuneAutoOpened = false;
      setTunePanelOpen(false);
    }
    dirtyFields.add('api-translation-style');
    syncStyleUi();
    syncDirtyUi();
  });

  btnToggleStyleTune.addEventListener('click', () => {
    tuneAutoOpened = false;
    setTunePanelOpen(tunePanel.hidden);
  });

  btnResetStyle.addEventListener('click', () => {
    styleInput.value = '';
    stylePresetSel.value = 'default';
    dirtyFields.add('api-translation-style');
    if (isChineseTargetLang(targetLangSel.value)) {
      termMaleInput.value = DEFAULT_TERM_MALE;
      termFemaleInput.value = DEFAULT_TERM_FEMALE;
      dirtyFields.add('api-term-male');
      dirtyFields.add('api-term-female');
    }
    syncStyleUi();
    syncDirtyUi();
  });

  backendSel.addEventListener('change', syncBackendVisibility);
  targetLangSel.addEventListener('change', () => {
    syncSubtitleModeLabels(targetLangSel.value);
    syncTranslationSummary();
    syncStyleUi();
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
    const payload = {};
    for (const b of translationBindings) {
      payload[b.key] = b.read ? b.read(b.el) : b.el.value.trim();
    }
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
    for (const b of translationBindings) {
      if (!dirtyFields.has(b.el.id)) {
        b.el.value = b.load(data);
        if (b.afterLoad) b.afterLoad(data);
      }
    }
    apiKeyPreview.textContent = data.has_api_key ? `当前已保存密钥：${data.api_key_preview}` : '尚未保存密钥';
    modelPreview.textContent = data.model ? `当前模型：${data.model}` : '';
    syncStyleUi();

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
