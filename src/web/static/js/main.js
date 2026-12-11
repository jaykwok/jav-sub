// Application entrypoint: file queue, job submission, SSE sync, and online updater modal.

import { appendLogLine, byId, initInputPasteContextMenu, initLogControls, initThemeToggle, showToast } from './dom.js';
import { connectEventStream, requestJson } from './api.js';
import {
  applyJobEvent,
  applyJobsSnapshot,
  createJobsState,
  hasUnfinishedJobs,
  renderGpuBanner,
  renderJobsView,
} from './jobs.js';
import {
  initSettingsController,
  refreshModelRequirements,
  saveFormPreferences,
  syncModelUpdatePanel,
  syncSegmentedModeUi,
} from './settings.js';

const jobsState = createJobsState();
let pendingVideoPaths = [];
let latestUpdateStatus = null;
let latestModelUpdateStatus = null;
let appVersionText = '--';

function renderPendingQueue() {
  const box = byId('pending-files-box');
  const countEl = byId('pending-files-count');
  const listEl = byId('pending-files-list');
  const btnSubmit = byId('btn-submit');

  btnSubmit.disabled = pendingVideoPaths.length === 0;
  btnSubmit.textContent = pendingVideoPaths.length > 0 ? `开始任务 (${pendingVideoPaths.length})` : '开始任务';

  if (pendingVideoPaths.length === 0) {
    box.hidden = true;
    listEl.textContent = '';
    return;
  }
  box.hidden = false;
  countEl.textContent = `待提交 ${pendingVideoPaths.length} 个视频`;
  listEl.textContent = '';
  pendingVideoPaths.forEach((p, idx) => {
    const li = document.createElement('li');
    li.className = 'pending-item';
    li.title = p;

    const parts = p.split(/[\\/]/).filter(Boolean);
    const name = parts.pop() || p;
    const parent = parts.pop() || '';

    const textWrap = document.createElement('span');
    textWrap.className = 'pending-name-wrap';
    const nameEl = document.createElement('span');
    nameEl.className = 'pending-name';
    nameEl.textContent = name;
    textWrap.appendChild(nameEl);
    if (parent) {
      const parentEl = document.createElement('span');
      parentEl.className = 'pending-parent';
      parentEl.textContent = parent;
      textWrap.appendChild(parentEl);
    }

    const rmBtn = document.createElement('button');
    rmBtn.type = 'button';
    rmBtn.className = 'pending-remove-btn';
    rmBtn.title = `移除 ${name}`;
    rmBtn.setAttribute('aria-label', `移除 ${name}`);
    rmBtn.textContent = '×';
    rmBtn.addEventListener('click', () => {
      pendingVideoPaths.splice(idx, 1);
      renderPendingQueue();
    });

    li.append(textWrap, rmBtn);
    listEl.appendChild(li);
  });
}

function addVideoPaths(paths) {
  if (!Array.isArray(paths) || !paths.length) return;
  const existing = new Set(pendingVideoPaths.map((p) => p.toLowerCase()));
  let added = 0;
  for (const raw of paths) {
    const cleaned = String(raw || '').trim();
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (!existing.has(key)) {
      existing.add(key);
      pendingVideoPaths.push(cleaned);
      added += 1;
    }
  }
  renderPendingQueue();
  if (added > 0) {
    showToast(`已添加 ${added} 个视频文件`, 'ok');
  }
}

async function fetchFullJobsSnapshot() {
  try {
    const { data, epoch, revision } = await requestJson('/api/jobs');
    const changed = applyJobsSnapshot(
      jobsState,
      data.jobs || [],
      epoch || data.epoch || 0,
      revision || data.revision || 0,
      Boolean(data.pausing)
    );
    if (changed) {
      renderJobsView(jobsState, fetchFullJobsSnapshot);
    }
  } catch {
    // Will retry on next SSE or background poll
  }
}

function initFilePickerAndSubmit(settingsCtrl) {
  const dropZone = byId('drop-zone');
  const btnFolder = byId('btn-add-folder');
  const btnBrowseOutDir = byId('btn-browse-output-dir');
  const btnClearPending = byId('btn-clear-pending');
  const btnSubmit = byId('btn-submit');
  const modeSel = byId('r-mode');
  const outDirInput = byId('f-output-dir');
  let picking = false;

  const setPicking = (busy) => {
    picking = busy;
    dropZone.classList.toggle('picking', busy);
    dropZone.setAttribute('aria-busy', busy ? 'true' : 'false');
    btnFolder.disabled = busy;
    if (btnBrowseOutDir) btnBrowseOutDir.disabled = busy;
  };

  window.__javSubHandleNativeDrop = async (rawPaths) => {
    dropZone.classList.remove('dragover');
    if (!Array.isArray(rawPaths) || !rawPaths.length) return;
    try {
      const { data } = await requestJson('/api/resolve-dropped', {
        method: 'POST',
        body: { paths: rawPaths },
      });
      if (!(data.paths || []).length) {
        showToast('拖入的内容中没有支持的视频文件', 'info');
      } else {
        addVideoPaths(data.paths);
      }
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  dropZone.addEventListener('click', async () => {
    if (picking) return;
    setPicking(true);
    try {
      const { data } = await requestJson('/api/pick-files', { method: 'POST' });
      addVideoPaths(data.paths || []);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      setPicking(false);
    }
  });

  dropZone.addEventListener('dragover', (ev) => {
    ev.preventDefault();
    dropZone.classList.add('dragover');
  });
  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });
  dropZone.addEventListener('drop', (ev) => {
    ev.preventDefault();
    dropZone.classList.remove('dragover');
    if (window.pywebview) {
      // Desktop WebView2 handles file/folder paths via pywebview DOM drop hook.
      return;
    }
    const files = Array.from(ev.dataTransfer?.files || []);
    const paths = files.map((f) => f.path || '').filter(Boolean);
    if (!paths.length) {
      showToast('浏览器环境无法直接读取拖入文件的本机路径，请点击选择文件', 'warn');
      return;
    }
    addVideoPaths(paths);
  });

  if (btnBrowseOutDir) {
    btnBrowseOutDir.addEventListener('click', async () => {
      if (picking) return;
      setPicking(true);
      try {
        const { data } = await requestJson('/api/pick-output-dir', { method: 'POST' });
        if (data && data.path) {
          outDirInput.value = data.path;
          saveFormPreferences();
        }
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        setPicking(false);
      }
    });
  }

  btnFolder.addEventListener('click', async () => {
    if (picking) return;
    setPicking(true);
    try {
      const { data } = await requestJson('/api/pick-folder', { method: 'POST' });
      if (!(data.paths || []).length) {
        showToast('未在所选文件夹中找到支持的视频文件', 'info');
      } else {
        addVideoPaths(data.paths);
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      setPicking(false);
    }
  });

  btnClearPending.addEventListener('click', () => {
    pendingVideoPaths = [];
    renderPendingQueue();
  });

  const segEl = byId('mode-segmented');
  if (segEl) {
    segEl.addEventListener('click', (ev) => {
      const btn = ev.target.closest('.seg-btn');
      if (!btn || !btn.dataset.mode) return;
      modeSel.value = btn.dataset.mode;
      syncSegmentedModeUi(modeSel.value);
      modeSel.dispatchEvent(new Event('change', { bubbles: true }));
    });
  }
  modeSel.addEventListener('change', () => {
    syncSegmentedModeUi(modeSel.value);
    saveFormPreferences();
  });
  outDirInput.addEventListener('change', saveFormPreferences);

  btnSubmit.addEventListener('click', async () => {
    if (!pendingVideoPaths.length) return;
    btnSubmit.disabled = true;
    saveFormPreferences();
    try {
      await settingsCtrl.flushIfDirty();
      await requestJson('/api/jobs', {
        method: 'POST',
        body: {
          video_paths: pendingVideoPaths,
          mode: modeSel.value,
          output_dir: outDirInput.value.trim(),
          max_workers: settingsCtrl.getMaxWorkers(),
        },
      });
      pendingVideoPaths = [];
      renderPendingQueue();
      await fetchFullJobsSnapshot();
    } catch (err) {
      renderPendingQueue();
      showToast(err.message, 'error');
    }
  });

  const btnTogglePause = byId('btn-toggle-pause-all');
  if (btnTogglePause) {
    btnTogglePause.addEventListener('click', async () => {
      const isResume = btnTogglePause.dataset.action === 'resume';
      btnTogglePause.disabled = true;
      try {
        const { data } = await requestJson(isResume ? '/api/jobs/resume-all' : '/api/jobs/pause-all', { method: 'POST' });
        if (data && data.message) {
          showToast(data.message, 'warn', 5000);
        }
        await fetchFullJobsSnapshot();
      } catch (err) {
        btnTogglePause.disabled = false;
        showToast(err.message, 'error');
      }
    });
  }

  const btnClearDone = byId('btn-clear-done');
  btnClearDone.addEventListener('click', async () => {
    try {
      await requestJson('/api/jobs', { method: 'DELETE' });
      await fetchFullJobsSnapshot();
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
}

function renderVersionTrigger() {
  const trigger = byId('btn-update-trigger');
  if (!trigger) return;
  const curVer = (latestUpdateStatus && latestUpdateStatus.current_version) || appVersionText || '--';
  if (latestUpdateStatus && latestUpdateStatus.update_available && latestUpdateStatus.latest_version) {
    trigger.textContent = `v${curVer} · ↑ v${latestUpdateStatus.latest_version}`;
    trigger.classList.add('has-update');
    return;
  }
  if (latestModelUpdateStatus && latestModelUpdateStatus.show_sidebar_notice) {
    trigger.textContent = `v${curVer} · 模型可更新`;
    trigger.classList.add('has-update');
    return;
  }
  trigger.textContent = `v${curVer}`;
  trigger.classList.remove('has-update');
}

function renderErrorDetails(detailsId, textId, detailText) {
  const detailsEl = byId(detailsId);
  const textEl = byId(textId);
  if (!detailsEl || !textEl) return;
  const cleaned = String(detailText || '').trim();
  if (!cleaned) {
    detailsEl.hidden = true;
    detailsEl.open = false;
    textEl.textContent = '';
    return;
  }
  if (textEl.textContent !== cleaned) {
    detailsEl.open = false;
    textEl.textContent = cleaned;
  }
  detailsEl.hidden = false;
}

function renderUpdateStatus(status) {
  if (!status) return;
  latestUpdateStatus = status;
  const verInfo = byId('update-version-info');
  const statusText = byId('update-status-text');
  const progWrap = byId('update-progress-wrap');
  const progBar = byId('update-progress-bar');
  const notes = byId('update-notes');
  const autoCheck = byId('update-auto-check');
  const btnCheck = byId('btn-update-check');
  const btnOpen = byId('btn-update-open');
  const btnCancel = byId('btn-update-cancel');
  const btnStart = byId('btn-update-start');

  const curVer = status.current_version || appVersionText || '--';
  if (status.update_available && status.latest_version) {
    verInfo.textContent = `当前版本：v${curVer}  →  最新版本：v${status.latest_version}`;
  } else {
    verInfo.textContent = `当前版本：v${curVer}`;
  }
  renderVersionTrigger();

  statusText.textContent = status.message || '';
  renderErrorDetails('update-error-details', 'update-error-detail-text', status.error_detail);
  autoCheck.checked = Boolean(status.auto_check_enabled);

  const isDownloading = status.state === 'downloading';
  progWrap.hidden = !isDownloading;
  if (isDownloading) {
    progBar.style.width = `${Math.max(0, Math.min(100, Number(status.progress || 0)))}%`;
  }

  notes.hidden = !status.release_notes;
  notes.textContent = status.release_notes || '';

  btnOpen.hidden = !status.html_url;
  btnCancel.hidden = !isDownloading;
  btnStart.hidden = !status.update_available || isDownloading || Boolean(status.is_git_checkout);
  btnCheck.disabled = isDownloading || status.state === 'checking';
}

function renderModelUpdateStatus(status) {
  if (!status) return;
  const prevBusy = Boolean(
    latestModelUpdateStatus &&
      (latestModelUpdateStatus.state === 'downloading' || latestModelUpdateStatus.state === 'verifying')
  );
  latestModelUpdateStatus = status;

  const activeInfo = byId('model-update-active-info');
  const statusText = byId('model-update-status-text');
  const progWrap = byId('model-update-progress-wrap');
  const progBar = byId('model-update-progress-bar');
  const btnCheck = byId('btn-model-check');
  const btnStart = byId('btn-model-start');
  const btnCancel = byId('btn-model-cancel');

  const isBusy = status.state === 'downloading' || status.state === 'verifying';
  if (activeInfo) {
    activeInfo.textContent = status.active_summary || '当前：本地权重';
  }
  if (statusText) {
    statusText.textContent = status.message || '尚未检查更新';
  }
  renderErrorDetails('model-update-error-details', 'model-update-error-detail-text', status.error_detail);
  if (progWrap && progBar) {
    progWrap.hidden = !isBusy;
    if (isBusy) {
      progBar.style.width = `${Math.max(0, Math.min(100, Number(status.progress || 0)))}%`;
    }
  }
  if (btnCheck) {
    btnCheck.disabled = isBusy || status.state === 'checking' || Boolean(status.is_custom);
  }
  if (btnCancel) {
    btnCancel.hidden = status.state !== 'downloading';
  }
  if (btnStart) {
    btnStart.hidden = isBusy || !status.can_update || Boolean(status.is_custom);
  }

  syncModelUpdatePanel(status);
  renderVersionTrigger();

  if (prevBusy && status.state === 'up_to_date') {
    showToast(status.message || '语音识别模型已更新，下次任务自动生效', 'ok');
    refreshModelRequirements(false);
  } else if (prevBusy && status.state === 'error' && status.message) {
    showToast(status.message, 'error');
  }
}

function initUpdateModal() {
  const modal = byId('update-modal');
  const trigger = byId('btn-update-trigger');
  const btnClose = byId('btn-update-close');
  const btnCheck = byId('btn-update-check');
  const btnOpen = byId('btn-update-open');
  const btnCancel = byId('btn-update-cancel');
  const btnStart = byId('btn-update-start');
  const autoCheck = byId('update-auto-check');

  const btnModelCheck = byId('btn-model-check');
  const btnModelStart = byId('btn-model-start');
  const btnModelCancel = byId('btn-model-cancel');
  const btnSidebarModelUpdate = byId('btn-sidebar-model-update');
  const btnSidebarModelCancel = byId('btn-sidebar-model-cancel');
  const btnSidebarModelDismiss = byId('btn-sidebar-model-dismiss');

  async function triggerModelUpdateStart() {
    try {
      const { data } = await requestJson('/api/model-update/start', { method: 'POST' });
      renderModelUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  async function triggerModelUpdateCancel() {
    try {
      const { data } = await requestJson('/api/model-update/cancel', { method: 'POST' });
      renderModelUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    }
  }

  trigger.addEventListener('click', async () => {
    modal.hidden = false;
    const blockedHint = byId('update-blocked-hint');
    if (blockedHint) blockedHint.hidden = !hasUnfinishedJobs(jobsState);
    try {
      const [{ data: appData }, { data: modelData }] = await Promise.all([
        requestJson('/api/update/status', { noCoalesce: true }),
        requestJson('/api/model-update/status', { noCoalesce: true }),
      ]);
      renderUpdateStatus(appData);
      renderModelUpdateStatus(modelData);
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  btnClose.addEventListener('click', () => {
    modal.hidden = true;
  });
  modal.addEventListener('click', (ev) => {
    if (ev.target === modal) modal.hidden = true;
  });

  btnCheck.addEventListener('click', async () => {
    try {
      const { data } = await requestJson('/api/update/check', { method: 'POST' });
      renderUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  btnOpen.addEventListener('click', () => {
    if (latestUpdateStatus?.html_url) {
      window.open(latestUpdateStatus.html_url, '_blank', 'noopener');
    }
  });

  btnStart.addEventListener('click', async () => {
    try {
      const { data } = await requestJson('/api/update/start', { method: 'POST' });
      renderUpdateStatus(data);
      appendLogLine('已开始下载新版本安装包...', 'info');
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  btnCancel.addEventListener('click', async () => {
    try {
      const { data } = await requestJson('/api/update/cancel', { method: 'POST' });
      renderUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  autoCheck.addEventListener('change', async () => {
    try {
      const { data } = await requestJson('/api/update/auto-check', {
        method: 'POST',
        body: { enabled: autoCheck.checked },
      });
      renderUpdateStatus(data);
    } catch (err) {
      autoCheck.checked = !autoCheck.checked;
      showToast(err.message, 'error');
    }
  });

  btnModelCheck.addEventListener('click', async () => {
    try {
      const { data } = await requestJson('/api/model-update/check', { method: 'POST' });
      renderModelUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  btnModelStart.addEventListener('click', triggerModelUpdateStart);
  btnModelCancel.addEventListener('click', triggerModelUpdateCancel);
  btnSidebarModelUpdate.addEventListener('click', triggerModelUpdateStart);
  btnSidebarModelCancel.addEventListener('click', triggerModelUpdateCancel);
  btnSidebarModelDismiss.addEventListener('click', async () => {
    try {
      const { data } = await requestJson('/api/model-update/dismiss', { method: 'POST' });
      renderModelUpdateStatus(data);
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
}

async function bootstrapApp() {
  initThemeToggle();
  initLogControls();
  initInputPasteContextMenu();
  initUpdateModal();

  const settingsCtrl = initSettingsController();
  initFilePickerAndSubmit(settingsCtrl);

  try {
    const { data: cfg } = await requestJson('/api/config');
    appVersionText = cfg.version || '--';
    renderVersionTrigger();
    for (const item of cfg.recent_logs || []) {
      if (item.message) appendLogLine(item.message, item.level || 'info');
    }
  } catch (err) {
    appendLogLine(`读取初始配置失败: ${err.message}`, 'stage-error');
  }

  await settingsCtrl.loadInitial();
  await fetchFullJobsSnapshot();

  const connDot = byId('conn-dot');
  connectEventStream({
    onConnectionChange(connected) {
      connDot.className = `conn-indicator ${connected ? 'connected' : 'disconnected'}`;
      connDot.title = connected ? '实时事件流已连接' : '实时事件流重连中...';
    },
    onEvent(ev) {
      if (ev.kind === 'init') {
        applyJobsSnapshot(jobsState, ev.jobs || [], ev.epoch || 0, ev.revision || 0, Boolean(ev.pausing));
        renderJobsView(jobsState, fetchFullJobsSnapshot);
        renderGpuBanner(ev.gpu, fetchFullJobsSnapshot);
        if (ev.update) renderUpdateStatus(ev.update);
        if (ev.model_update) renderModelUpdateStatus(ev.model_update);
        return;
      }
      if (ev.kind === 'log' && ev.message) {
        appendLogLine(ev.message, ev.level || 'info');
        return;
      }
      if (ev.kind === 'gpu') {
        renderGpuBanner(ev.gpu, fetchFullJobsSnapshot);
        return;
      }
      if (ev.kind === 'update' && ev.update) {
        renderUpdateStatus(ev.update);
        return;
      }
      if (ev.kind === 'model_update' && ev.model_update) {
        renderModelUpdateStatus(ev.model_update);
        return;
      }
      if (ev.kind === 'job') {
        const outcome = applyJobEvent(jobsState, ev);
        if (outcome === 'updated') {
          renderJobsView(jobsState, fetchFullJobsSnapshot);
        } else if (outcome === 'resync') {
          fetchFullJobsSnapshot();
        }
      }
    },
  });

  // Low-frequency fallback sync (15s) keeps multiple tabs aligned even when idle.
  window.setInterval(fetchFullJobsSnapshot, 15000);
}

bootstrapApp();
