// Application entrypoint: file queue, job submission, SSE sync, and online updater modal.

import { appendLogLine, byId, initInputPasteContextMenu, initLogControls, initThemeToggle, showToast } from './dom.js';
import { connectEventStream, requestJson } from './api.js';
import { applyJobEvent, applyJobsSnapshot, createJobsState, renderGpuBanner, renderJobsView } from './jobs.js';
import { initSettingsController, saveFormPreferences, syncSegmentedModeUi } from './settings.js';

const jobsState = createJobsState();
let pendingVideoPaths = [];
let latestUpdateStatus = null;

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
  for (const p of pendingVideoPaths) {
    const li = document.createElement('li');
    const name = p.split(/[\\/]/).pop() || p;
    li.textContent = name;
    li.title = p;
    listEl.appendChild(li);
  }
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
    const changed = applyJobsSnapshot(jobsState, data.jobs || [], epoch || data.epoch || 0, revision || data.revision || 0);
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
    const files = Array.from(ev.dataTransfer?.files || []);
    const paths = files.map((f) => f.path || '').filter(Boolean);
    if (!paths.length) {
      showToast('浏览器环境无法直接读取拖入文件的本机路径，请点击选择文件', 'warn');
      return;
    }
    addVideoPaths(paths);
  });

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

function renderUpdateStatus(status) {
  if (!status) return;
  latestUpdateStatus = status;
  const trigger = byId('btn-update-trigger');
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

  const curVer = status.current_version || '--';
  if (status.update_available && status.latest_version) {
    trigger.textContent = `v${curVer} · ↑ v${status.latest_version}`;
    trigger.classList.add('has-update');
    verInfo.textContent = `当前版本：v${curVer}  →  最新版本：v${status.latest_version}`;
  } else {
    trigger.textContent = `v${curVer}`;
    trigger.classList.remove('has-update');
    verInfo.textContent = `当前版本：v${curVer}`;
  }

  statusText.textContent = status.message || '';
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

function initUpdateModal() {
  const modal = byId('update-modal');
  const trigger = byId('btn-update-trigger');
  const btnClose = byId('btn-update-close');
  const btnCheck = byId('btn-update-check');
  const btnOpen = byId('btn-update-open');
  const btnCancel = byId('btn-update-cancel');
  const btnStart = byId('btn-update-start');
  const autoCheck = byId('update-auto-check');

  trigger.addEventListener('click', async () => {
    modal.hidden = false;
    try {
      const { data } = await requestJson('/api/update/status', { noCoalesce: true });
      renderUpdateStatus(data);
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
    byId('btn-update-trigger').textContent = `v${cfg.version || '--'}`;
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
        applyJobsSnapshot(jobsState, ev.jobs || [], ev.epoch || 0, ev.revision || 0);
        renderJobsView(jobsState, fetchFullJobsSnapshot);
        renderGpuBanner(ev.gpu, fetchFullJobsSnapshot);
        if (ev.update) renderUpdateStatus(ev.update);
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
