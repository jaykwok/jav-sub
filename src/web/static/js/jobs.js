// Monotonic epoch/revision job state reducer, card renderer, and GPU alert banner.

import { byId, showToast } from './dom.js';
import { requestJson } from './api.js';

export function createJobsState() {
  return {
    epoch: 0,
    revision: 0,
    pausing: false,
    byId: new Map(),
    tombstones: new Map(),
  };
}

export function applyJobsSnapshot(state, jobs, epoch, revision, pausing) {
  if (epoch > 0 && state.epoch > 0 && epoch < state.epoch) {
    return false;
  }
  const hasPausing = pausing !== undefined;
  if (epoch > state.epoch) {
    state.epoch = epoch;
    state.revision = revision;
    if (hasPausing) state.pausing = Boolean(pausing);
    state.byId.clear();
    state.tombstones.clear();
    for (const job of jobs || []) {
      state.byId.set(job.id, job);
    }
    return true;
  }
  if (revision < state.revision) {
    return false;
  }
  state.revision = revision;
  if (hasPausing) state.pausing = Boolean(pausing);
  const nextIds = new Set();
  for (const job of jobs || []) {
    nextIds.add(job.id);
    const prev = state.byId.get(job.id);
    if (!prev || Number(job.revision || 0) >= Number(prev.revision || 0)) {
      state.byId.set(job.id, job);
    }
  }
  for (const existingId of Array.from(state.byId.keys())) {
    if (!nextIds.has(existingId)) {
      state.byId.delete(existingId);
      state.tombstones.set(existingId, revision);
    }
  }
  return true;
}

export function applyJobEvent(state, ev) {
  const evEpoch = Number(ev.epoch || 0);
  const evRev = Number(ev.revision || 0);
  if (evEpoch > 0 && state.epoch > 0 && evEpoch < state.epoch) {
    return 'ignore';
  }
  if (evEpoch > state.epoch && state.epoch > 0) {
    return 'resync';
  }
  if (evEpoch > 0 && state.epoch === 0) {
    state.epoch = evEpoch;
  }

  if (ev.stage === 'cleared_finished' && Array.isArray(ev.deleted_ids)) {
    for (const id of ev.deleted_ids) {
      state.byId.delete(id);
      state.tombstones.set(id, evRev);
    }
    if (evRev > state.revision) state.revision = evRev;
    return 'updated';
  }

  const targetId = ev.job_id || (ev.job && ev.job.id) || '';
  if (ev.deleted && targetId) {
    state.byId.delete(targetId);
    state.tombstones.set(targetId, evRev);
    if (evRev > state.revision) state.revision = evRev;
    return 'updated';
  }

  const tombRev = (targetId && state.tombstones.get(targetId)) || 0;
  if (tombRev > 0 && evRev <= tombRev) {
    return 'ignore';
  }

  if (ev.job && ev.job.id) {
    const prev = state.byId.get(ev.job.id);
    if (!prev || Number(ev.job.revision || 0) >= Number(prev.revision || 0)) {
      state.byId.set(ev.job.id, ev.job);
      if (state.pausing && !Array.from(state.byId.values()).some((j) => j.status === 'running')) {
        state.pausing = false;
      }
      if (evRev > state.revision) state.revision = evRev;
      return 'updated';
    }
    return 'ignore';
  }

  if (ev.job_id && state.byId.has(ev.job_id)) {
    const prev = state.byId.get(ev.job_id);
    if (evRev > 0 && evRev < Number(prev.revision || 0)) {
      return 'ignore';
    }
    const next = { ...prev };
    if (ev.percent !== undefined && next.status !== 'cancelling') {
      next.progress = Math.max(Number(next.progress || 0), Number(ev.percent || 0));
    }
    if (ev.label && next.status !== 'cancelling') {
      next.stage_label = ev.label;
    }
    if (ev.stage && next.status !== 'cancelling') {
      next.stage = ev.stage;
    }
    if (evRev > 0) next.revision = evRev;
    state.byId.set(ev.job_id, next);
    if (evRev > state.revision) state.revision = evRev;
    return 'updated';
  }
  return 'resync';
}

const UNFINISHED_STATUSES = new Set(['queued', 'running', 'cancelling', 'paused']);
const PENDING_STATUSES = new Set(['queued', 'paused']);

const STATUS_TEXT = {
  queued: '待处理',
  running: '运行中',
  paused: '已暂停',
  cancelling: '停止中',
  done: '已完成',
  failed: '失败',
  cancelled: '已取消',
  export_failed: '导出失败',
};

function jobDisplayGroup(status) {
  if (status === 'running' || status === 'cancelling') return 0;
  if (PENDING_STATUSES.has(status)) return 1;
  return 2;
}

export function sortJobsForDisplay(jobs) {
  return Array.from(jobs || []).sort((a, b) => {
    const ga = jobDisplayGroup(a.status);
    const gb = jobDisplayGroup(b.status);
    if (ga !== gb) return ga - gb;
    if (ga === 1) {
      const oa = Number(a.queue_order || 0);
      const ob = Number(b.queue_order || 0);
      if (oa !== ob) return oa - ob;
      return Number(a.created_at || 0) - Number(b.created_at || 0);
    }
    return Number(b.updated_at || b.created_at || 0) - Number(a.updated_at || a.created_at || 0);
  });
}

export function computeJobsSummary(jobs) {
  const list = Array.from(jobs || []);
  let running = 0;
  let cancelling = 0;
  let queued = 0;
  let paused = 0;
  let runningJob = null;
  for (const job of list) {
    if (job.status === 'running') {
      running += 1;
      if (!runningJob) runningJob = job;
    } else if (job.status === 'cancelling') {
      cancelling += 1;
    } else if (job.status === 'queued') {
      queued += 1;
    } else if (job.status === 'paused') {
      paused += 1;
    }
  }
  const unfinished = running + cancelling + queued + paused;
  const finished = list.length - unfinished;
  const parts = [];
  if (running + cancelling > 0) parts.push(`${running + cancelling} 运行中`);
  if (queued > 0) parts.push(`${queued} 排队`);
  if (paused > 0) parts.push(`${paused} 已暂停`);
  parts.push(`共 ${list.length} 项`);

  let windowTitle = 'jav-sub';
  if (runningJob) {
    const pct = Math.round(Math.max(0, Math.min(100, Number(runningJob.progress || 0))));
    const currentIdx = Math.min(list.length, finished + 1);
    windowTitle = `(${pct}% · ${currentIdx}/${list.length}) jav-sub`;
  } else if (queued + cancelling > 0) {
    windowTitle = `(${queued + cancelling} 待处理) jav-sub`;
  } else if (paused > 0) {
    windowTitle = `(${paused} 已暂停) jav-sub`;
  }
  return { running, cancelling, queued, paused, unfinished, finished, text: parts.join(' · '), windowTitle };
}

export function hasUnfinishedJobs(state) {
  for (const job of state.byId.values()) {
    if (UNFINISHED_STATUSES.has(job.status)) return true;
  }
  return false;
}

let lastSyncedNativeTitle = '';

function formatDuration(sec) {
  if (sec === null || sec === undefined || Number.isNaN(Number(sec)) || Number(sec) < 0) {
    return '--';
  }
  const s = Number(sec);
  if (s < 60) return `${s.toFixed(1)}s`;
  const totalSec = Math.round(s);
  const mins = Math.floor(totalSec / 60);
  const remSec = totalSec % 60;
  if (mins < 60) return `${mins}m ${String(remSec).padStart(2, '0')}s`;
  const hrs = Math.floor(mins / 60);
  const remMin = mins % 60;
  return `${hrs}h ${String(remMin).padStart(2, '0')}m`;
}

function isSrtSourceJob(job) {
  return job.job_kind === 'srt' || String(job.video_path || '').toLowerCase().endsWith('.srt');
}

function formatJobMetaLabel(job) {
  const kindPrefix =
    job.job_kind === 'srt'
      ? 'SRT 翻译 · '
      : job.job_kind === 'retranslate'
        ? '重译 · '
        : '';
  if (job.mode === 'ja_only') return `${kindPrefix}仅日文`;
  const modeLabel = job.mode === 'bilingual' ? '双语' : (job.target_lang || '译文');
  const backendLabel = job.backend === 'openai' ? 'API' : '本地';
  return `${kindPrefix}${modeLabel} · ${backendLabel}`;
}

let activeJobMenuEl = null;
let activeJobMenuAnchor = null;
let jobMenuListenersBound = false;

export function closeJobMoreMenu() {
  if (activeJobMenuEl) {
    activeJobMenuEl.remove();
    activeJobMenuEl = null;
  }
  if (activeJobMenuAnchor) {
    activeJobMenuAnchor.setAttribute('aria-expanded', 'false');
    activeJobMenuAnchor = null;
  }
}

function ensureJobMenuGlobalListeners() {
  if (jobMenuListenersBound || typeof document === 'undefined') return;
  jobMenuListenersBound = true;
  document.addEventListener('click', (ev) => {
    if (!activeJobMenuEl) return;
    if (activeJobMenuEl.contains(ev.target)) return;
    if (activeJobMenuAnchor && activeJobMenuAnchor.contains(ev.target)) return;
    closeJobMoreMenu();
  });
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && activeJobMenuEl) {
      closeJobMoreMenu();
    }
  });
  if (typeof window !== 'undefined') {
    window.addEventListener('resize', closeJobMoreMenu);
    window.addEventListener('scroll', closeJobMoreMenu, true);
  }
}

function openJobMoreMenu(anchorBtn, job, handlers = {}) {
  ensureJobMenuGlobalListeners();
  if (activeJobMenuAnchor === anchorBtn && activeJobMenuEl) {
    closeJobMoreMenu();
    return;
  }
  closeJobMoreMenu();

  const menu = document.createElement('div');
  menu.className = 'job-more-menu';
  menu.setAttribute('role', 'menu');
  menu.dataset.jobId = job.id;

  const addHeader = (text) => {
    const h = document.createElement('div');
    h.className = 'job-more-header';
    h.textContent = text;
    menu.appendChild(h);
  };

  const addDivider = () => {
    const d = document.createElement('div');
    d.className = 'job-more-divider';
    menu.appendChild(d);
  };

  const addItem = ({ label, meta = '', disabled = false, action = '', onClick = null }) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'job-more-item';
    btn.setAttribute('role', 'menuitem');
    if (action) btn.dataset.menuAction = action;
    btn.disabled = Boolean(disabled);
    const left = document.createElement('span');
    left.textContent = label;
    btn.appendChild(left);
    if (meta) {
      const right = document.createElement('span');
      right.className = 'job-more-item-meta';
      right.textContent = meta;
      btn.appendChild(right);
    }
    if (!disabled && onClick) {
      btn.addEventListener('click', async () => {
        closeJobMoreMenu();
        await onClick();
      });
    }
    menu.appendChild(btn);
  };

  const targetLangLabel = job.target_lang || '简体中文';
  const runQuickExport = async (mode, labelText) => {
    try {
      const { data } = await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/reexport`, {
        method: 'POST',
        body: { mode, output_dir: '' },
      });
      showToast(`已导出${labelText} -> ${data.output_name || data.output_path}`, 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  const runRetranslate = async (mode = '') => {
    if (typeof handlers.onRetranslate === 'function') {
      await handlers.onRetranslate(job, mode);
      return;
    }
    try {
      await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/retranslate`, {
        method: 'POST',
        body: { mode },
      });
      showToast('已加入重新翻译队列（跳过语音识别）', 'ok');
      if (handlers.onRefreshNeeded) handlers.onRefreshNeeded();
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  if (!job.archive_available) {
    const empty = document.createElement('div');
    empty.className = 'job-more-empty';
    empty.textContent = '该任务内部归档已清理，无法重新导出或重新翻译。';
    menu.appendChild(empty);
  } else if (job.archive_has_translation) {
    addHeader('导出字幕（基于归档，秒级完成）');
    addItem({
      label: `${job.mode === 'zh' ? '✓ ' : ''}导出${targetLangLabel}`,
      meta: '.srt',
      action: 'export-zh',
      onClick: () => runQuickExport('zh', targetLangLabel),
    });
    addItem({
      label: `${job.mode === 'bilingual' ? '✓ ' : ''}导出双语字幕`,
      meta: '.srt',
      action: 'export-bilingual',
      onClick: () => runQuickExport('bilingual', '双语字幕'),
    });
    addItem({
      label: '导出日文字幕',
      meta: '.ja.srt',
      action: 'export-ja',
      onClick: () => runQuickExport('ja_only', '日文字幕'),
    });
    addItem({
      label: '另存到其他文件夹…',
      action: 'export-save-as',
      onClick: () => {
        if (typeof handlers.onOpenSaveAs === 'function') {
          handlers.onOpenSaveAs(job);
        }
      },
    });
    addDivider();
    addItem({
      label: '重新翻译（按当前翻译设置）',
      action: 'retranslate',
      onClick: () => runRetranslate(''),
    });
  } else {
    addHeader('导出字幕（基于归档，秒级完成）');
    addItem({
      label: '✓ 导出日文字幕',
      meta: '.ja.srt',
      action: 'export-ja',
      onClick: () => runQuickExport('ja_only', '日文字幕'),
    });
    addItem({
      label: '导出译文字幕（需先翻译）',
      disabled: true,
      action: 'export-zh-disabled',
    });
    addItem({
      label: '导出双语字幕（需先翻译）',
      disabled: true,
      action: 'export-bilingual-disabled',
    });
    addItem({
      label: '另存到其他文件夹…',
      action: 'export-save-as',
      onClick: () => {
        if (typeof handlers.onOpenSaveAs === 'function') {
          handlers.onOpenSaveAs(job);
        }
      },
    });
    addDivider();
    addItem({
      label: '翻译为译文字幕（跳过识别）',
      action: 'retranslate-zh',
      onClick: () => runRetranslate('zh'),
    });
    addItem({
      label: '翻译为双语字幕（跳过识别）',
      action: 'retranslate-bilingual',
      onClick: () => runRetranslate('bilingual'),
    });
  }

  document.body.appendChild(menu);
  const rect = anchorBtn.getBoundingClientRect();
  const menuRect = menu.getBoundingClientRect();
  const vw = window.innerWidth || 1024;
  const vh = window.innerHeight || 768;
  const left = Math.max(8, Math.min(vw - menuRect.width - 8, rect.right - menuRect.width));
  const preferBelow = rect.bottom + 6 + menuRect.height <= vh - 8;
  const top = preferBelow ? rect.bottom + 6 : Math.max(8, rect.top - menuRect.height - 6);
  menu.style.left = `${Math.round(left)}px`;
  menu.style.top = `${Math.round(top)}px`;

  activeJobMenuEl = menu;
  activeJobMenuAnchor = anchorBtn;
  anchorBtn.setAttribute('aria-expanded', 'true');
}

function createJobCardSkeleton(jobId) {
  const card = document.createElement('div');
  card.className = 'job-card';
  card.dataset.jobId = jobId;

  const top = document.createElement('div');
  top.className = 'job-card-top';
  const titleWrap = document.createElement('div');
  titleWrap.className = 'job-title-wrap';
  const title = document.createElement('div');
  title.className = 'job-title';
  const metaTag = document.createElement('span');
  metaTag.className = 'job-meta-tag';
  titleWrap.append(title, metaTag);

  const pill = document.createElement('span');
  pill.className = 'status-pill';
  top.append(titleWrap, pill);

  const track = document.createElement('div');
  track.className = 'progress-track';
  const bar = document.createElement('div');
  bar.className = 'progress-bar';
  track.appendChild(bar);

  const bottom = document.createElement('div');
  bottom.className = 'job-card-bottom';
  const detail = document.createElement('div');
  detail.className = 'job-detail';
  const actions = document.createElement('div');
  actions.className = 'job-actions';
  bottom.append(detail, actions);

  card.append(top, track, bottom);
  card._refs = { title, metaTag, pill, bar, detail, actions };
  return card;
}

function populateJobActions(
  actionsEl,
  job,
  onRefreshNeeded,
  { isFirstPending = false, onOpenSaveAs = null, onRetranslate = null } = {}
) {
  actionsEl.textContent = '';

  if (job.status === 'done') {
    if (!isSrtSourceJob(job)) {
      const btnPlay = makeBtn('播放', 'btn-secondary', async () => {
        try {
          await requestJson('/api/open-video', { method: 'POST', body: { job_id: job.id } });
        } catch (err) {
          showToast(err.message, 'error');
        }
      });
      actionsEl.appendChild(btnPlay);
    }
    const btnFolder = makeBtn('打开文件夹', 'btn-secondary', async () => {
      try {
        await requestJson('/api/open-folder', { method: 'POST', body: { job_id: job.id } });
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    const btnMore = makeBtn('···', 'btn-secondary job-more-btn', (ev) => {
      ev.stopPropagation();
      openJobMoreMenu(btnMore, job, { onRefreshNeeded, onOpenSaveAs, onRetranslate });
    });
    btnMore.title = '重新导出或重新翻译';
    btnMore.setAttribute('aria-label', '更多操作');
    btnMore.setAttribute('aria-haspopup', 'menu');
    btnMore.setAttribute('aria-expanded', 'false');
    actionsEl.append(btnFolder, btnMore);
  }

  if (job.status === 'failed' || job.status === 'cancelled' || job.status === 'export_failed') {
    const retryLabel = job.status === 'export_failed' ? '重试导出' : '重试';
    const btnRetry = makeBtn(retryLabel, 'btn-secondary', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/retry`, { method: 'POST' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnRetry);
  }

  if (PENDING_STATUSES.has(job.status) && !isFirstPending) {
    const btnNext = makeBtn('下一个', 'btn-secondary', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/move-next`, { method: 'POST' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnNext);
  }

  if (job.status === 'queued' || job.status === 'running' || job.status === 'paused') {
    const btnCancel = makeBtn('取消', 'btn-danger-ghost', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnCancel);
  } else if (job.status !== 'cancelling') {
    const btnDel = makeBtn('删除', 'btn-ghost', async () => {
      try {
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' });
        if (onRefreshNeeded) onRefreshNeeded();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    actionsEl.appendChild(btnDel);
  }
}

export function renderJobsView(state, onRefreshNeeded, handlers = {}) {
  const listEl = byId('job-list');
  const emptyEl = byId('empty-state');
  const headerEl = byId('job-area-header');
  const summaryEl = byId('jobs-summary-text');
  if (!listEl || !emptyEl || !headerEl) return;

  const jobs = sortJobsForDisplay(state.byId.values());
  const summary = computeJobsSummary(jobs);

  emptyEl.hidden = jobs.length > 0;
  headerEl.hidden = jobs.length === 0;
  if (summaryEl) {
    summaryEl.textContent = summary.text;
  }

  const pauseBtn = byId('btn-toggle-pause-all');
  if (pauseBtn) {
    if (state.pausing) {
      pauseBtn.hidden = false;
      pauseBtn.disabled = true;
      pauseBtn.textContent = '正在暂停...';
      pauseBtn.className = 'btn btn-secondary btn-sm';
      pauseBtn.dataset.action = 'pause';
    } else if (summary.running > 0 || summary.queued > 0) {
      pauseBtn.hidden = false;
      pauseBtn.disabled = false;
      pauseBtn.textContent = '全部暂停';
      pauseBtn.className = 'btn btn-secondary btn-sm';
      pauseBtn.dataset.action = 'pause';
    } else if (summary.paused > 0) {
      pauseBtn.hidden = false;
      pauseBtn.disabled = false;
      pauseBtn.textContent = '全部开始';
      pauseBtn.className = 'btn btn-primary btn-sm';
      pauseBtn.dataset.action = 'resume';
    } else {
      pauseBtn.hidden = true;
    }
  }

  const blockedHint = byId('update-blocked-hint');
  if (blockedHint) {
    blockedHint.hidden = summary.unfinished === 0;
  }

  // Reflect active progress in window title (and native pywebview window title when available).
  if (typeof document !== 'undefined') {
    const nextTitle = summary.windowTitle;
    if (document.title !== nextTitle) {
      document.title = nextTitle;
    }
    if (
      lastSyncedNativeTitle !== nextTitle &&
      typeof window !== 'undefined' &&
      window.pywebview?.api?.set_title
    ) {
      try {
        const res = window.pywebview.api.set_title(nextTitle);
        lastSyncedNativeTitle = nextTitle;
        if (res && typeof res.catch === 'function') {
          res.catch(() => {
            if (lastSyncedNativeTitle === nextTitle) lastSyncedNativeTitle = '';
          });
        }
      } catch {
        // Non-blocking native title sync
      }
    }
  }

  // Index existing card DOM nodes by jobId for in-place patching (preserves progress transitions & clicks).
  const existingCards = new Map();
  for (const child of Array.from(listEl.children)) {
    const jid = child.dataset && child.dataset.jobId;
    if (jid) existingCards.set(jid, child);
  }
  const keepIds = new Set(jobs.map((j) => j.id));
  if (activeJobMenuEl && !keepIds.has(activeJobMenuEl.dataset.jobId)) {
    closeJobMoreMenu();
  }
  for (const [jid, node] of existingCards.entries()) {
    if (!keepIds.has(jid)) {
      node.remove();
      existingCards.delete(jid);
    }
  }

  const firstPending = jobs.find((j) => PENDING_STATUSES.has(j.status));
  const firstPendingId = firstPending ? firstPending.id : '';

  for (let i = 0; i < jobs.length; i += 1) {
    const job = jobs[i];
    let card = existingCards.get(job.id);
    if (!card || !card._refs) {
      card = createJobCardSkeleton(job.id);
      existingCards.set(job.id, card);
    }
    const { title, metaTag, pill, bar, detail, actions } = card._refs;

    title.title = job.video_path || job.video_name || '';
    title.textContent = job.video_name || job.id;
    metaTag.textContent = formatJobMetaLabel(job);

    pill.className = `status-pill ${job.status}`;
    pill.textContent = STATUS_TEXT[job.status] || job.status;

    const pct = job.status === 'done' ? 100 : Math.max(0, Math.min(100, Number(job.progress || 0)));
    const isIndeterminate = job.status === 'cancelling' || (job.status === 'running' && pct < 2);
    const barTone = job.status === 'done' ? 'done' : job.status === 'failed' ? 'failed' : '';
    bar.className = `progress-bar ${barTone}${isIndeterminate ? ' is-indeterminate' : ''}`.trim();
    bar.style.width = isIndeterminate ? '100%' : `${pct}%`;

    const isError = job.status === 'failed' || job.status === 'export_failed';
    detail.classList.toggle('error-text', isError);
    if (isError) {
      detail.textContent = job.error || '处理失败';
    } else if (job.status === 'done') {
      const cues = job.subtitle_cue_count !== null && job.subtitle_cue_count !== undefined ? ` · 共 ${job.subtitle_cue_count} 条字幕` : '';
      detail.textContent = `已完成${cues} · 耗时 ${formatDuration(job.duration_s)}`;
    } else if (job.status === 'cancelling') {
      detail.textContent = '正在安全停止当前阶段...';
    } else if (job.status === 'paused') {
      detail.textContent =
        pct > 0 ? `已暂停 · ${Math.round(pct)}% · 恢复后自动复用已完成缓存` : '已暂停 · 恢复后自动复用已完成缓存';
    } else if (job.status === 'running' && pct > 0) {
      const label = job.stage_label || STATUS_TEXT[job.status] || '';
      detail.textContent = `${label} · ${Math.round(pct)}%`;
    } else {
      detail.textContent = job.stage_label || STATUS_TEXT[job.status] || '';
    }

    const isFirstPending = job.id === firstPendingId;
    const srtSrc = isSrtSourceJob(job);
    const actionKey = `${job.status}:${isFirstPending ? '1' : '0'}:${job.mode || ''}:${job.target_lang || ''}:${job.archive_available ? '1' : '0'}:${job.archive_has_translation ? '1' : '0'}:${srtSrc ? '1' : '0'}`;
    if (card.dataset.renderedStatus !== actionKey) {
      populateJobActions(actions, job, onRefreshNeeded, {
        isFirstPending,
        onOpenSaveAs: handlers.onOpenSaveAs,
        onRetranslate: handlers.onRetranslate,
      });
      card.dataset.renderedStatus = actionKey;
    }

    const currentAtIdx = listEl.children[i];
    if (currentAtIdx !== card) {
      listEl.insertBefore(card, currentAtIdx || null);
    }
  }
}

function makeBtn(label, cls, onClick) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = `btn btn-sm ${cls}`;
  b.textContent = label;
  b.addEventListener('click', onClick);
  return b;
}

export function renderGpuBanner(gpuState, onUpdated) {
  const banner = byId('gpu-alert');
  if (!banner) return;
  if (!gpuState || (!gpuState.stuck && !gpuState.draining)) {
    banner.hidden = true;
    banner.textContent = '';
    return;
  }
  banner.hidden = false;
  banner.textContent = '';
  const msg = document.createElement('span');
  msg.textContent = gpuState.message || 'GPU 子进程正在等待释放';
  banner.appendChild(msg);

  if (gpuState.stuck) {
    const acts = document.createElement('div');
    acts.className = 'gpu-banner-actions';
    const btnCheck = makeBtn('重新检查', 'btn-secondary', async () => {
      try {
        const res = await requestJson('/api/gpu-state', { noCoalesce: true });
        renderGpuBanner(res.data, onUpdated);
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    const btnRetry = makeBtn('重试清理', 'btn-primary', async () => {
      try {
        const res = await requestJson('/api/gpu-cleanup/retry', { method: 'POST' });
        renderGpuBanner(res.data, onUpdated);
        if (onUpdated) onUpdated();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
    acts.append(btnCheck, btnRetry);
    banner.appendChild(acts);
  }
}
