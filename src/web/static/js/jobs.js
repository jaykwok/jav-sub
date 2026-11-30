// Monotonic epoch/revision job state reducer, card renderer, and GPU alert banner.

import { byId, showToast } from './dom.js';
import { requestJson } from './api.js';

export function createJobsState() {
  return {
    epoch: 0,
    revision: 0,
    byId: new Map(),
    tombstones: new Map(),
  };
}

export function applyJobsSnapshot(state, jobs, epoch, revision) {
  if (epoch > 0 && state.epoch > 0 && epoch < state.epoch) {
    return false;
  }
  if (epoch > state.epoch) {
    state.epoch = epoch;
    state.revision = revision;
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

const STATUS_TEXT = {
  queued: '待处理',
  running: '运行中',
  cancelling: '停止中',
  done: '已完成',
  failed: '失败',
  cancelled: '已取消',
  export_failed: '导出失败',
};

export function renderJobsView(state, onRefreshNeeded) {
  const listEl = byId('job-list');
  const emptyEl = byId('empty-state');
  const headerEl = byId('job-area-header');
  const summaryEl = byId('jobs-summary-text');
  if (!listEl || !emptyEl || !headerEl) return;

  const jobs = Array.from(state.byId.values()).sort(
    (a, b) => Number(b.created_at || 0) - Number(a.created_at || 0)
  );

  emptyEl.hidden = jobs.length > 0;
  headerEl.hidden = jobs.length === 0;
  if (summaryEl) {
    const activeCount = jobs.filter((j) => ['queued', 'running', 'cancelling'].includes(j.status)).length;
    summaryEl.textContent = activeCount > 0 ? `${activeCount} 项进行中 · 共 ${jobs.length} 项` : `共 ${jobs.length} 项`;
  }

  listEl.textContent = '';
  for (const job of jobs) {
    const card = document.createElement('div');
    card.className = 'job-card';
    card.dataset.jobId = job.id;

    const top = document.createElement('div');
    top.className = 'job-card-top';
    const title = document.createElement('div');
    title.className = 'job-title';
    title.title = job.video_path || job.video_name;
    title.textContent = job.video_name || job.id;

    const pill = document.createElement('span');
    pill.className = `status-pill ${job.status}`;
    pill.textContent = STATUS_TEXT[job.status] || job.status;
    top.append(title, pill);

    const track = document.createElement('div');
    track.className = 'progress-track';
    const bar = document.createElement('div');
    bar.className = `progress-bar ${job.status === 'done' ? 'done' : job.status === 'failed' ? 'failed' : ''}`;
    const pct = job.status === 'done' ? 100 : Math.max(0, Math.min(100, Number(job.progress || 0)));
    bar.style.width = `${pct}%`;
    track.appendChild(bar);

    const bottom = document.createElement('div');
    bottom.className = 'job-card-bottom';
    const detail = document.createElement('div');
    detail.className = 'job-detail';
    if (job.status === 'failed' || job.status === 'export_failed') {
      detail.classList.add('error-text');
      detail.textContent = job.error || '处理失败';
    } else if (job.status === 'done') {
      const cues = job.subtitle_cue_count !== null && job.subtitle_cue_count !== undefined ? ` · 共 ${job.subtitle_cue_count} 条字幕` : '';
      detail.textContent = `已完成${cues}`;
    } else if (job.status === 'cancelling') {
      detail.textContent = '正在安全停止当前阶段...';
    } else {
      detail.textContent = job.stage_label || STATUS_TEXT[job.status] || '';
    }

    const actions = document.createElement('div');
    actions.className = 'job-actions';

    if (job.status === 'done') {
      const btnPlay = makeBtn('播放', 'btn-secondary', async () => {
        try {
          await requestJson('/api/open-video', { method: 'POST', body: { job_id: job.id } });
        } catch (err) {
          showToast(err.message, 'error');
        }
      });
      const btnFolder = makeBtn('打开文件夹', 'btn-secondary', async () => {
        try {
          await requestJson('/api/open-folder', { method: 'POST', body: { job_id: job.id } });
        } catch (err) {
          showToast(err.message, 'error');
        }
      });
      actions.append(btnPlay, btnFolder);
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
      actions.appendChild(btnRetry);
    }

    if (job.status === 'queued' || job.status === 'running') {
      const btnCancel = makeBtn('取消', 'btn-danger-ghost', async () => {
        try {
          await requestJson(`/api/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' });
          if (onRefreshNeeded) onRefreshNeeded();
        } catch (err) {
          showToast(err.message, 'error');
        }
      });
      actions.appendChild(btnCancel);
    } else if (job.status !== 'cancelling') {
      const btnDel = makeBtn('删除', 'btn-ghost', async () => {
        try {
          await requestJson(`/api/jobs/${encodeURIComponent(job.id)}`, { method: 'DELETE' });
          if (onRefreshNeeded) onRefreshNeeded();
        } catch (err) {
          showToast(err.message, 'error');
        }
      });
      actions.appendChild(btnDel);
    }

    bottom.append(detail, actions);
    card.append(top, track, bottom);
    listEl.appendChild(card);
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
