// Node ESM reducer tests for monotonic epoch, revision, and tombstone handling in jobs.js.
import assert from 'node:assert/strict';

globalThis.document = {
  getElementById: () => null,
  addEventListener: () => {},
};

const {
  createJobsState,
  applyJobsSnapshot,
  applyJobEvent,
  sortJobsForDisplay,
  computeJobsSummary,
  hasUnfinishedJobs,
} = await import('../../../src/web/static/js/jobs.js');

const state = createJobsState();
assert.equal(
  applyJobsSnapshot(state, [{ id: 'j1', status: 'queued', revision: 1 }], 100, 1),
  true
);
assert.equal(state.byId.get('j1').status, 'queued');

// Stale epoch is ignored.
assert.equal(applyJobsSnapshot(state, [], 99, 50), false);
assert.equal(state.byId.has('j1'), true);

// Progress does not overwrite `cancelling` status.
applyJobEvent(state, {
  epoch: 100,
  revision: 2,
  job: { id: 'j1', status: 'cancelling', stage_label: '停止中...', progress: 30, revision: 2 },
});
applyJobEvent(state, {
  epoch: 100,
  revision: 3,
  job_id: 'j1',
  stage: 'translating',
  label: '字幕翻译 2/5',
  percent: 70,
});
assert.equal(state.byId.get('j1').status, 'cancelling');
assert.equal(state.byId.get('j1').progress, 30);

// Deletion creates tombstone; late out-of-order event cannot resurrect deleted job.
applyJobEvent(state, { epoch: 100, revision: 4, job_id: 'j1', deleted: true });
assert.equal(state.byId.has('j1'), false);
assert.equal(
  applyJobEvent(state, {
    epoch: 100,
    revision: 3,
    job: { id: 'j1', status: 'done', revision: 3 },
  }),
  'ignore'
);
assert.equal(state.byId.has('j1'), false);

// Newer server epoch resets snapshot cleanly.
assert.equal(
  applyJobsSnapshot(state, [{ id: 'j2', status: 'done', revision: 1 }], 200, 1),
  true
);
assert.equal(state.byId.has('j2'), true);

// Display grouping: running -> queued/paused by queue_order ASC -> finished by updated_at DESC.
const ordered = sortJobsForDisplay([
  { id: 'late-queued', status: 'queued', queue_order: 3, created_at: 999 },
  { id: 'done-old', status: 'done', queue_order: 1, updated_at: 10 },
  { id: 'run-now', status: 'running', queue_order: 2, progress: 75, updated_at: 20 },
  { id: 'next-queued', status: 'queued', queue_order: 1, created_at: 100 },
  { id: 'done-new', status: 'done', queue_order: 4, updated_at: 50 },
]);
assert.deepEqual(
  ordered.map((j) => j.id),
  ['run-now', 'next-queued', 'late-queued', 'done-new', 'done-old']
);

// Summary pill & window title show current index (finished + 1 / total), not remaining count.
const batch = [
  { id: 'd1', status: 'done' },
  { id: 'r1', status: 'running', progress: 75 },
  ...Array.from({ length: 117 }, (_, i) => ({ id: `q${i}`, status: 'queued' })),
];
const sumRun = computeJobsSummary(batch);
assert.equal(sumRun.text, '1 运行中 · 117 排队 · 共 119 项');
assert.equal(sumRun.windowTitle, '(75% · 2/119) jav-sub');

const sumPaused = computeJobsSummary([
  { id: 'd1', status: 'done' },
  { id: 'p1', status: 'paused' },
  { id: 'p2', status: 'paused' },
]);
assert.equal(sumPaused.text, '2 已暂停 · 共 3 项');
assert.equal(sumPaused.windowTitle, '(2 已暂停) jav-sub');

// Transient pausing flag stays true while a running job remains, clearing once it becomes paused.
applyJobsSnapshot(
  state,
  [
    { id: 'r1', status: 'running', revision: 10 },
    { id: 'p1', status: 'paused', revision: 10 },
  ],
  200,
  10,
  true
);
assert.equal(state.pausing, true);
assert.equal(hasUnfinishedJobs(state), true);
applyJobEvent(state, { epoch: 200, revision: 11, job: { id: 'p2', status: 'paused', revision: 11 } });
assert.equal(state.pausing, true);
applyJobEvent(state, { epoch: 200, revision: 12, job: { id: 'r1', status: 'paused', revision: 12 } });
assert.equal(state.pausing, false);
console.log('ok - jobs_state.mjs reducer verified');
