// Node ESM reducer tests for monotonic epoch, revision, and tombstone handling in jobs.js.
import assert from 'node:assert/strict';

globalThis.document = {
  getElementById: () => null,
  addEventListener: () => {},
};

const { createJobsState, applyJobsSnapshot, applyJobEvent } = await import('../../../src/web/static/js/jobs.js');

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
console.log('ok - jobs_state.mjs reducer verified');
