// Structured HTTP API client with single-flight GET coalescing and SSE stream.

const inflightGets = new Map();

export async function readErrorDetail(resp) {
  try {
    const data = await resp.json();
    if (data && typeof data.detail === 'string') return data.detail;
    if (data && typeof data.message === 'string') return data.message;
  } catch {
    // Ignore non-JSON error body
  }
  return `请求失败 (HTTP ${resp.status})`;
}

export async function requestJson(url, options = {}) {
  const method = (options.method || 'GET').toUpperCase();
  const isCoalescable = method === 'GET' && !options.noCoalesce;
  if (isCoalescable && inflightGets.has(url)) {
    return inflightGets.get(url);
  }

  const run = (async () => {
    const headers = { ...(options.headers || {}) };
    let body = options.body;
    if (body !== undefined && typeof body !== 'string') {
      headers['Content-Type'] = 'application/json';
      body = JSON.stringify(body);
    }
    const resp = await fetch(url, { ...options, method, headers, body });
    const epoch = Number(resp.headers.get('X-Jobs-Epoch') || 0);
    const revision = Number(resp.headers.get('X-Jobs-Revision') || 0);
    if (!resp.ok) {
      const detail = await readErrorDetail(resp);
      const err = new Error(detail);
      err.status = resp.status;
      err.epoch = epoch;
      err.revision = revision;
      throw err;
    }
    const data = await resp.json();
    return { data, epoch, revision, status: resp.status };
  })();

  if (isCoalescable) {
    inflightGets.set(url, run);
    run.finally(() => inflightGets.delete(url));
  }
  return run;
}

export function connectEventStream({ onEvent, onConnectionChange }) {
  let es = null;
  let retryTimer = null;

  function connect() {
    if (retryTimer) {
      window.clearTimeout(retryTimer);
      retryTimer = null;
    }
    es = new EventSource('/api/events');
    es.onopen = () => {
      if (onConnectionChange) onConnectionChange(true);
    };
    es.onmessage = (msg) => {
      if (!msg.data) return;
      try {
        const parsed = JSON.parse(msg.data);
        if (onEvent) onEvent(parsed);
      } catch {
        // Ignore malformed frame
      }
    };
    es.onerror = () => {
      if (onConnectionChange) onConnectionChange(false);
      if (es) {
        es.close();
        es = null;
      }
      retryTimer = window.setTimeout(connect, 2500);
    };
  }

  connect();
  return () => {
    if (retryTimer) window.clearTimeout(retryTimer);
    if (es) es.close();
  };
}
