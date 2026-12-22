// DOM helpers, non-blocking Toast notifications, searchable combobox, and paste menu.

export function byId(id) {
  return document.getElementById(id);
}

export function showToast(message, kind = 'info', durationMs = 3400) {
  const root = byId('toast-root');
  if (!root || !message) return;
  const item = document.createElement('div');
  item.className = `toast-item ${kind}`;
  item.textContent = String(message);
  root.appendChild(item);
  window.setTimeout(() => {
    item.remove();
  }, durationMs);
}

export function appendLogLine(message, level = 'info') {
  const viewport = byId('log-scroll');
  if (!viewport || !message) return;
  const stickBottom = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 40;
  const line = document.createElement('div');
  const safeLevel = ['info', 'warn', 'stage-error'].includes(level) ? level : 'info';
  line.className = `log-line ${safeLevel}`;
  const now = new Date();
  const hh = String(now.getHours()).padStart(2, '0');
  const mm = String(now.getMinutes()).padStart(2, '0');
  const ss = String(now.getSeconds()).padStart(2, '0');
  line.textContent = `[${hh}:${mm}:${ss}] ${message}`;
  viewport.appendChild(line);
  while (viewport.childElementCount > 400) {
    viewport.firstElementChild.remove();
  }
  if (stickBottom) {
    viewport.scrollTop = viewport.scrollHeight;
  }
}

export function initLogControls() {
  const btnClear = byId('log-clear');
  const btnCopy = byId('log-copy-all');
  const btnToggle = byId('btn-log-toggle');
  const pane = byId('log-pane');
  const viewport = byId('log-scroll');

  if (btnToggle && pane) {
    try {
      if (localStorage.getItem('jav_sub.log_collapsed') === '1') {
        pane.classList.add('is-collapsed');
        btnToggle.setAttribute('aria-expanded', 'false');
      }
    } catch {
      // Ignore storage access errors
    }
    btnToggle.addEventListener('click', () => {
      const collapsed = pane.classList.toggle('is-collapsed');
      btnToggle.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
      try {
        localStorage.setItem('jav_sub.log_collapsed', collapsed ? '1' : '0');
      } catch {
        // Ignore storage access errors
      }
    });
  }

  if (btnClear && viewport) {
    btnClear.addEventListener('click', () => {
      viewport.textContent = '';
    });
  }
  if (btnCopy && viewport) {
    btnCopy.addEventListener('click', async () => {
      const text = Array.from(viewport.children).map((el) => el.textContent).join('\n');
      if (!text) {
        showToast('当前没有可复制的日志', 'info');
        return;
      }
      try {
        await navigator.clipboard.writeText(text);
        showToast('已复制全部日志', 'ok');
      } catch {
        showToast('复制失败，请手动选中复制', 'warn');
      }
    });
  }
}

export function initThemeToggle() {
  const btn = byId('btn-theme-toggle');
  const iconSun = byId('icon-theme-sun');
  const iconMoon = byId('icon-theme-moon');
  const applyTheme = (theme) => {
    const isDark = theme === 'dark';
    if (isDark) {
      document.documentElement.dataset.theme = 'dark';
    } else {
      delete document.documentElement.dataset.theme;
    }
    if (iconSun) iconSun.toggleAttribute('hidden', !isDark);
    if (iconMoon) iconMoon.toggleAttribute('hidden', isDark);
  };
  let initial = 'light';
  try {
    const saved = localStorage.getItem('jav_sub.theme');
    if (saved === 'dark' || saved === 'light') {
      initial = saved;
    } else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
      initial = 'dark';
    }
  } catch {
    // Ignore storage access errors
  }
  applyTheme(initial);
  if (!btn) return;
  btn.addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    try {
      localStorage.setItem('jav_sub.theme', next);
    } catch {
      // Ignore storage access errors
    }
  });
}

export function createModelCombobox(inputEl, listEl) {
  let allModels = [];

  function renderFiltered(filterText) {
    const q = (filterText || '').trim().toLowerCase();
    const matched = q ? allModels.filter((m) => m.toLowerCase().includes(q)) : allModels;
    listEl.textContent = '';
    if (!matched.length) {
      listEl.hidden = true;
      return;
    }
    for (const modelId of matched.slice(0, 120)) {
      const li = document.createElement('li');
      li.textContent = modelId;
      li.addEventListener('mousedown', (ev) => {
        ev.preventDefault();
        inputEl.value = modelId;
        inputEl.dispatchEvent(new Event('input', { bubbles: true }));
        listEl.hidden = true;
      });
      listEl.appendChild(li);
    }
    listEl.hidden = false;
  }

  inputEl.addEventListener('focus', () => {
    if (allModels.length) renderFiltered('');
  });
  inputEl.addEventListener('input', () => {
    renderFiltered(inputEl.value);
  });
  inputEl.addEventListener('blur', () => {
    window.setTimeout(() => {
      listEl.hidden = true;
    }, 150);
  });

  return {
    setOptions(models) {
      allModels = Array.isArray(models) ? models.slice() : [];
      inputEl.disabled = allModels.length === 0 && !inputEl.value;
    },
  };
}

const TEXT_INPUT_TYPES = new Set(['text', 'password', 'search', 'url', 'tel', 'email']);

export function initInputPasteContextMenu() {
  let activeMenu = null;
  const closeMenu = () => {
    if (activeMenu) {
      activeMenu.remove();
      activeMenu = null;
    }
  };
  document.addEventListener('click', closeMenu);
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') closeMenu();
  });
  document.addEventListener('contextmenu', (ev) => {
    const target = ev.target;
    const isEditableText =
      target instanceof HTMLTextAreaElement ||
      (target instanceof HTMLInputElement && TEXT_INPUT_TYPES.has((target.type || 'text').toLowerCase()));
    if (!isEditableText || target.disabled || target.readOnly) {
      return;
    }
    ev.preventDefault();
    closeMenu();
    const start = target.selectionStart ?? 0;
    const end = target.selectionEnd ?? 0;
    const hasSelection = end > start;
    const selectedText = hasSelection ? target.value.slice(start, end) : '';

    const menu = document.createElement('div');
    menu.className = 'ctx-paste-menu';
    menu.style.left = `${Math.min(ev.clientX, window.innerWidth - 120)}px`;
    menu.style.top = `${Math.min(ev.clientY, window.innerHeight - 132)}px`;

    const addAction = (label, disabled, handler) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = label;
      btn.disabled = disabled;
      btn.addEventListener('click', async () => {
        closeMenu();
        await handler();
      });
      menu.appendChild(btn);
    };

    addAction('剪切', !hasSelection, async () => {
      try {
        await navigator.clipboard.writeText(selectedText);
        target.setRangeText('', start, end, 'start');
        target.dispatchEvent(new Event('input', { bubbles: true }));
      } catch {
        showToast('无法写入剪贴板，请使用 Ctrl+X', 'warn');
      }
    });
    addAction('复制', !hasSelection, async () => {
      try {
        await navigator.clipboard.writeText(selectedText);
      } catch {
        showToast('无法写入剪贴板，请使用 Ctrl+C', 'warn');
      }
    });
    addAction('粘贴', false, async () => {
      try {
        const clip = await navigator.clipboard.readText();
        if (clip) {
          const s = target.selectionStart ?? target.value.length;
          const e = target.selectionEnd ?? target.value.length;
          target.setRangeText(clip, s, e, 'end');
          target.dispatchEvent(new Event('input', { bubbles: true }));
        }
      } catch {
        showToast('无法读取剪贴板，请使用 Ctrl+V 粘贴', 'warn');
      }
    });
    addAction('全选', !target.value.length, async () => {
      target.focus();
      target.select();
    });

    document.body.appendChild(menu);
    activeMenu = menu;
  });
}
