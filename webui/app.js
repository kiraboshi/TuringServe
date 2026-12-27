(() => {
  'use strict';

  const STORAGE_KEY = 'turingserve_chats_v1';
  const SETTINGS_KEY = 'turingserve_settings_v1';

  const DEFAULT_SETTINGS = {
    temperature: 0.6,
    top_p: 0.95,
    min_p: 0.05,
    repeat_penalty: 1.05,
    max_tokens: 1024,
    seed: -1,
    cache_prompt: true,
    system_prompt: '',
    api_key: '',
    theme: 'dark',
  };

  const SYSTEM_PRESETS = {
    default: 'You are a helpful, accurate, and concise assistant.',
    coder: 'You are a senior systems and GPU performance engineer. Give direct, bug-free code with minimal boilerplate and concrete trade-offs.',
    architect: 'You are a pragmatic software architect. Break problems into clear data models, invariants, failure modes, and concrete examples.',
    terse: 'Answer in the fewest words necessary while staying completely accurate.',
  };

  const STARTER_PROMPTS = [
    {
      title: 'CUDA & Memory Roofline',
      desc: 'Analyze MoE offloaded inference bottlenecks on an 8 GB Turing GPU.',
      prompt: 'Explain the memory-bandwidth roofline difference between prefill and single-token decode for a 35B active-3B MoE model split across 8 GB VRAM and DDR4 RAM. Give concrete numbers.',
    },
    {
      title: 'Database Schema Design',
      desc: 'Design a minimal, normalized schema with clear invariants.',
      prompt: 'Design a simple relational database schema for a neighborhood garden-tool lending library with waitlists, 7-day due dates, renewals, and inspection after return. List six tables and their columns.',
    },
    {
      title: 'Systems Caching Strategy',
      desc: 'Offline 60 fps vector-tile renderer with strict memory budgets.',
      prompt: 'Explain a practical two-tier caching and background scheduling strategy for an offline 60 fps vector-tile map app where decompression takes 2 ms and style changes must preserve raw tiles.',
    },
    {
      title: 'Code Review Checklist',
      desc: 'Review async C++/CUDA DMA pipelines for subtle races.',
      prompt: 'List the top five subtle concurrency bugs in pinned-memory CUDA async H2D streaming pipelines on Windows WDDM and how to prevent each one.',
    },
  ];

  // State
  let chats = loadJson(STORAGE_KEY, []);
  let settings = { ...DEFAULT_SETTINGS, ...loadJson(SETTINGS_KEY, {}) };
  let activeChatId = chats[0]?.id || null;
  let serverModelId = 'Qwen4-35B-A3B';
  let serverCtxSize = 2048;
  let streamingAbort = null;
  let isStreaming = false;
  let speedHistory = [];
  let tokDebounce = null;
  let modalTokDebounce = null;
  let storageWarned = false;
  let telemetryInFlight = false;

  const $ = (id) => document.getElementById(id);
  const el = {
    shell: document.querySelector('.app-shell'),
    sidebar: $('sidebar'),
    chatList: $('chatList'),
    chatSearch: $('chatSearch'),
    messagesViewport: $('messagesViewport'),
    messagesInner: $('messagesInner'),
    promptInput: $('promptInput'),
    btnSend: $('btnSend'),
    btnStop: $('btnStop'),
    btnNewChat: $('btnNewChat'),
    btnToggleSidebar: $('btnToggleSidebar'),
    btnOpenSidebar: $('btnOpenSidebar'),
    btnToggleInspector: $('btnToggleInspector'),
    btnCloseInspector: $('btnCloseInspector'),
    btnTheme: $('btnTheme'),
    btnExportAll: $('btnExportAll'),
    btnTokenizerModal: $('btnTokenizerModal'),
    btnCloseTokenizer: $('btnCloseTokenizer'),
    btnCopyCurl: $('btnCopyCurl'),
    btnResetParams: $('btnResetParams'),
    statusDot: $('statusDot'),
    modelName: $('modelName'),
    brandSub: $('brandSub'),
    engineBadges: $('engineBadges'),
    vramText: $('vramText'),
    vramFill: $('vramFill'),
    ramText: $('ramText'),
    ramFill: $('ramFill'),
    ctxText: $('ctxText'),
    ctxFill: $('ctxFill'),
    draftTokens: $('draftTokens'),
    liveSpeed: $('liveSpeed'),
    chkCachePrompt: $('chkCachePrompt'),
    statPP: $('statPP'),
    statTG: $('statTG'),
    statTTFT: $('statTTFT'),
    statSlot: $('statSlot'),
    speedSpark: $('speedSpark'),
    hwGpu: $('hwGpu'),
    hwVramFree: $('hwVramFree'),
    hwRamAvail: $('hwRamAvail'),
    hwBatch: $('hwBatch'),
    hwModelFile: $('hwModelFile'),
    sysPreset: $('sysPreset'),
    systemPrompt: $('systemPrompt'),
    paramTemp: $('paramTemp'),
    valTemp: $('valTemp'),
    paramTopP: $('paramTopP'),
    valTopP: $('valTopP'),
    paramMinP: $('paramMinP'),
    valMinP: $('valMinP'),
    paramRepPen: $('paramRepPen'),
    valRepPen: $('valRepPen'),
    paramMaxTok: $('paramMaxTok'),
    paramSeed: $('paramSeed'),
    paramApiKey: $('paramApiKey'),
    tokenizerModal: $('tokenizerModal'),
    tokInput: $('tokInput'),
    tokCount: $('tokCount'),
    tokRatio: $('tokRatio'),
    tokChips: $('tokChips'),
    toast: $('toast'),
  };

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function buildPrunedChatsSnapshot(list, activeId, droppedIds, maxMessages) {
    const snapshot = list.filter((c) => c && (c.id === activeId || !droppedIds.has(c.id)));
    if (!maxMessages) return snapshot;
    return snapshot.map((c) => {
      if (!Array.isArray(c.messages) || c.messages.length <= maxMessages) return c;
      return { ...c, messages: c.messages.slice(-maxMessages) };
    });
  }

  function saveChats() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
      storageWarned = false;
      return;
    } catch {}

    const warnOnce = (msg) => {
      if (storageWarned) return;
      storageWarned = true;
      showToast(msg);
    };

    const list = Array.isArray(chats) ? chats : [];
    const oldestFirst = list
      .filter((c) => c && c.id !== activeChatId)
      .sort((a, b) => (Number(a.createdAt) || 0) - (Number(b.createdAt) || 0));
    const droppedIds = new Set();

    for (let drop = 0; drop <= oldestFirst.length; drop++) {
      if (drop > 0) droppedIds.add(oldestFirst[drop - 1].id);
      const snapshot = buildPrunedChatsSnapshot(list, activeChatId, droppedIds, 0);
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(snapshot));
        warnOnce('Browser storage is full: older chats were omitted from this save. Export chats to keep a backup.');
        return;
      } catch {}
    }

    const active = list.find((c) => c && c.id === activeChatId);
    const msgCount = active && Array.isArray(active.messages) ? active.messages.length : 0;
    if (msgCount > 1) {
      for (let cap = Math.floor(msgCount / 2); cap >= 1; cap = Math.floor(cap / 2)) {
        const snapshot = buildPrunedChatsSnapshot(list, activeChatId, droppedIds, cap);
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(snapshot));
          warnOnce('Browser storage is full: only part of this chat was saved. Export chats to keep a backup.');
          return;
        } catch {}
      }
    }

    warnOnce('Browser storage is full — changes could not be saved. Export your chats to keep them.');
  }

  function saveSettings() {
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch {}
  }

  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.add('show');
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.toast.classList.remove('show'), 2200);
  }

  function uid() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  }

  function authHeaders(extra = {}) {
    const h = { 'Content-Type': 'application/json', ...extra };
    if (settings.api_key && settings.api_key.trim()) {
      h['Authorization'] = `Bearer ${settings.api_key.trim()}`;
    }
    return h;
  }

  function activeChat() {
    return chats.find((c) => c.id === activeChatId) || null;
  }

  function ensureActiveChat() {
    let c = activeChat();
    if (!c) {
      c = { id: uid(), title: 'New Chat', createdAt: Date.now(), messages: [] };
      chats.unshift(c);
      activeChatId = c.id;
      saveChats();
      renderChatList();
    }
    return c;
  }

  function createNewChat() {
    if (isStreaming) stopStreaming();
    const c = { id: uid(), title: 'New Chat', createdAt: Date.now(), messages: [] };
    chats.unshift(c);
    activeChatId = c.id;
    saveChats();
    renderChatList();
    renderMessages();
    updateContextMeter();
    el.promptInput.focus();
  }

  function deleteChat(id) {
    if (isStreaming && id === activeChatId) stopStreaming();
    chats = chats.filter((c) => c.id !== id);
    if (activeChatId === id) activeChatId = chats[0]?.id || null;
    saveChats();
    renderChatList();
    renderMessages();
    updateContextMeter();
  }

  // Safe HTML + Markdown renderer
  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function renderInline(text) {
    return String(text).split(/`([^`\n]+)`/).map((part, i) => {
      const escaped = escapeHtml(part);
      if (i % 2 === 1) return `<code>${escaped}</code>`;
      return escaped
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        .replace(/(^|[\s(])\*([^*\n]+)\*/g, '$1<em>$2</em>')
        .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    }).join('');
  }

  function renderMarkdown(raw) {
    const src = String(raw || '').replace(/\r\n/g, '\n');
    const blocks = [];
    const fenceRe = /```([a-zA-Z0-9_+#.-]*)\n([\s\S]*?)```/g;
    let last = 0;
    let m;
    while ((m = fenceRe.exec(src)) !== null) {
      if (m.index > last) blocks.push({ type: 'text', value: src.slice(last, m.index) });
      blocks.push({ type: 'code', lang: m[1] || 'text', value: m[2] });
      last = fenceRe.lastIndex;
    }
    if (last < src.length) {
      // Handle unclosed streaming fence gracefully
      const tail = src.slice(last);
      const openIdx = tail.indexOf('```');
      if (openIdx !== -1) {
        if (openIdx > 0) blocks.push({ type: 'text', value: tail.slice(0, openIdx) });
        const rest = tail.slice(openIdx + 3);
        const nl = rest.indexOf('\n');
        const lang = nl === -1 ? 'text' : (rest.slice(0, nl).trim() || 'text');
        const code = nl === -1 ? '' : rest.slice(nl + 1);
        blocks.push({ type: 'code', lang, value: code });
      } else {
        blocks.push({ type: 'text', value: tail });
      }
    }

    return blocks.map((b) => {
      if (b.type === 'code') {
        let codeStr = b.value.replace(/\n$/, '');
        const codeLines = codeStr.split('\n');
        const nonEmpty = codeLines.filter((l) => l.trim().length > 0);
        if (nonEmpty.length > 0 && nonEmpty.every((l) => /^\s*>/.test(l))) {
          codeStr = codeLines.map((l) => l.replace(/^\s*>\s?/, '')).join('\n');
        }
        const escaped = escapeHtml(codeStr);
        return `<div class="code-block"><div class="code-head"><span>${escapeHtml(b.lang)}</span><button class="btn-ghost btn-sm copy-code-btn" type="button">Copy</button></div><pre><code>${escaped}</code></pre></div>`;
      }
      return renderTextBlocks(b.value);
    }).join('');
  }

  function renderTextBlocks(text) {
    const lines = text.split('\n');
    const html = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }

      // Headings
      const hm = line.match(/^(#{1,4})\s+(.*)$/);
      if (hm) {
        const lvl = hm[1].length;
        html.push(`<h${lvl}>${renderInline(hm[2])}</h${lvl}>`);
        i++;
        continue;
      }

      // Table
      if (line.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        const parseRow = (r) => r.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
        const headers = parseRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        html.push(`<table><thead><tr>${headers.map((h) => `<th>${renderInline(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${renderInline(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`);
        continue;
      }

      // Blockquote
      if (line.startsWith('>')) {
        const q = [];
        while (i < lines.length && lines[i].startsWith('>')) {
          q.push(lines[i].replace(/^>\s?/, ''));
          i++;
        }
        html.push(`<blockquote>${q.map(renderInline).join('<br>')}</blockquote>`);
        continue;
      }

      // Unordered list
      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(`<li>${renderInline(lines[i].replace(/^\s*[-*+]\s+/, ''))}</li>`);
          i++;
        }
        html.push(`<ul>${items.join('')}</ul>`);
        continue;
      }

      // Ordered list
      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(`<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`);
          i++;
        }
        html.push(`<ol>${items.join('')}</ol>`);
        continue;
      }

      // Paragraph
      const p = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{1,4}\s+|>\s?|\s*[-*+]\s+|\s*\d+\.\s+)/.test(lines[i])
      ) {
        if (lines[i].includes('|') && i + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[i + 1])) break;
        p.push(lines[i]);
        i++;
      }
      html.push(`<p>${p.map(renderInline).join('<br>')}</p>`);
    }
    return html.join('');
  }

  function splitThink(content, explicitReasoning) {
    let think = explicitReasoning || '';
    let body = content || '';
    const openTag = '<think>';
    const closeTag = '</think>';
    const oi = body.indexOf(openTag);
    if (oi !== -1) {
      const ci = body.indexOf(closeTag, oi + openTag.length);
      if (ci !== -1) {
        const inner = body.slice(oi + openTag.length, ci).trim();
        if (inner) think = think ? `${think}\n${inner}` : inner;
        body = (body.slice(0, oi) + body.slice(ci + closeTag.length)).trimStart();
      } else {
        const inner = body.slice(oi + openTag.length).trim();
        if (inner) think = think ? `${think}\n${inner}` : inner;
        body = body.slice(0, oi);
      }
    }
    return { think, body };
  }

  // Rendering
  function renderChatList() {
    const q = el.chatSearch.value.trim().toLowerCase();
    const list = chats.filter((c) => !q || c.title.toLowerCase().includes(q));
    el.chatList.innerHTML = '';
    if (list.length === 0) {
      el.chatList.innerHTML = `<div style="padding:14px 10px;color:var(--text-faint);font-size:12px;text-align:center">${q ? 'No matching chats' : 'No conversations yet'}</div>`;
      return;
    }
    for (const c of list) {
      const item = document.createElement('div');
      item.className = 'chat-item' + (c.id === activeChatId ? ' active' : '');
      item.setAttribute('role', 'listitem');
      item.innerHTML = `<span class="chat-item-title">${escapeHtml(c.title)}</span><button class="chat-item-del" title="Delete chat" aria-label="Delete chat">&times;</button>`;
      item.addEventListener('click', (e) => {
        if (e.target.closest('.chat-item-del')) return;
        if (isStreaming) stopStreaming();
        activeChatId = c.id;
        renderChatList();
        renderMessages();
        updateContextMeter();
      });
      item.querySelector('.chat-item-del').addEventListener('click', (e) => {
        e.stopPropagation();
        deleteChat(c.id);
      });
      el.chatList.appendChild(item);
    }
  }

  function renderEmptyState() {
    const wrap = document.createElement('div');
    wrap.className = 'empty-state';
    wrap.innerHTML = `
      <div class="empty-logo">T</div>
      <h1>TuringServe Local Studio</h1>
      <p>Direct loopback inference on your NVIDIA Turing GPU with real-time VRAM, RAM, and per-token telemetry.</p>
      <div class="starter-grid">
        ${STARTER_PROMPTS.map((s, idx) => `
          <button class="starter-card" data-idx="${idx}" type="button">
            <div class="starter-title">${escapeHtml(s.title)}</div>
            <div class="starter-desc">${escapeHtml(s.desc)}</div>
          </button>
        `).join('')}
      </div>
    `;
    wrap.querySelectorAll('.starter-card').forEach((btn) => {
      btn.addEventListener('click', () => {
        const s = STARTER_PROMPTS[Number(btn.dataset.idx)];
        el.promptInput.value = s.prompt;
        autoResizeInput();
        sendMessage();
      });
    });
    return wrap;
  }

  function renderMessageNode(msg, index, streamingThis) {
    const row = document.createElement('article');
    row.className = `msg ${msg.role}`;
    row.dataset.index = String(index);

    const roleLbl = document.createElement('div');
    roleLbl.className = 'msg-role';
    roleLbl.textContent = msg.role === 'user' ? 'You' : serverModelId;
    row.appendChild(roleLbl);

    const bubble = document.createElement('div');
    bubble.className = 'msg-bubble';
    if (msg.role === 'user') {
      bubble.textContent = msg.content;
    } else {
      const { think, body } = splitThink(msg.content, msg.reasoning);
      let html = '';
      if (think) {
        html += `<details class="think-box"${streamingThis && !body ? ' open' : ''}><summary>Reasoning</summary><div class="think-body">${escapeHtml(think)}</div></details>`;
      }
      html += `<div class="md">${renderMarkdown(body)}${streamingThis ? '<span class="cursor-blink"></span>' : ''}</div>`;
      bubble.innerHTML = html;
      bubble.querySelectorAll('.copy-code-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          const code = btn.closest('.code-block').querySelector('code').textContent;
          navigator.clipboard.writeText(code).then(() => showToast('Code copied'));
        });
      });
    }
    row.appendChild(bubble);

    const footer = document.createElement('div');
    footer.className = 'msg-footer';

    if (msg.role === 'assistant' && msg.metrics) {
      const m = msg.metrics;
      const mWrap = document.createElement('div');
      mWrap.className = 'msg-metrics';
      const tags = [];
      if (m.pp_ts) tags.push(`<span class="metric-tag good">pp ${Number(m.pp_ts).toFixed(1)} t/s</span>`);
      if (m.tg_ts) tags.push(`<span class="metric-tag good">tg ${Number(m.tg_ts).toFixed(1)} t/s</span>`);
      if (m.ttft_ms) tags.push(`<span class="metric-tag">TTFT ${(Number(m.ttft_ms) / 1000).toFixed(2)}s</span>`);
      if (m.tokens) tags.push(`<span class="metric-tag">${escapeHtml(m.tokens)} tok</span>`);
      if (m.draft_n > 0) {
        const pct = Math.round((m.draft_acc / m.draft_n) * 100);
        tags.push(`<span class="metric-tag">MTP ${escapeHtml(m.draft_acc)}/${escapeHtml(m.draft_n)} (${pct}%)</span>`);
      }
      mWrap.innerHTML = tags.join('');
      footer.appendChild(mWrap);
    }

    if (!streamingThis) {
      const acts = document.createElement('div');
      acts.className = 'msg-actions';
      acts.innerHTML = `
        <button class="btn-ghost btn-sm act-copy" type="button">Copy</button>
        ${msg.role === 'assistant' ? '<button class="btn-ghost btn-sm act-regen" type="button">Regenerate</button>' : '<button class="btn-ghost btn-sm act-edit" type="button">Edit</button>'}
        <button class="btn-ghost btn-sm act-del" type="button">Delete</button>
      `;
      acts.querySelector('.act-copy').addEventListener('click', () => {
        navigator.clipboard.writeText(msg.content).then(() => showToast('Copied'));
      });
      const regen = acts.querySelector('.act-regen');
      if (regen) regen.addEventListener('click', () => regenerateFrom(index));
      const edit = acts.querySelector('.act-edit');
      if (edit) edit.addEventListener('click', () => editAndResend(index));
      acts.querySelector('.act-del').addEventListener('click', () => {
        const c = activeChat();
        if (!c || isStreaming) return;
        c.messages.splice(index, 1);
        saveChats();
        renderMessages();
        updateContextMeter();
      });
      footer.appendChild(acts);
    }

    row.appendChild(footer);
    return row;
  }

  function renderMessages() {
    const c = activeChat();
    el.messagesInner.innerHTML = '';
    if (!c || c.messages.length === 0) {
      el.messagesInner.appendChild(renderEmptyState());
      return;
    }
    c.messages.forEach((m, idx) => {
      const streamingThis = isStreaming && idx === c.messages.length - 1 && m.role === 'assistant';
      el.messagesInner.appendChild(renderMessageNode(m, idx, streamingThis));
    });
    scrollToBottom();
  }

  function scrollToBottom() {
    el.messagesViewport.scrollTop = el.messagesViewport.scrollHeight;
  }

  // Streaming Chat Completion
  function setStreamingUI(active) {
    isStreaming = active;
    el.btnSend.style.display = active ? 'none' : 'inline-flex';
    el.btnStop.style.display = active ? 'inline-flex' : 'none';
    el.liveSpeed.style.display = active ? 'inline-block' : 'none';
    el.statusDot.className = 'status-dot ' + (active ? 'busy' : 'ok');
    el.statSlot.textContent = active ? 'Busy' : 'Idle';
  }

  function stopStreaming() {
    if (streamingAbort) {
      streamingAbort.abort();
      streamingAbort = null;
    }
  }

  async function sendMessage() {
    const text = el.promptInput.value.trim();
    if (!text || isStreaming) return;

    const c = ensureActiveChat();
    if (c.messages.length === 0) {
      c.title = text.replace(/\s+/g, ' ').slice(0, 48);
    }
    c.messages.push({ role: 'user', content: text });
    el.promptInput.value = '';
    autoResizeInput();
    el.draftTokens.textContent = '0 tok';
    saveChats();
    renderChatList();
    await streamAssistantReply(c);
  }

  async function regenerateFrom(assistantIndex) {
    if (isStreaming) return;
    const c = activeChat();
    if (!c) return;
    c.messages = c.messages.slice(0, assistantIndex);
    saveChats();
    await streamAssistantReply(c);
  }

  function editAndResend(userIndex) {
    if (isStreaming) return;
    const c = activeChat();
    if (!c) return;
    const old = c.messages[userIndex].content;
    c.messages = c.messages.slice(0, userIndex);
    saveChats();
    renderMessages();
    el.promptInput.value = old;
    autoResizeInput();
    el.promptInput.focus();
  }

  async function streamAssistantReply(chat) {
    const assistantMsg = { role: 'assistant', content: '', reasoning: '', metrics: null };
    chat.messages.push(assistantMsg);
    setStreamingUI(true);
    renderMessages();

    const apiMessages = [];
    if (settings.system_prompt && settings.system_prompt.trim()) {
      apiMessages.push({ role: 'system', content: settings.system_prompt.trim() });
    }
    for (let i = 0; i < chat.messages.length - 1; i++) {
      apiMessages.push({ role: chat.messages[i].role, content: chat.messages[i].content });
    }

    const body = {
      model: serverModelId,
      messages: apiMessages,
      stream: true,
      stream_options: { include_usage: true },
      temperature: Number(settings.temperature),
      top_p: Number(settings.top_p),
      min_p: Number(settings.min_p),
      repeat_penalty: Number(settings.repeat_penalty),
      max_tokens: Number(settings.max_tokens),
      cache_prompt: Boolean(settings.cache_prompt),
    };
    if (Number(settings.seed) >= 0) body.seed = Number(settings.seed);

    streamingAbort = new AbortController();
    const tStart = performance.now();
    let tFirst = null;
    let chunkCount = 0;
    let finalTimings = null;
    let finalUsage = null;

    const updateLastBubble = () => {
      const nodes = el.messagesInner.querySelectorAll('.msg.assistant');
      const lastNode = nodes[nodes.length - 1];
      if (!lastNode) return;
      const fresh = renderMessageNode(assistantMsg, chat.messages.length - 1, true);
      lastNode.replaceWith(fresh);
      const nearBottom = el.messagesViewport.scrollHeight - el.messagesViewport.scrollTop - el.messagesViewport.clientHeight < 140;
      if (nearBottom) scrollToBottom();
    };

    try {
      const resp = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify(body),
        signal: streamingAbort.signal,
      });

      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${errText.slice(0, 240)}`);
      }

      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf('\n')) !== -1) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith('data:')) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === '[DONE]') continue;
          let evt;
          try { evt = JSON.parse(payload); } catch { continue; }
          if (evt.timings) finalTimings = evt.timings;
          if (evt.usage) finalUsage = evt.usage;
          const choice = evt.choices && evt.choices[0];
          const delta = choice && choice.delta;
          if (delta) {
            if (delta.reasoning_content) {
              if (!tFirst) tFirst = performance.now();
              assistantMsg.reasoning += delta.reasoning_content;
              chunkCount++;
            }
            if (delta.content) {
              if (!tFirst) tFirst = performance.now();
              assistantMsg.content += delta.content;
              chunkCount++;
            }
            const elapsedGen = tFirst ? Math.max((performance.now() - tFirst) / 1000, 0.05) : 0.05;
            el.liveSpeed.textContent = `${(chunkCount / elapsedGen).toFixed(1)} t/s · ${chunkCount} tok`;
            updateLastBubble();
          }
        }
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        assistantMsg.content += `\n\n> **Error:** ${err.message}`;
        showToast(err.message);
      }
    } finally {
      const tEnd = performance.now();
      const ttft = tFirst ? (tFirst - tStart) : (tEnd - tStart);
      const genSec = tFirst ? Math.max((tEnd - tFirst) / 1000, 0.01) : 0.01;
      const ppTs = finalTimings?.prompt_per_second || 0;
      const tgTs = finalTimings?.predicted_per_second || (chunkCount > 0 ? chunkCount / genSec : 0);
      const tokOut = finalTimings?.predicted_n || finalUsage?.completion_tokens || chunkCount;
      assistantMsg.metrics = {
        pp_ts: ppTs,
        tg_ts: tgTs,
        ttft_ms: ttft,
        tokens: tokOut,
        prompt_tokens: finalTimings?.prompt_n || finalUsage?.prompt_tokens || 0,
        draft_n: finalTimings?.draft_n || 0,
        draft_acc: finalTimings?.draft_n_accepted || 0,
      };
      if (ppTs > 0) el.statPP.textContent = ppTs.toFixed(1);
      if (tgTs > 0) {
        el.statTG.textContent = tgTs.toFixed(1);
        speedHistory.push(tgTs);
        if (speedHistory.length > 24) speedHistory.shift();
        drawSparkline();
      }
      el.statTTFT.textContent = `${(ttft / 1000).toFixed(2)}s`;

      streamingAbort = null;
      setStreamingUI(false);
      saveChats();
      renderMessages();
      updateContextMeter(finalUsage?.total_tokens);
      pollTelemetry();
    }
  }

  function drawSparkline() {
    const cvs = el.speedSpark;
    const ctx = cvs.getContext('2d');
    const w = cvs.width;
    const h = cvs.height;
    ctx.clearRect(0, 0, w, h);
    if (speedHistory.length === 0) return;

    const max = Math.max(...speedHistory, 10) * 1.15;
    const pad = 6;
    const step = speedHistory.length > 1 ? (w - pad * 2) / (speedHistory.length - 1) : 0;

    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2;
    ctx.beginPath();
    speedHistory.forEach((v, idx) => {
      const x = speedHistory.length === 1 ? w / 2 : pad + idx * step;
      const y = h - pad - ((v / max) * (h - pad * 2));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Fill area
    if (speedHistory.length > 1) {
      ctx.lineTo(pad + (speedHistory.length - 1) * step, h - pad);
      ctx.lineTo(pad, h - pad);
      ctx.closePath();
      ctx.fillStyle = 'rgba(52, 211, 153, 0.14)';
      ctx.fill();
    }

    // Last point dot
    const lv = speedHistory[speedHistory.length - 1];
    const lx = speedHistory.length === 1 ? w / 2 : pad + (speedHistory.length - 1) * step;
    const ly = h - pad - ((lv / max) * (h - pad * 2));
    ctx.fillStyle = '#34d399';
    ctx.beginPath();
    ctx.arc(lx, ly, 3.2, 0, Math.PI * 2);
    ctx.fill();
  }

  // Telemetry & Health Polling
  function setMeter(fillEl, pct) {
    const clamped = Math.max(0, Math.min(100, pct));
    fillEl.style.width = `${clamped.toFixed(1)}%`;
    fillEl.classList.remove('warn', 'crit');
    if (clamped >= 91) fillEl.classList.add('crit');
    else if (clamped >= 80) fillEl.classList.add('warn');
  }

  async function pollTelemetry() {
    if (telemetryInFlight) return;
    telemetryInFlight = true;
    try {
      const [sysRes, modRes] = await Promise.all([
        fetch('/api/system', { headers: authHeaders() }),
        fetch('/v1/models', { headers: authHeaders() }),
      ]);
      if (modRes.ok) {
        const modData = await modRes.json();
        const id = modData?.data?.[0]?.id;
        if (id) {
          serverModelId = id;
          el.modelName.textContent = id;
        }
      }
      if (!sysRes.ok) throw new Error('System endpoint unavailable');
      const sys = await sysRes.json();

      if (!isStreaming) el.statusDot.className = 'status-dot ok';

      const cfg = sys.config || {};
      if (cfg.n_ctx) serverCtxSize = cfg.n_ctx;

      const badges = [];
      if (cfg.flash_attn) badges.push('<span class="badge accent">FA</span>');
      if (cfg.op_offload) badges.push('<span class="badge accent">PCIe</span>');
      if (cfg.spec_enabled) badges.push('<span class="badge accent">MTP</span>');
      if (cfg.n_threads) badges.push(`<span class="badge">${escapeHtml(cfg.n_threads)}T</span>`);
      el.engineBadges.innerHTML = badges.join('');

      if (sys.gpu && sys.gpu.available && sys.gpu.total_bytes > 0) {
        const usedG = sys.gpu.used_bytes / 1073741824;
        const totG = sys.gpu.total_bytes / 1073741824;
        const freeM = sys.gpu.free_bytes / 1048576;
        el.vramText.textContent = `${usedG.toFixed(1)}/${totG.toFixed(1)}G`;
        setMeter(el.vramFill, (sys.gpu.used_bytes / sys.gpu.total_bytes) * 100);
        el.hwGpu.textContent = sys.gpu.description.replace(/^NVIDIA GeForce\s+/i, '');
        el.brandSub.textContent = el.hwGpu.textContent;
        el.hwVramFree.textContent = `${Math.round(freeM)} MiB`;
      }

      if (sys.ram && sys.ram.available && sys.ram.total_bytes > 0) {
        const usedG = sys.ram.used_bytes / 1073741824;
        const totG = sys.ram.total_bytes / 1073741824;
        const availG = sys.ram.avail_bytes / 1073741824;
        el.ramText.textContent = `${usedG.toFixed(1)}/${totG.toFixed(0)}G`;
        setMeter(el.ramFill, (sys.ram.used_bytes / sys.ram.total_bytes) * 100);
        el.hwRamAvail.textContent = `${availG.toFixed(1)} GiB`;
      }

      el.hwBatch.textContent = `${cfg.n_batch || '-'} / ${cfg.n_threads || '-'}T`;
      el.hwModelFile.textContent = cfg.model_file || '--';
      el.hwModelFile.title = cfg.model_file || '';
      updateContextMeter();
    } catch {
      el.statusDot.className = 'status-dot err';
      el.modelName.textContent = 'Disconnected';
    } finally {
      telemetryInFlight = false;
    }
  }

  async function updateContextMeter(knownTotal) {
    let used = knownTotal;
    if (used == null) {
      const c = activeChat();
      const chars = (settings.system_prompt?.length || 0) +
        (c ? c.messages.reduce((acc, m) => acc + m.content.length + 16, 0) : 0);
      used = Math.round(chars / 3.8);
    }
    el.ctxText.textContent = `${used}/${serverCtxSize}`;
    setMeter(el.ctxFill, (used / Math.max(serverCtxSize, 1)) * 100);
  }

  // Live composer token count via /tokenize
  function scheduleDraftTokenize() {
    clearTimeout(tokDebounce);
    const val = el.promptInput.value;
    if (!val.trim()) {
      el.draftTokens.textContent = '0 tok';
      return;
    }
    tokDebounce = setTimeout(async () => {
      try {
        const r = await fetch('/tokenize', {
          method: 'POST',
          headers: authHeaders(),
          body: JSON.stringify({ content: val }),
        });
        if (!r.ok) return;
        const data = await r.json();
        const n = Array.isArray(data.tokens) ? data.tokens.length : 0;
        el.draftTokens.textContent = `${n} tok`;
      } catch {}
    }, 220);
  }

  // Tokenizer Modal
  async function runModalTokenize() {
    const val = el.tokInput.value;
    if (!val) {
      el.tokCount.textContent = '0 tokens';
      el.tokRatio.textContent = '0.00 chars/tok';
      el.tokChips.innerHTML = '';
      return;
    }
    try {
      const r = await fetch('/tokenize', {
        method: 'POST',
        headers: authHeaders(),
        body: JSON.stringify({ content: val, with_pieces: true }),
      });
      if (!r.ok) return;
      const data = await r.json();
      const toks = data.tokens || [];
      el.tokCount.textContent = `${toks.length} tokens`;
      el.tokRatio.textContent = `${(val.length / Math.max(toks.length, 1)).toFixed(2)} chars/tok`;
      el.tokChips.innerHTML = '';
      const slice = toks.slice(0, 160);
      for (const t of slice) {
        const chip = document.createElement('span');
        chip.className = 'tok-chip';
        if (typeof t === 'object' && t !== null) {
          const piece = typeof t.piece === 'string' ? t.piece : JSON.stringify(t.piece);
          chip.innerHTML = `${escapeHtml(piece.replace(/\n/g, '\\n'))}<span class="tok-id">${escapeHtml(t.id)}</span>`;
        } else {
          chip.innerHTML = `<span class="tok-id">#${escapeHtml(t)}</span>`;
        }
        el.tokChips.appendChild(chip);
      }
      if (toks.length > slice.length) {
        const more = document.createElement('span');
        more.className = 'tok-chip';
        more.textContent = `+${toks.length - slice.length} more`;
        el.tokChips.appendChild(more);
      }
    } catch {}
  }

  function autoResizeInput() {
    el.promptInput.style.height = 'auto';
    el.promptInput.style.height = Math.min(el.promptInput.scrollHeight, 200) + 'px';
  }

  function exportActiveChatMarkdown() {
    const c = activeChat();
    if (!c || c.messages.length === 0) {
      showToast('Nothing to export');
      return;
    }
    const md = `# ${c.title}\n\n` + c.messages.map((m) =>
      `## ${m.role === 'user' ? 'User' : serverModelId}\n\n${m.content}\n`
    ).join('\n');
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${c.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 40) || 'chat'}.md`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast('Exported Markdown');
  }

  function copyCurlSnippet() {
    const c = activeChat();
    const msgs = [];
    if (settings.system_prompt?.trim()) msgs.push({ role: 'system', content: settings.system_prompt.trim() });
    if (c && c.messages.length > 0) {
      c.messages.forEach((m) => msgs.push({ role: m.role, content: m.content }));
    } else {
      msgs.push({ role: 'user', content: el.tokInput.value.trim() || 'Hello!' });
    }
    const payload = JSON.stringify({
      model: serverModelId,
      messages: msgs,
      temperature: Number(settings.temperature),
      max_tokens: Number(settings.max_tokens),
      stream: true,
    });
    const cmd = `curl -N ${location.origin}/v1/chat/completions -H "Content-Type: application/json" -d '${payload.replace(/'/g, "'\\''")}'`;
    navigator.clipboard.writeText(cmd).then(() => showToast('cURL command copied'));
  }

  // Bind Settings UI
  function syncSettingsToUI() {
    document.documentElement.dataset.theme = settings.theme || 'dark';
    el.paramTemp.value = settings.temperature;
    el.valTemp.textContent = Number(settings.temperature).toFixed(2);
    el.paramTopP.value = settings.top_p;
    el.valTopP.textContent = Number(settings.top_p).toFixed(2);
    el.paramMinP.value = settings.min_p;
    el.valMinP.textContent = Number(settings.min_p).toFixed(2);
    el.paramRepPen.value = settings.repeat_penalty;
    el.valRepPen.textContent = Number(settings.repeat_penalty).toFixed(2);
    el.paramMaxTok.value = settings.max_tokens;
    el.paramSeed.value = settings.seed;
    el.chkCachePrompt.checked = Boolean(settings.cache_prompt);
    el.systemPrompt.value = settings.system_prompt || '';
    el.paramApiKey.value = settings.api_key || '';
  }

  function bindEvents() {
    el.btnNewChat.addEventListener('click', createNewChat);
    el.btnSend.addEventListener('click', sendMessage);
    el.btnStop.addEventListener('click', stopStreaming);
    el.chatSearch.addEventListener('input', renderChatList);
    el.btnExportAll.addEventListener('click', exportActiveChatMarkdown);

    el.btnTheme.addEventListener('click', () => {
      settings.theme = settings.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = settings.theme;
      saveSettings();
    });

    el.btnToggleSidebar.addEventListener('click', () => el.shell.classList.toggle('sidebar-collapsed'));
    el.btnOpenSidebar.addEventListener('click', () => el.shell.classList.toggle('sidebar-collapsed'));
    el.btnToggleInspector.addEventListener('click', () => {
      el.shell.classList.toggle('inspector-collapsed');
      el.shell.classList.toggle('inspector-open');
    });
    el.btnCloseInspector.addEventListener('click', () => {
      el.shell.classList.add('inspector-collapsed');
      el.shell.classList.remove('inspector-open');
    });

    el.promptInput.addEventListener('input', () => {
      autoResizeInput();
      scheduleDraftTokenize();
    });

    el.promptInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if (!el.tokenizerModal.hidden) {
          el.tokenizerModal.hidden = true;
        } else if (isStreaming) {
          stopStreaming();
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        createNewChat();
      }
    });

    // Sampling bindings
    const bindRange = (input, valEl, key) => {
      input.addEventListener('input', () => {
        settings[key] = parseFloat(input.value);
        valEl.textContent = settings[key].toFixed(2);
        saveSettings();
      });
    };
    bindRange(el.paramTemp, el.valTemp, 'temperature');
    bindRange(el.paramTopP, el.valTopP, 'top_p');
    bindRange(el.paramMinP, el.valMinP, 'min_p');
    bindRange(el.paramRepPen, el.valRepPen, 'repeat_penalty');

    el.paramMaxTok.addEventListener('change', () => {
      settings.max_tokens = Math.max(16, parseInt(el.paramMaxTok.value, 10) || 1024);
      saveSettings();
    });
    el.paramSeed.addEventListener('change', () => {
      settings.seed = parseInt(el.paramSeed.value, 10);
      if (Number.isNaN(settings.seed)) settings.seed = -1;
      saveSettings();
    });
    el.chkCachePrompt.addEventListener('change', () => {
      settings.cache_prompt = el.chkCachePrompt.checked;
      saveSettings();
    });
    el.systemPrompt.addEventListener('input', () => {
      settings.system_prompt = el.systemPrompt.value;
      saveSettings();
      updateContextMeter();
    });
    el.sysPreset.addEventListener('change', () => {
      const k = el.sysPreset.value;
      if (k && SYSTEM_PRESETS[k]) {
        settings.system_prompt = SYSTEM_PRESETS[k];
        el.systemPrompt.value = settings.system_prompt;
        saveSettings();
        updateContextMeter();
      }
      el.sysPreset.value = '';
    });
    el.paramApiKey.addEventListener('change', () => {
      settings.api_key = el.paramApiKey.value;
      saveSettings();
      pollTelemetry();
    });
    el.btnResetParams.addEventListener('click', () => {
      const keep = { theme: settings.theme, api_key: settings.api_key };
      settings = { ...DEFAULT_SETTINGS, ...keep };
      saveSettings();
      syncSettingsToUI();
      showToast('Sampling reset to defaults');
    });

    // Tokenizer modal
    el.btnTokenizerModal.addEventListener('click', () => {
      el.tokenizerModal.hidden = false;
      el.tokInput.focus();
      runModalTokenize();
    });
    el.btnCloseTokenizer.addEventListener('click', () => { el.tokenizerModal.hidden = true; });
    el.tokenizerModal.addEventListener('click', (e) => {
      if (e.target === el.tokenizerModal) el.tokenizerModal.hidden = true;
    });
    el.tokInput.addEventListener('input', () => {
      clearTimeout(modalTokDebounce);
      modalTokDebounce = setTimeout(runModalTokenize, 180);
    });
    el.btnCopyCurl.addEventListener('click', copyCurlSnippet);
  }

  // Expose shared helpers for sibling modules (e.g. Neuron Laboratory)
  window.TuringServeApp = {
    authHeaders,
    showToast,
    escapeHtml,
    setViewMode(mode) {
      const isLab = mode === 'lab';
      const labEl = $('labWorkspace');
      const composerEl = $('composerWrap');
      const mChat = $('modeChat');
      const mLab = $('modeLab');
      if (el.messagesViewport) el.messagesViewport.hidden = isLab;
      if (composerEl) composerEl.hidden = isLab;
      if (labEl) labEl.hidden = !isLab;
      if (mChat) {
        mChat.classList.toggle('active', !isLab);
        mChat.setAttribute('aria-selected', String(!isLab));
      }
      if (mLab) {
        mLab.classList.toggle('active', isLab);
        mLab.setAttribute('aria-selected', String(isLab));
      }
    },
  };

  // Init
  syncSettingsToUI();
  bindEvents();
  renderChatList();
  renderMessages();
  pollTelemetry();
  setInterval(() => {
    if (!document.hidden) pollTelemetry();
  }, 4000);
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) pollTelemetry();
  });
})();
