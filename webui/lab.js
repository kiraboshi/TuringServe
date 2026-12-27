(() => {
  'use strict';

  const app = window.TuringServeApp;
  if (!app) return;

  const $ = (id) => document.getElementById(id);

  const state = {
    info: null,
    labState: null,
    staged: { neurons: [], heads: [], experts: [] },
    busy: false,
    loaded: false,
  };

  function headers() {
    return app.authHeaders();
  }

  async function api(method, path, body) {
    const opts = { method, headers: headers() };
    if (body !== undefined) opts.body = JSON.stringify(body);
    const res = await fetch(path, opts);
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
    if (!res.ok) {
      const msg = data?.error?.message || data?.error || `HTTP ${res.status}`;
      throw new Error(msg);
    }
    return data;
  }

  function esc(s) {
    return app.escapeHtml(s);
  }

  function num(v, fallback = 0) {
    const n = Number(v);
    return Number.isFinite(n) ? n : fallback;
  }

  function int(v, fallback = 0) {
    return Math.trunc(num(v, fallback));
  }

  function fmtToken(tok) {
    if (tok === undefined || tok === null) return '';
    return String(tok).replace(/\n/g, '\\n').replace(/\r/g, '\\r').replace(/\t/g, '\\t');
  }

  function totalRules(spec) {
    if (!spec) return 0;
    return (spec.neurons?.length || 0) + (spec.heads?.length || 0) + (spec.experts?.length || 0);
  }

  function parseIntList(raw) {
    const s = String(raw || '').trim();
    if (!s) return [];
    const out = [];
    for (const part of s.split(/[,\s]+/)) {
      if (!part) continue;
      const m = part.match(/^(\d+)\s*-\s*(\d+)$/);
      if (m) {
        const a = parseInt(m[1], 10);
        const b = parseInt(m[2], 10);
        for (let i = Math.min(a, b); i <= Math.max(a, b); i++) out.push(i);
      } else {
        const v = parseInt(part, 10);
        if (!Number.isNaN(v)) out.push(v);
      }
    }
    return [...new Set(out)];
  }

  function updateBadges() {
    const liveRules = state.labState?.interventions?.rules || { neurons: [], heads: [], experts: [] };
    const liveCount = totalRules(liveRules);
    const dirActive = Boolean(state.labState?.directions?.active);
    const stagedCount = totalRules(state.staged);

    const navBadge = $('navLabBadge');
    const totalLive = liveCount + (dirActive ? 1 : 0);
    if (navBadge) {
      navBadge.hidden = totalLive === 0;
      navBadge.textContent = String(totalLive);
    }

    const activeBadge = $('labActiveBadge');
    if (activeBadge) {
      if (totalLive === 0) {
        activeBadge.textContent = 'Clean (0 active)';
        activeBadge.className = 'badge';
      } else {
        const parts = [];
        if (liveCount > 0) parts.push(`${liveCount} rule${liveCount === 1 ? '' : 's'}`);
        if (dirActive) parts.push(`dir×${Number(state.labState.directions.scale).toFixed(2)}`);
        activeBadge.textContent = `ACTIVE: ${parts.join(' + ')}`;
        activeBadge.className = 'badge accent';
      }
    }

    const epochBadge = $('labEpochBadge');
    if (epochBadge && state.labState) {
      epochBadge.textContent = `epoch #${state.labState.lab_epoch ?? 0}`;
    }

    const tabCount = $('tabRuleCount');
    if (tabCount) {
      tabCount.hidden = stagedCount === 0;
      tabCount.textContent = String(stagedCount);
    }

    const cmpInfo = $('cmpCandidateInfo');
    if (cmpInfo) {
      cmpInfo.textContent = stagedCount > 0
        ? `Candidate: ${stagedCount} staged rule${stagedCount === 1 ? '' : 's'}`
        : 'Candidate: 0 staged rules (stage a rule first!)';
    }
  }

  function renderInfoAndState() {
    const geom = $('labGeom');
    if (state.info?.model && geom) {
      const m = state.info.model;
      const parts = [
        m.arch || 'model',
        `L=${m.n_layer}`,
        `D=${m.n_embd}`,
        `H=${m.n_head}/${m.n_head_kv}`,
        `V=${m.n_vocab}`,
      ];
      if (m.is_moe) parts.push(`MoE=${m.n_expert} (top-${m.n_expert_used})`);
      if (m.recurrent_layers?.length) parts.push(`Recurrent=${m.recurrent_layers.length}/${m.n_layer}`);
      geom.textContent = parts.join('  ·  ');

      // Clamp layer inputs to actual model geometry
      const maxL = Math.max(0, (m.n_layer || 1) - 1);
      if ($('ivLayer')) $('ivLayer').max = String(maxL);
      if ($('swEnd') && !state.loaded) {
        $('swEnd').value = String(maxL);
        $('swStep').value = String(m.n_layer > 20 ? 4 : 1);
      }
      if ($('swFixedLayer')) $('swFixedLayer').max = String(maxL);
      if ($('labProbeCustomLayers') && !state.loaded) {
        const stride = Math.max(1, Math.floor((m.n_layer || 1) / 5));
        const sample = [];
        for (let l = 0; l < m.n_layer; l += stride) sample.push(l);
        if (sample[sample.length - 1] !== maxL) sample.push(maxL);
        $('labProbeCustomLayers').value = sample.join(',');
      }
      updateSweepEstimate();
    }

    // Directions summary
    const d = state.labState?.directions;
    if (d) {
      $('dirStatusText').textContent = d.active
        ? `Active · ${d.active_layers}L · rank ${d.max_rank} · scale ${Number(d.scale).toFixed(2)}`
        : 'Inactive';
      $('dirScale').value = String(d.active ? d.scale : 1.0);
      $('dirScaleVal').textContent = Number($('dirScale').value).toFixed(2);
      const layersEl = $('dirLayersInfo');
      if (d.layers && d.layers.length > 0) {
        layersEl.textContent = d.layers
          .map((l) => `L${l.layer}: attn(r=${l.attn_rank}, s=${l.attn_strength}) ffn(r=${l.ffn_rank}, s=${l.ffn_strength})`)
          .join('\n');
      } else {
        layersEl.textContent = `Source: ${d.source || 'none'} — no directional bases loaded.`;
      }
    }

    renderRulesRack();
    updateBadges();
  }

  function renderRulesRack() {
    const list = $('labRulesList');
    const summary = $('rackSummary');
    if (!list) return;
    const rows = [];

    state.staged.neurons.forEach((r, idx) => {
      const idxs = r.indices?.length ? `[${r.indices.join(', ')}]` : '[all]';
      rows.push({
        kind: 'neurons',
        idx,
        badge: 'NEURON',
        cls: '',
        desc: `L${r.layer} · ${r.site} · ${r.op}(${r.value ?? 0}) · idx=${idxs}`,
      });
    });
    state.staged.heads.forEach((r, idx) => {
      const hs = r.heads?.length ? `[${r.heads.join(', ')}]` : '[all]';
      rows.push({
        kind: 'heads',
        idx,
        badge: 'HEAD',
        cls: 'head',
        desc: `L${r.layer} · ${r.op || 'scale'}(${r.scale ?? 0}) · heads=${hs}`,
      });
    });
    state.staged.experts.forEach((r, idx) => {
      const ex = r.experts?.length ? `[${r.experts.join(', ')}]` : '[all]';
      rows.push({
        kind: 'experts',
        idx,
        badge: 'EXPERT',
        cls: 'expert',
        desc: `L${r.layer} · ${r.op}(${r.value ?? 0}) · experts=${ex}`,
      });
    });

    const liveCount = totalRules(state.labState?.interventions?.rules);
    if (summary) summary.textContent = `${rows.length} staged · ${liveCount} live`;

    if (rows.length === 0) {
      list.innerHTML = '<div class="lab-empty-sm">No intervention rules staged. Add one above or click any neuron / expert chip from Probe results.</div>';
      return;
    }

    list.innerHTML = rows.map((row) => `
      <div class="lab-rule-row">
        <div>
          <span class="lab-rule-tag ${row.cls}">${row.badge}</span>
          <span class="mono" style="margin-left:8px">${esc(row.desc)}</span>
        </div>
        <button class="btn-ghost btn-sm" data-rm-kind="${row.kind}" data-rm-idx="${row.idx}" title="Remove rule">&times;</button>
      </div>
    `).join('');

    list.querySelectorAll('[data-rm-kind]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const k = btn.dataset.rmKind;
        const i = parseInt(btn.dataset.rmIdx, 10);
        if (state.staged[k]) {
          state.staged[k].splice(i, 1);
          renderRulesRack();
          updateBadges();
        }
      });
    });
  }

  async function refreshLab(syncStaged = false) {
    try {
      const [info, labState] = await Promise.all([
        api('GET', '/v1/lab/info'),
        api('GET', '/v1/lab/state'),
      ]);
      state.info = info;
      state.labState = labState;
      if (syncStaged || !state.loaded) {
        const live = labState?.interventions?.rules;
        if (live) {
          state.staged = {
            neurons: [...(live.neurons || [])],
            heads: [...(live.heads || [])],
            experts: [...(live.experts || [])],
          };
        }
      }
      renderInfoAndState();
      state.loaded = true;
    } catch (err) {
      const geom = $('labGeom');
      if (geom) geom.textContent = `Lab API unavailable: ${err.message}`;
    }
  }

  function resolveProbeLayers() {
    const nLayer = state.info?.model?.n_layer || 40;
    const preset = $('labProbeLayerPreset').value;
    if (preset === 'all') return [];
    if (preset === 'custom') return parseIntList($('labProbeCustomLayers').value).filter((l) => l >= 0 && l < nLayer);
    if (preset === 'last8') {
      const out = [];
      for (let l = Math.max(0, nLayer - 8); l < nLayer; l++) out.push(l);
      return out;
    }
    const stride = preset === 'stride8' ? 8 : 4;
    const out = [];
    for (let l = 0; l < nLayer; l += stride) out.push(l);
    if (out[out.length - 1] !== nLayer - 1) out.push(nLayer - 1);
    return out;
  }

  function stageNeuronZero(layer, site, index) {
    state.staged.neurons.push({ layer, site, op: 'zero', indices: [index], value: 0 });
    renderRulesRack();
    updateBadges();
    app.showToast(`Staged zero-ablation: L${layer} ${site} #${index}`);
  }

  function stageExpertDisable(layer, expert) {
    state.staged.experts.push({ layer, op: 'disable', experts: [expert], value: 0 });
    renderRulesRack();
    updateBadges();
    app.showToast(`Staged expert disable: L${layer} expert #${expert}`);
  }

  function renderProbeResults(data) {
    const root = $('labProbeResults');
    const html = [];

    // 1. KPI + Final Next-Token Distribution
    const topToks = data.final_logits_top_k || [];
    const maxProb = topToks.length ? Math.max(...topToks.map((t) => t.prob || 0), 1e-6) : 1;
    html.push(`
      <div class="lab-card">
        <div class="card-head">
          <span class="card-title">Final Next-Token Distribution</span>
          <span class="mono muted-sm">${int(data.n_prompt_tokens)} prompt tok &middot; prefill ${num(data.prefill_ms)} ms &middot; H=${Number(data.final_entropy || 0).toFixed(3)} nats</span>
        </div>
        <div class="chip-row">
          ${topToks.map((t) => `
            <span class="tok-prob-chip" title="id=${int(t.id)} logit=${Number(t.logit).toFixed(2)}">
              <span>"${esc(fmtToken(t.token))}"</span>
              <span class="p">${(Number(t.prob) * 100).toFixed(1)}%</span>
            </span>
          `).join('')}
        </div>
        <div class="lab-table-wrap" style="margin-top:6px">
          <table class="lab-table">
            <thead><tr><th>Rank</th><th>Token</th><th>ID</th><th>Logit</th><th>Prob</th><th style="width:140px">Distribution</th></tr></thead>
            <tbody>
              ${topToks.slice(0, 8).map((t, i) => `
                <tr>
                  <td class="mono">#${i + 1}</td>
                  <td class="mono"><strong>"${esc(fmtToken(t.token))}"</strong></td>
                  <td class="mono">${int(t.id)}</td>
                  <td class="mono">${Number(t.logit).toFixed(2)}</td>
                  <td class="mono">${(Number(t.prob) * 100).toFixed(2)}%</td>
                  <td><div class="lab-bar-track"><div class="lab-bar-fill" style="width:${Math.min(100, (t.prob / maxProb) * 100).toFixed(1)}%"></div></div></td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      </div>
    `);

    // 2. Layer Activations Heatmap & Top Neurons
    const acts = data.activations || [];
    if (acts.length > 0) {
      const maxNorm = Math.max(...acts.map((a) => a.l2_norm || 0), 1e-6);
      html.push(`
        <div class="lab-card">
          <div class="card-head">
            <span class="card-title">Layer Activations &amp; Top Neurons</span>
            <span class="muted-sm">Click any neuron chip to stage a reversible zero-ablation</span>
          </div>
          <div class="lab-table-wrap">
            <table class="lab-table">
              <thead>
                <tr><th>Layer</th><th>Site</th><th>L2 Norm</th><th>Energy</th><th>RMS</th><th>Max |x|</th><th>Sparsity</th><th>Top |Activation| Neurons</th></tr>
              </thead>
              <tbody>
                ${acts.map((a) => {
                  const pct = Math.min(100, ((a.l2_norm || 0) / maxNorm) * 100);
                  const chips = (a.top_abs || []).slice(0, 6).map((n) => {
                    const cls = n.value >= 0 ? 'pos' : 'neg';
                    const sign = n.value >= 0 ? '+' : '';
                    return `<button type="button" class="neuron-chip ${cls}" data-stage-neuron="1" data-layer="${int(a.layer)}" data-site="${esc(a.site)}" data-idx="${int(n.index)}" title="Stage zero-ablation on L${int(a.layer)} ${esc(a.site)} #${int(n.index)}">#${int(n.index)} ${sign}${Number(n.value).toFixed(2)}</button>`;
                  }).join('');
                  return `
                    <tr>
                      <td class="mono"><strong>L${int(a.layer)}</strong></td>
                      <td class="mono">${esc(a.site)}</td>
                      <td class="mono">${Number(a.l2_norm).toFixed(2)}</td>
                      <td><div class="lab-bar-track"><div class="lab-bar-fill" style="width:${pct.toFixed(1)}%"></div></div></td>
                      <td class="mono">${Number(a.rms).toFixed(3)}</td>
                      <td class="mono">${Number(a.max_abs).toFixed(2)}</td>
                      <td class="mono">${(Number(a.sparsity_near_zero) * 100).toFixed(1)}%</td>
                      <td><div class="chip-row">${chips}</div></td>
                    </tr>
                  `;
                }).join('')}
              </tbody>
            </table>
          </div>
        </div>
      `);
    }

    // 3. Logit Lens Trajectory
    const lens = data.logit_lens || [];
    if (lens.length > 0) {
      const maxKl = Math.max(...lens.map((l) => l.kl_to_final || 0), 1e-6);
      html.push(`
        <div class="lab-card">
          <div class="card-head">
            <span class="card-title">Logit Lens Trajectory</span>
            <span class="muted-sm">Intermediate residual projected through final norm &amp; LM head</span>
          </div>
          <div class="lab-table-wrap">
            <table class="lab-table">
              <thead><tr><th>Layer</th><th>Entropy</th><th>KL &rarr; Final</th><th style="width:120px">Convergence</th><th>Top Predicted Tokens</th></tr></thead>
              <tbody>
                ${lens.map((l) => {
                  const klPct = Math.min(100, ((l.kl_to_final || 0) / maxKl) * 100);
                  const toks = (l.top_tokens || []).slice(0, 4).map((t) =>
                    `<span class="tok-prob-chip"><span>"${esc(fmtToken(t.token))}"</span><span class="p">${(t.prob * 100).toFixed(1)}%</span></span>`
                  ).join('');
                  return `
                    <tr>
                      <td class="mono"><strong>L${int(l.layer)}</strong></td>
                      <td class="mono">${Number(l.entropy).toFixed(2)}</td>
                      <td class="mono">${Number(l.kl_to_final).toFixed(2)}</td>
                      <td><div class="lab-bar-track"><div class="lab-bar-fill amber" style="width:${klPct.toFixed(1)}%"></div></div></td>
                      <td><div class="chip-row">${toks}</div></td>
                    </tr>
                  `;
                }).join('')}
              </tbody>
            </table>
          </div>
        </div>
      `);
    }

    // 4. MoE Router Telemetry
    const moe = data.moe_routing || [];
    if (moe.length > 0) {
      html.push(`
        <div class="lab-card">
          <div class="card-head">
            <span class="card-title">MoE Router Telemetry</span>
            <span class="muted-sm">Click any expert chip to stage a reversible disable intervention</span>
          </div>
          <div class="lab-table-wrap">
            <table class="lab-table">
              <thead><tr><th>Layer</th><th>Router H</th><th>Selected Experts &amp; Weights</th></tr></thead>
              <tbody>
                ${moe.map((r) => {
                  const ex = r.selected_experts || [];
                  const wt = r.selected_weights || [];
                  const chips = ex.map((e, i) => {
                    const w = wt[i] !== undefined ? ` (${Number(wt[i]).toFixed(3)})` : '';
                    return `<button type="button" class="expert-chip" data-stage-expert="1" data-layer="${int(r.layer)}" data-expert="${int(e)}" title="Stage disable on L${int(r.layer)} expert #${int(e)}">E${int(e)}${w}</button>`;
                  }).join('');
                  return `
                    <tr>
                      <td class="mono"><strong>L${int(r.layer)}</strong></td>
                      <td class="mono">${Number(r.router_entropy).toFixed(3)}</td>
                      <td><div class="chip-row">${chips}</div></td>
                    </tr>
                  `;
                }).join('')}
              </tbody>
            </table>
          </div>
        </div>
      `);
    }

    root.innerHTML = html.join('');
    root.querySelectorAll('[data-stage-neuron]').forEach((btn) => {
      btn.addEventListener('click', () => {
        stageNeuronZero(parseInt(btn.dataset.layer, 10), btn.dataset.site, parseInt(btn.dataset.idx, 10));
      });
    });
    root.querySelectorAll('[data-stage-expert]').forEach((btn) => {
      btn.addEventListener('click', () => {
        stageExpertDisable(parseInt(btn.dataset.layer, 10), parseInt(btn.dataset.expert, 10));
      });
    });
  }

  function renderCompareResults(data) {
    const root = $('labCompareResults');
    const dist = data.diff?.distribution || {};
    const beh = data.diff?.behavior || {};
    const html = [];

    const flipText = dist.top1_flipped
      ? `"${fmtToken(dist.top1_base?.token)}" -> "${fmtToken(dist.top1_abl?.token)}"`
      : `Unchanged ("${fmtToken(dist.top1_base?.token)}")`;

    html.push(`
      <div class="lab-kpi-grid">
        <div class="lab-kpi">
          <div class="lab-kpi-val ${dist.kl_base_to_abl > 0.2 ? 'warn' : 'accent'}">${Number(dist.kl_base_to_abl || 0).toFixed(4)}</div>
          <div class="lab-kpi-lbl">KL(Base || Abl) nats</div>
        </div>
        <div class="lab-kpi">
          <div class="lab-kpi-val">${Number(dist.js_divergence || 0).toFixed(4)}</div>
          <div class="lab-kpi-lbl">JS Divergence</div>
        </div>
        <div class="lab-kpi">
          <div class="lab-kpi-val">${(Number(dist.l1_prob_shift || 0) * 100).toFixed(2)}%</div>
          <div class="lab-kpi-lbl">Total Variation Shift</div>
        </div>
        <div class="lab-kpi">
          <div class="lab-kpi-val ${dist.top1_flipped ? 'warn' : 'accent'}" style="font-size:12.5px">${esc(flipText)}</div>
          <div class="lab-kpi-lbl">Top-1 Next Token</div>
        </div>
        <div class="lab-kpi">
          <div class="lab-kpi-val ${beh.ablated_degeneracy || beh.ablated_nan ? 'danger' : ''}">${beh.exact_match ? 'Exact' : `tok #${int(beh.first_divergent_token_idx)}`}</div>
          <div class="lab-kpi-lbl">First Divergence</div>
        </div>
      </div>
    `);

    html.push(`
      <div class="lab-two-col">
        <div class="lab-card">
          <div class="card-head">
            <span class="card-title">Baseline Output</span>
            <span class="mono muted-sm">${esc(data.baseline?.stop_reason || '')} &middot; ${int(data.baseline?.n_tokens)} tok &middot; ${num(data.baseline?.prefill_ms)}ms+${num(data.baseline?.decode_ms)}ms</span>
          </div>
          <div class="ab-box">${esc(data.baseline?.text || '(probe only — max_tokens=0)')}</div>
        </div>
        <div class="lab-card">
          <div class="card-head">
            <span class="card-title">Ablated Output</span>
            <span class="mono muted-sm">${esc(data.ablated?.stop_reason || '')} &middot; ${int(data.ablated?.n_tokens)} tok &middot; ${num(data.ablated?.prefill_ms)}ms+${num(data.ablated?.decode_ms)}ms</span>
          </div>
          <div class="ab-box ablated">${esc(data.ablated?.text || '(probe only — max_tokens=0)')}</div>
        </div>
      </div>
    `);

    const renderShiftTable = (title, rows) => `
      <div class="lab-card">
        <div class="card-title">${esc(title)}</div>
        <div class="lab-table-wrap">
          <table class="lab-table">
            <thead><tr><th>Token</th><th>&Delta;Logit</th><th>Base &rarr; Abl Prob</th></tr></thead>
            <tbody>
              ${(rows || []).map((s) => `
                <tr>
                  <td class="mono">"${esc(fmtToken(s.token))}"</td>
                  <td class="mono">${s.delta_logit >= 0 ? '+' : ''}${Number(s.delta_logit).toFixed(2)}</td>
                  <td class="mono">${(s.prob_base * 100).toFixed(1)}% &rarr; ${(s.prob_abl * 100).toFixed(1)}%</td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      </div>
    `;

    if (dist.top_promoted?.length || dist.top_suppressed?.length) {
      html.push(`
        <div class="lab-two-col">
          ${renderShiftTable('Top Promoted Tokens', dist.top_promoted)}
          ${renderShiftTable('Top Suppressed Tokens', dist.top_suppressed)}
        </div>
      `);
    }

    const drift = data.diff?.residual_drift || [];
    if (drift.length > 0) {
      const maxRel = Math.max(...drift.map((d) => d.relative_l2 || 0), 1e-6);
      html.push(`
        <div class="lab-card">
          <div class="card-title">Per-Layer Residual Stream Drift</div>
          <div class="lab-table-wrap">
            <table class="lab-table">
              <thead><tr><th>Layer</th><th>Cosine Sim</th><th>Relative L2</th><th>L2 Dist</th><th style="width:160px">Drift Magnitude</th></tr></thead>
              <tbody>
                ${drift.map((d) => `
                  <tr>
                    <td class="mono"><strong>L${int(d.layer)}</strong></td>
                    <td class="mono">${Number(d.cosine_sim).toFixed(5)}</td>
                    <td class="mono">${(Number(d.relative_l2) * 100).toFixed(2)}%</td>
                    <td class="mono">${Number(d.l2_distance).toFixed(2)}</td>
                    <td><div class="lab-bar-track"><div class="lab-bar-fill amber" style="width:${Math.min(100, (d.relative_l2 / maxRel) * 100).toFixed(1)}%"></div></div></td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>
      `);
    }

    const mrDiff = data.diff?.moe_routing_diff || [];
    if (mrDiff.length > 0) {
      html.push(`
        <div class="lab-card">
          <div class="card-title">MoE Routing Flip Analysis</div>
          <div class="lab-table-wrap">
            <table class="lab-table">
              <thead><tr><th>Layer</th><th>Flip Rate</th><th>Baseline Experts</th><th>Ablated Experts</th></tr></thead>
              <tbody>
                ${mrDiff.map((r) => `
                  <tr>
                    <td class="mono"><strong>L${int(r.layer)}</strong></td>
                    <td class="mono">${(Number(r.expert_flip_rate) * 100).toFixed(0)}%</td>
                    <td class="mono">${esc((r.baseline_experts || []).join(', '))}</td>
                    <td class="mono">${esc((r.ablated_experts || []).join(', '))}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>
      `);
    }

    root.innerHTML = html.join('');
  }

  function buildSweepTrials() {
    const kind = $('swKind').value;
    const start = Math.max(0, parseInt($('swStart').value, 10) || 0);
    const end = Math.max(start, parseInt($('swEnd').value, 10) || start);
    const step = Math.max(1, parseInt($('swStep').value, 10) || 1);
    const fixedL = Math.max(0, parseInt($('swFixedLayer').value, 10) || 0);

    const trials = [];
    if (kind === 'attn_out' || kind === 'ffn_out' || kind === 'residual_post_ffn') {
      const op = kind === 'residual_post_ffn' ? 'scale' : 'zero';
      const val = kind === 'residual_post_ffn' ? 0.5 : 0.0;
      for (let l = start; l <= end && trials.length < 48; l += step) {
        trials.push({
          label: `L${l} ${kind} (${op})`,
          interventions: { neurons: [{ layer: l, site: kind, op, value: val }] },
        });
      }
    } else if (kind === 'heads') {
      for (let h = start; h <= end && trials.length < 32; h += step) {
        trials.push({
          label: `L${fixedL} head #${h}`,
          interventions: { heads: [{ layer: fixedL, heads: [h], op: 'zero', scale: 0.0 }] },
        });
      }
    } else if (kind === 'experts') {
      for (let e = start; e <= end && trials.length < 32; e += step) {
        trials.push({
          label: `L${fixedL} disable E${e}`,
          interventions: { experts: [{ layer: fixedL, experts: [e], op: 'disable' }] },
        });
      }
    }
    return trials;
  }

  function updateSweepEstimate() {
    const el = $('swTrialEstimate');
    if (el) el.textContent = `Trials: ${buildSweepTrials().length}`;
  }

  function renderSweepResults(data) {
    const root = $('labSweepResults');
    const trials = data.trials || [];
    const byKl = [...trials].sort((a, b) => (b.kl_base_to_abl || 0) - (a.kl_base_to_abl || 0));
    const maxKl = Math.max(...byKl.map((t) => t.kl_base_to_abl || 0), 1e-6);
    const tgt = data.target_token || {};

    root.innerHTML = `
      <div class="lab-card">
        <div class="card-head">
          <span class="card-title">Causal Sweep Leaderboard (${trials.length} trials)</span>
          <span class="mono muted-sm">Target: "${esc(fmtToken(tgt.token))}" (id=${int(tgt.id, -1)}, base logit=${Number(tgt.baseline_logit || 0).toFixed(2)})</span>
        </div>
        <div class="lab-table-wrap">
          <table class="lab-table">
            <thead>
              <tr><th>Rank</th><th>Trial</th><th>KL(Base || Abl)</th><th style="width:170px">Causal Impact</th><th>&Delta;Target Logit</th><th>Top-1 Token</th><th>Flip</th><th>ms</th></tr>
            </thead>
            <tbody>
              ${byKl.map((t, i) => {
                const kl = Number(t.kl_base_to_abl || 0);
                const pct = Math.min(100, (kl / maxKl) * 100);
                const dLogit = t.target_logit_delta !== undefined ? `${t.target_logit_delta >= 0 ? '+' : ''}${Number(t.target_logit_delta).toFixed(2)}` : '--';
                return `
                  <tr>
                    <td class="mono">#${i + 1}</td>
                    <td class="mono"><strong>${esc(t.label)}</strong></td>
                    <td class="mono">${t.ok ? kl.toFixed(4) : esc(t.error || 'err')}</td>
                    <td><div class="lab-bar-track"><div class="lab-bar-fill ${t.top1_flipped ? 'danger' : ''}" style="width:${pct.toFixed(1)}%"></div></div></td>
                    <td class="mono">${dLogit}</td>
                    <td class="mono">"${esc(fmtToken(t.top1_token || ''))}"</td>
                    <td class="mono">${t.top1_flipped ? 'YES' : 'no'}</td>
                    <td class="mono">${num(t.prefill_ms)}</td>
                  </tr>
                `;
              }).join('')}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  function syncIvOpChoices() {
    const kind = $('ivKind').value;
    const siteWrap = $('ivSiteWrap');
    const opSel = $('ivOp');
    const idxLbl = $('ivIndicesLbl');
    const valLbl = $('ivValueLbl');

    if (kind === 'neuron') {
      siteWrap.hidden = false;
      opSel.innerHTML = '<option value="zero">zero</option><option value="scale">scale</option><option value="clamp">clamp</option><option value="add">add</option>';
      idxLbl.textContent = 'Indices (comma-sep, blank=all)';
      valLbl.textContent = 'Value / Scale';
    } else if (kind === 'head') {
      siteWrap.hidden = true;
      opSel.innerHTML = '<option value="zero">zero</option><option value="scale">scale</option>';
      idxLbl.textContent = 'Head IDs (blank=all)';
      valLbl.textContent = 'Scale (0 = zero)';
    } else {
      siteWrap.hidden = true;
      opSel.innerHTML = '<option value="disable">disable</option><option value="force">force</option><option value="bias">bias</option><option value="scale_weight">scale_weight</option>';
      idxLbl.textContent = 'Expert IDs (blank=all)';
      valLbl.textContent = 'Bias / Weight Scale';
    }
  }

  function setBusy(btn, busy, label) {
    state.busy = busy;
    if (!btn) return;
    btn.disabled = busy;
    if (busy) {
      btn.dataset.origLabel = btn.textContent;
      btn.textContent = label;
    } else if (btn.dataset.origLabel) {
      btn.textContent = btn.dataset.origLabel;
    }
  }

  function bindEvents() {
    // Topbar Chat / Neuron Lab switcher
    $('modeChat')?.addEventListener('click', () => app.setViewMode('chat'));
    $('modeLab')?.addEventListener('click', () => {
      app.setViewMode('lab');
      refreshLab(false);
    });

    // Sub-tabs
    document.querySelectorAll('.lab-subtab').forEach((btn) => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.labtab;
        document.querySelectorAll('.lab-subtab').forEach((b) => {
          b.classList.toggle('active', b === btn);
          b.setAttribute('aria-selected', String(b === btn));
        });
        const map = {
          probe: 'labPaneProbe',
          interventions: 'labPaneInterventions',
          compare: 'labPaneCompare',
          sweep: 'labPaneSweep',
        };
        Object.entries(map).forEach(([k, id]) => {
          const pane = $(id);
          if (pane) pane.hidden = k !== key;
        });
      });
    });

    $('btnLabRefresh')?.addEventListener('click', () => refreshLab(true).then(() => app.showToast('Neuron Lab state refreshed')));

    $('btnLabHardReset')?.addEventListener('click', async () => {
      try {
        await api('POST', '/v1/lab/reset', { unload_directions: true });
        state.staged = { neurons: [], heads: [], experts: [] };
        await refreshLab(true);
        app.showToast('Emergency Hard Reset complete — model restored to clean state');
      } catch (err) {
        app.showToast(`Reset failed: ${err.message}`);
      }
    });

    // Probe controls
    $('labProbeLayerPreset')?.addEventListener('change', () => {
      $('labProbeCustomWrap').hidden = $('labProbeLayerPreset').value !== 'custom';
    });

    $('btnRunProbe')?.addEventListener('click', async () => {
      const btn = $('btnRunProbe');
      const prompt = $('labProbePrompt').value;
      if (!prompt.trim()) return app.showToast('Enter a prompt to probe');
      setBusy(btn, true, 'Probing...');
      try {
        const layers = resolveProbeLayers();
        const topK = Math.max(1, parseInt($('labProbeTopK').value, 10) || 8);
        const lensK = Math.max(0, parseInt($('labProbeLensK').value, 10) || 0);
        const payload = {
          prompt,
          layers,
          capture_residual: $('chkProbeRes').checked,
          capture_attn_out: $('chkProbeAttn').checked,
          capture_ffn_out: $('chkProbeFfnOut').checked,
          capture_ffn_hidden: $('chkProbeFfnHid').checked,
          capture_moe_router: $('chkProbeMoe').checked,
          top_k_neurons: topK,
          logits_top_k: topK,
          logit_lens_top_k: lensK,
          preserve_chat_kv: $('chkProbePreserveKv').checked,
        };
        const res = await api('POST', '/v1/lab/probe', payload);
        renderProbeResults(res);
        app.showToast(`Probe complete (${res.prefill_ms ?? 0} ms)`);
      } catch (err) {
        $('labProbeResults').innerHTML = `<div class="lab-empty">Probe error: ${esc(err.message)}</div>`;
      } finally {
        setBusy(btn, false);
      }
    });

    // Intervention controls
    $('ivKind')?.addEventListener('change', syncIvOpChoices);
    syncIvOpChoices();

    $('btnAddRule')?.addEventListener('click', () => {
      const kind = $('ivKind').value;
      const layer = Math.max(0, parseInt($('ivLayer').value, 10) || 0);
      const op = $('ivOp').value;
      const indices = parseIntList($('ivIndices').value);
      const val = parseFloat($('ivValue').value) || 0;

      if (kind === 'neuron') {
        state.staged.neurons.push({ layer, site: $('ivSite').value, op, indices, value: val });
      } else if (kind === 'head') {
        state.staged.heads.push({ layer, heads: indices, op, scale: op === 'zero' ? 0 : val });
      } else {
        state.staged.experts.push({ layer, experts: indices, op, value: val });
      }
      renderRulesRack();
      updateBadges();
      app.showToast('Rule staged (click Apply Live or run A/B Compare)');
    });

    $('btnApplyRules')?.addEventListener('click', async () => {
      const btn = $('btnApplyRules');
      setBusy(btn, true, 'Applying...');
      try {
        await api('POST', '/v1/lab/interventions', { mode: 'replace', ...state.staged });
        await refreshLab(true);
        app.showToast('Interventions compiled live on device');
      } catch (err) {
        app.showToast(`Apply failed: ${err.message}`);
      } finally {
        setBusy(btn, false);
      }
    });

    $('btnClearRules')?.addEventListener('click', async () => {
      try {
        state.staged = { neurons: [], heads: [], experts: [] };
        await api('POST', '/v1/lab/interventions', { mode: 'replace', neurons: [], heads: [], experts: [] });
        await refreshLab(true);
        app.showToast('All live interventions cleared');
      } catch (err) {
        app.showToast(`Clear failed: ${err.message}`);
      }
    });

    // Directions controls
    $('dirScale')?.addEventListener('input', () => {
      $('dirScaleVal').textContent = Number($('dirScale').value).toFixed(2);
    });

    $('btnApplyDir')?.addEventListener('click', async () => {
      const path = $('dirPath').value.trim();
      const scale = parseFloat($('dirScale').value) || 0;
      const body = path ? { path, scale } : { scale };
      try {
        await api('POST', '/v1/lab/directions', body);
        await refreshLab(false);
        app.showToast(`Directions updated (scale=${scale.toFixed(2)})`);
      } catch (err) {
        app.showToast(`Directions error: ${err.message}`);
      }
    });

    $('btnClearDir')?.addEventListener('click', async () => {
      try {
        await api('POST', '/v1/lab/directions', { clear: true });
        await refreshLab(false);
        app.showToast('Directional projections unloaded');
      } catch (err) {
        app.showToast(`Clear failed: ${err.message}`);
      }
    });

    // A/B Compare controls
    $('btnRunCompare')?.addEventListener('click', async () => {
      const btn = $('btnRunCompare');
      const prompt = $('labComparePrompt').value;
      if (!prompt.trim()) return app.showToast('Enter a prompt to compare');
      if (totalRules(state.staged) === 0) {
        app.showToast('Stage at least one intervention rule first (or click a neuron in Probe)');
        return;
      }
      setBusy(btn, true, 'Comparing...');
      try {
        const wantProbe = $('chkCmpProbe').checked;
        const payload = {
          prompt,
          max_tokens: Math.max(0, parseInt($('cmpMaxTokens').value, 10) || 0),
          temperature: Math.max(0, parseFloat($('cmpTemp').value) || 0),
          baseline_mode: $('cmpBaseMode').value,
          diff_top_k: Math.max(3, parseInt($('cmpDiffK').value, 10) || 8),
          auto_restore: $('chkCmpAutoRestore').checked,
          degeneracy_guard: $('chkCmpGuard').checked,
          candidate: { interventions: state.staged },
        };
        if (wantProbe) {
          payload.probe = {
            enabled: true,
            layers: resolveProbeLayers(),
            capture_residual: true,
            capture_moe_router: Boolean(state.info?.model?.is_moe),
          };
        }
        const res = await api('POST', '/v1/lab/compare', payload);
        renderCompareResults(res);
        await refreshLab(false);
        app.showToast('A/B compare complete');
      } catch (err) {
        $('labCompareResults').innerHTML = `<div class="lab-empty">Compare error: ${esc(err.message)}</div>`;
      } finally {
        setBusy(btn, false);
      }
    });

    // Causal Sweep controls
    $('swKind')?.addEventListener('change', () => {
      const k = $('swKind').value;
      const isLayerSweep = k === 'attn_out' || k === 'ffn_out' || k === 'residual_post_ffn';
      $('swFixedLayerWrap').hidden = isLayerSweep;
      if (k === 'heads') {
        $('swStart').value = '0';
        $('swEnd').value = String(Math.max(0, (state.info?.model?.n_head || 8) - 1));
        $('swStep').value = '1';
      } else if (k === 'experts') {
        $('swStart').value = '0';
        $('swEnd').value = '7';
        $('swStep').value = '1';
      } else {
        const nL = state.info?.model?.n_layer || 40;
        $('swStart').value = '0';
        $('swEnd').value = String(Math.max(0, nL - 1));
        $('swStep').value = String(nL > 20 ? 4 : 1);
      }
      updateSweepEstimate();
    });

    ['swStart', 'swEnd', 'swStep', 'swFixedLayer'].forEach((id) => {
      $(id)?.addEventListener('input', updateSweepEstimate);
    });

    $('btnRunSweep')?.addEventListener('click', async () => {
      const btn = $('btnRunSweep');
      const prompt = $('labSweepPrompt').value;
      if (!prompt.trim()) return app.showToast('Enter a prompt for causal sweep');
      const trials = buildSweepTrials();
      if (trials.length === 0) return app.showToast('No sweep trials configured');
      setBusy(btn, true, `Sweeping ${trials.length}...`);
      try {
        const payload = { prompt, max_tokens: 0, trials };
        const tgt = $('swTargetText').value;
        if (tgt) payload.target_text = tgt;
        const res = await api('POST', '/v1/lab/sweep', payload);
        renderSweepResults(res);
        await refreshLab(false);
        app.showToast(`Causal sweep complete (${res.trials?.length || 0} trials)`);
      } catch (err) {
        $('labSweepResults').innerHTML = `<div class="lab-empty">Sweep error: ${esc(err.message)}</div>`;
      } finally {
        setBusy(btn, false);
      }
    });
  }

  bindEvents();
  // Lightweight initial state fetch so active badge shows even in Chat mode
  refreshLab(true);
})();
