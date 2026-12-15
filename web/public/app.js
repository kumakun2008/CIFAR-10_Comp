(() => {
  'use strict';

  const STORAGE_KEY = 'cifar10_cloud_api_key';
  const MODEL_META = [
    { key: 'dinov2', shortName: 'DINOv2-L', alias: 'dinov2_large_336', color: '#1d4ed8' },
    { key: 'eva02', shortName: 'EVA-02-L', alias: 'eva02_large_336', color: '#0f766e' },
    { key: 'siglip2', shortName: 'SigLIP2-SO400M', alias: 'siglip2_so400m_336', color: '#c2410c' },
    { key: 'convnext', shortName: 'ConvNeXt-L', alias: 'convnext_large_336', color: '#52525b' },
  ];

  const state = {
    apiKey: localStorage.getItem(STORAGE_KEY) || '',
    authRequired: false,
    chartMetric: 'acc',
    lastMetrics: null,
    lastStatus: null,
    lastAnalysis: null,
    plotBlobUrls: [],
    refreshTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, kind = 'ok') {
    const el = $('toast-bar');
    el.textContent = msg;
    el.className = `toast ${kind}`;
    el.classList.remove('hidden');
    clearTimeout(el._hideTimer);
    el._hideTimer = setTimeout(() => el.classList.add('hidden'), 4500);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  async function apiFetch(path, options = {}) {
    const headers = Object.assign({}, options.headers || {});
    if (state.apiKey) {
      headers['Authorization'] = `Bearer ${state.apiKey}`;
    }
    if (options.body && !headers['Content-Type']) {
      headers['Content-Type'] = 'application/json';
    }
    const resp = await fetch(path, Object.assign({}, options, { headers }));
    if (resp.status === 401) {
      $('auth-banner').classList.remove('hidden');
      $('btn-change-key').classList.remove('hidden');
      throw new Error('認証が必要です (401)');
    }
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${text.slice(0, 200)}`);
    }
    const ctype = resp.headers.get('content-type') || '';
    if (ctype.includes('application/json')) {
      return resp.json();
    }
    return resp;
  }

  function setConnStatus(text, cls = '') {
    const el = $('connection-state');
    el.textContent = text;
    el.className = `status-text ${cls}`.trim();
  }

  function renderSimpleMarkdown(md) {
    if (!md) return '<p class="muted">レポートがありません。</p>';
    const lines = String(md).split('\n');
    const html = [];
    let inList = false;
    let inCode = false;
    let inTable = false;

    const flushList = () => {
      if (inList) { html.push('</ul>'); inList = false; }
    };
    const flushTable = () => {
      if (inTable) { html.push('</tbody></table>'); inTable = false; }
    };

    const inlineFmt = (txt) => {
      let s = escapeHtml(txt);
      s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
      s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
      return s;
    };

    for (let i = 0; i < lines.length; i++) {
      const ln = lines[i];
      if (ln.trim().startsWith('```')) {
        flushList();
        flushTable();
        if (!inCode) {
          html.push('<pre class="log-box mono">');
          inCode = true;
        } else {
          html.push('</pre>');
          inCode = false;
        }
        continue;
      }
      if (inCode) {
        html.push(escapeHtml(ln) + '\n');
        continue;
      }

      const trimmed = ln.trim();
      if (!trimmed) {
        flushList();
        flushTable();
        continue;
      }

      if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
        flushList();
        const cells = trimmed.slice(1, -1).split('|').map((c) => c.trim());
        if (cells.every((c) => /^:?-+:?$/.test(c))) continue;
        if (!inTable) {
          html.push('<table><thead><tr>' + cells.map((c) => `<th>${inlineFmt(c)}</th>`).join('') + '</tr></thead><tbody>');
          inTable = true;
        } else {
          html.push('<tr>' + cells.map((c) => `<td>${inlineFmt(c)}</td>`).join('') + '</tr>');
        }
        continue;
      }
      flushTable();

      if (trimmed.startsWith('### ')) {
        flushList();
        html.push(`<h3>${inlineFmt(trimmed.slice(4))}</h3>`);
      } else if (trimmed.startsWith('## ')) {
        flushList();
        html.push(`<h2>${inlineFmt(trimmed.slice(3))}</h2>`);
      } else if (trimmed.startsWith('# ')) {
        flushList();
        html.push(`<h1>${inlineFmt(trimmed.slice(2))}</h1>`);
      } else if (/^[-*]\s+/.test(trimmed) || /^\d+\.\s+/.test(trimmed)) {
        if (!inList) {
          html.push('<ul>');
          inList = true;
        }
        const content = trimmed.replace(/^([-*]|\d+\.)\s+/, '');
        html.push(`<li>${inlineFmt(content)}</li>`);
      } else {
        flushList();
        html.push(`<p>${inlineFmt(trimmed)}</p>`);
      }
    }
    flushList();
    flushTable();
    if (inCode) html.push('</pre>');
    return html.join('');
  }

  function pickBestEntry(summaryMap) {
    if (!summaryMap || typeof summaryMap !== 'object') return null;
    let best = null;
    for (const [k, v] of Object.entries(summaryMap)) {
      if (!v || typeof v.acc !== 'number') continue;
      if (!best || v.acc > best.acc || (v.acc === best.acc && v.nll < best.nll)) {
        best = Object.assign({ method: k }, v);
      }
    }
    return best;
  }

  function renderKpis(statusData, metricsData) {
    const live = statusData.live_status || {};
    const ts = statusData.train_status || live.train_status || {};
    const cfg = statusData.config || {};
    const fs = metricsData.final_summary || live.final_summary || {};
    const opt = metricsData.ensemble_opt_summary || {};

    const bestTest = (opt.best_test_result && typeof opt.best_test_result.acc === 'number')
      ? opt.best_test_result
      : pickBestEntry(fs.test_ensemble);

    if (bestTest) {
      $('kpi-test-acc').textContent = `${(bestTest.acc * 100).toFixed(2)}%`;
      $('kpi-test-sub').textContent = `${bestTest.method} · err=${bestTest.errors} · NLL=${Number(bestTest.nll).toFixed(4)}`;
    } else {
      $('kpi-test-acc').textContent = '--';
      $('kpi-test-sub').textContent = ts.phase ? `現在: ${ts.phase}` : '評価待ち';
    }

    const bestVal = pickBestEntry(fs.val_ensemble);
    if (bestVal) {
      $('kpi-val-acc').textContent = `${(bestVal.acc * 100).toFixed(2)}%`;
      $('kpi-val-sub').textContent = `${bestVal.method} · err=${bestVal.errors}`;
    } else {
      const hists = metricsData.val_histories || {};
      let maxVal = null;
      let maxName = '';
      for (const [fn, h] of Object.entries(hists)) {
        if (h && typeof h.best_valid_acc === 'number' && (maxVal === null || h.best_valid_acc > maxVal)) {
          maxVal = h.best_valid_acc;
          maxName = fn.replace('_val_history.json', '');
        }
      }
      if (maxVal !== null) {
        $('kpi-val-acc').textContent = `${(maxVal * 100).toFixed(2)}%`;
        $('kpi-val-sub').textContent = `暫定トップ単体: ${maxName}`;
      } else {
        $('kpi-val-acc').textContent = '--';
        $('kpi-val-sub').textContent = 'Phase 1 実行中/未完了';
      }
    }

    if (live.gpu) {
      const parts = String(live.gpu).split(',').map((s) => s.trim());
      $('kpi-gpu').textContent = parts.length >= 2 ? `${parts[1]} (${parts[0].replace('NVIDIA GeForce ', '')})` : live.gpu;
      $('kpi-gpu-sub').textContent = parts.length >= 5
        ? `VRAM ${parts[2]} / ${parts[3]} · ${parts[4]}°C · ${live.running ? 'RUNNING' : 'IDLE'}`
        : (live.running ? 'RUNNING' : 'STOPPED');
    } else {
      $('kpi-gpu').textContent = ts.gpu ? ts.gpu.replace('NVIDIA GeForce ', '') : '--';
      $('kpi-gpu-sub').textContent = `state=${ts.state || 'unknown'} · model=${ts.current_model || '-'}`;
    }

    const enabled = Boolean(cfg.auto_loop_enabled);
    $('kpi-autoloop').textContent = enabled ? 'ACTIVE' : 'OFF';
    $('kpi-autoloop').style.color = enabled ? 'var(--emerald)' : 'var(--ink)';
    $('kpi-autoloop-sub').textContent = `実行回数: ${cfg.auto_steps_executed || 0} / ${cfg.max_auto_steps ?? 2}`;

    $('chk-autoloop').checked = enabled;
    $('input-max-steps').value = cfg.max_auto_steps ?? 2;
    $('phase-indicator').textContent = `${ts.state || '-'} · ${ts.phase || '-'} · ${ts.current_model || '-'} (${ts.current_epoch || 0}/${ts.total_epochs || 7})`;
  }

  function statusTag(txt) {
    const s = String(txt || '未着手');
    let cls = '';
    if (s.includes('完了')) cls = 'ok';
    else if (s.includes('学習中')) cls = 'run';
    else if (s.includes('fail') || s.includes('error')) cls = 'err';
    return `<span class="tag ${cls}">${escapeHtml(s)}</span>`;
  }

  function renderModelMatrix(statusData, metricsData) {
    const live = statusData.live_status || {};
    const ckpts = live.checkpoints || [];
    const ckptMap = {};
    ckpts.forEach((c) => { if (c && c.name) ckptMap[c.name] = c; });

    const fs = metricsData.final_summary || live.final_summary || {};
    const singleTest = fs.single_model_test || {};
    const hists = metricsData.val_histories || {};

    const rows = MODEL_META.map((m) => {
      const ck = ckptMap[m.shortName] || {};
      const histObj = hists[`${m.alias}_val_history.json`] || hists[m.shortName] || {};
      const st = singleTest[m.shortName] || {};
      const valBest = typeof histObj.best_valid_acc === 'number'
        ? `${(histObj.best_valid_acc * 100).toFixed(2)}% (Ep${histObj.best_epoch || '-'})`
        : '-';
      const test8v = typeof st.tta8_acc === 'number'
        ? `${(st.tta8_acc * 100).toFixed(2)}%`
        : '-';

      return `
        <tr>
          <td><strong>${escapeHtml(m.shortName)}</strong></td>
          <td>${statusTag(ck.phase1)}</td>
          <td>${statusTag(ck.phase2)}</td>
          <td class="num">${escapeHtml(valBest)}</td>
          <td class="num">${escapeHtml(test8v)}</td>
        </tr>
      `;
    });

    $('model-matrix-body').innerHTML = rows.join('');
  }

  function renderEpochChart(metricsData) {
    const container = $('svg-epoch-chart');
    const hists = metricsData.val_histories || {};
    const series = [];

    MODEL_META.forEach((m) => {
      const hObj = hists[`${m.alias}_val_history.json`] || hists[m.shortName];
      const hist = hObj && hObj.history;
      if (!hist) return;
      const arr = state.chartMetric === 'acc' ? hist.valid_acc : hist.valid_loss;
      if (!Array.isArray(arr) || arr.length === 0) return;
      const vals = arr.map((v) => state.chartMetric === 'acc' ? v * 100 : v);
      series.push({ name: m.shortName, color: m.color, vals });
    });

    if (series.length === 0) {
      container.innerHTML = '<p class="empty-cell">Phase 1 のモデル履歴 (`*_val_history.json`) が届くと曲線を描画します</p>';
      return;
    }

    const allVals = series.flatMap((s) => s.vals);
    let minY = Math.min(...allVals);
    let maxY = Math.max(...allVals);
    if (Math.abs(maxY - minY) < 1e-6) {
      minY -= 0.5;
      maxY += 0.5;
    } else {
      const pad = (maxY - minY) * 0.12;
      minY -= pad;
      maxY += pad;
    }

    const maxEpochs = Math.max(...series.map((s) => s.vals.length), 2);
    const W = 540;
    const H = 210;
    const padL = 48;
    const padR = 14;
    const padT = 14;
    const padB = 26;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const xPos = (idx) => padL + (maxEpochs <= 1 ? 0 : (idx / (maxEpochs - 1)) * plotW);
    const yPos = (val) => padT + (1 - (val - minY) / (maxY - minY)) * plotH;

    let gridSvg = '';
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const yVal = minY + (1 - frac) * (maxY - minY);
      const y = padT + frac * plotH;
      const label = state.chartMetric === 'acc' ? `${yVal.toFixed(1)}%` : yVal.toFixed(3);
      gridSvg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e4e1d8" stroke-width="1" />`;
      gridSvg += `<text x="${padL - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10" font-family="JetBrains Mono, monospace" fill="#71717a">${label}</text>`;
    }
    for (let ep = 0; ep < maxEpochs; ep++) {
      const x = xPos(ep);
      gridSvg += `<text x="${x.toFixed(1)}" y="${H - 6}" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" fill="#71717a">Ep${ep + 1}</text>`;
    }

    let linesSvg = '';
    series.forEach((s) => {
      const pts = s.vals.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(' ');
      linesSvg += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" points="${pts}" />`;
      s.vals.forEach((v, i) => {
        linesSvg += `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(v).toFixed(1)}" r="3.2" fill="${s.color}" />`;
      });
    });

    const legendHtml = series.map((s) =>
      `<span class="legend-item"><span class="legend-swatch" style="background:${s.color}"></span>${escapeHtml(s.name)}</span>`
    ).join('');

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="210" role="img" aria-label="Validation curve chart">
        ${gridSvg}
        ${linesSvg}
      </svg>
      <div class="chart-legend">${legendHtml}</div>
    `;
  }

  function renderEnsembleTable(metricsData, statusData) {
    const fs = metricsData.final_summary || (statusData.live_status || {}).final_summary || {};
    const opt = metricsData.ensemble_opt_summary || {};
    const valMap = fs.val_ensemble || {};
    const testMap = fs.test_ensemble || {};

    const rows = [];
    for (const [k, t] of Object.entries(testMap)) {
      const v = valMap[k];
      rows.push(`
        <tr>
          <td>${escapeHtml(k)}</td>
          <td class="num">${v ? `${(v.acc * 100).toFixed(2)}%` : '-'}</td>
          <td class="num"><strong>${(t.acc * 100).toFixed(2)}%</strong></td>
          <td class="num">${t.errors ?? '-'} / ${t.total ?? 10000}</td>
          <td class="num">${Number(t.nll).toFixed(4)}</td>
        </tr>
      `);
    }

    if (opt.by_tta) {
      for (const ttaEntry of Object.values(opt.by_tta)) {
        const methods = ttaEntry.methods || {};
        for (const [mk, mv] of Object.entries(methods)) {
          if (!mk.includes('(Val-Opt)')) continue;
          rows.push(`
            <tr>
              <td><span class="tag ok">Val-Opt</span> ${escapeHtml(mk)}</td>
              <td class="num">${mv.val ? `${(mv.val.acc * 100).toFixed(2)}%` : '-'}</td>
              <td class="num"><strong>${mv.test ? `${(mv.test.acc * 100).toFixed(2)}%` : '-'}</strong></td>
              <td class="num">${mv.test ? `${mv.test.errors} / ${mv.test.total}` : '-'}</td>
              <td class="num">${mv.test ? Number(mv.test.nll).toFixed(4) : '-'}</td>
            </tr>
          `);
        }
      }
    }

    $('ensemble-table-body').innerHTML = rows.length
      ? rows.join('')
      : '<tr><td colspan="5" class="empty-cell">評価完了後に表示されます</td></tr>';
  }

  function renderClassErrors(metricsData, statusData) {
    const fs = metricsData.final_summary || (statusData.live_status || {}).final_summary || {};
    const perClass = fs.per_class_val_errors || {};
    const entries = Object.entries(perClass).sort((a, b) => Number(b[1]) - Number(a[1]));
    if (!entries.length) {
      $('class-error-chart').innerHTML = '<p class="empty-cell">Phase 1 評価完了後に表示されます</p>';
      return;
    }
    const maxErr = Math.max(...entries.map((e) => Number(e[1])), 1);
    $('class-error-chart').innerHTML = entries.map(([cls, cnt]) => {
      const pct = Math.max(4, Math.round((Number(cnt) / maxErr) * 100));
      return `
        <div class="bar-row">
          <span class="mono">${escapeHtml(cls)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
          <span class="mono" style="text-align:right">${cnt} 枚</span>
        </div>
      `;
    }).join('');
  }

  function renderAnalysis(analysis) {
    state.lastAnalysis = analysis;
    if (!analysis) return;
    $('analysis-meta').textContent = `ソース: ${analysis.source || '-'} · 生成: ${analysis.generated_at || '-'} · 推奨: ${analysis.recommended_action || '-'}`;
    $('analysis-report-body').innerHTML = renderSimpleMarkdown(analysis.markdown || '');

    const rec = analysis.recommended_action;
    const btn = $('btn-apply-recommendation');
    if (rec && rec !== 'wait' && rec !== 'done') {
      btn.textContent = `推奨を実行 (${rec})`;
      btn.classList.remove('hidden');
    } else {
      btn.classList.add('hidden');
    }
  }

  function renderCommands(cmdData) {
    const cmds = (cmdData && cmdData.commands) || [];
    if (!cmds.length) {
      $('command-history-body').innerHTML = '<tr><td colspan="4" class="empty-cell">コマンド履歴はまだありません</td></tr>';
      return;
    }
    $('command-history-body').innerHTML = cmds.slice(0, 12).map((c) => {
      const st = c.status || 'pending';
      let cls = '';
      if (st === 'completed') cls = 'ok';
      else if (st === 'running') cls = 'run';
      else if (st === 'pending') cls = 'warn';
      else if (st === 'failed') cls = 'err';
      const ts = String(c.created_at || '').replace('T', ' ').slice(0, 19);
      return `
        <tr>
          <td class="mono">${escapeHtml(ts)}</td>
          <td class="mono"><strong>${escapeHtml(c.action)}</strong></td>
          <td class="mono">${escapeHtml(c.source || '-')}</td>
          <td><span class="tag ${cls}" title="${escapeHtml(c.error || c.result || '')}">${escapeHtml(st)}</span></td>
        </tr>
      `;
    }).join('');
  }

  async function renderPlots(plotNames) {
    const gallery = $('plots-gallery');
    state.plotBlobUrls.forEach((u) => URL.revokeObjectURL(u));
    state.plotBlobUrls = [];

    if (!Array.isArray(plotNames) || plotNames.length === 0) {
      gallery.innerHTML = '<p class="empty-cell">グラフが GCS に同期されるとここに表示されます</p>';
      return;
    }

    const cards = [];
    for (const name of plotNames) {
      try {
        const headers = state.apiKey ? { Authorization: `Bearer ${state.apiKey}` } : {};
        const resp = await fetch(`/api/plots/${encodeURIComponent(name)}`, { headers });
        if (!resp.ok) continue;
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        state.plotBlobUrls.push(url);
        cards.push(`
          <figure class="plot-card">
            <img src="${url}" alt="${escapeHtml(name)}" loading="lazy" />
            <figcaption class="plot-caption">${escapeHtml(name)}</figcaption>
          </figure>
        `);
      } catch (_) {
        // Skip failed plot silently
      }
    }
    gallery.innerHTML = cards.length ? cards.join('') : '<p class="empty-cell">グラフの取得に失敗しました</p>';
  }

  function renderIntegrationPanel() {
    const origin = window.location.origin;
    const keyHint = state.apiKey ? state.apiKey : '<YOUR_DASHBOARD_API_KEY>';
    $('code-openapi-url').textContent = `${origin}/openapi.json`;
    $('code-curl-example').textContent = `curl -s -H "Authorization: Bearer ${keyHint}" "${origin}/api/status" | jq .`;
    $('code-mcp-config').textContent = JSON.stringify({
      mcpServers: {
        'cifar10-cloud-lab': {
          url: `${origin}/mcp`,
          headers: {
            Authorization: `Bearer ${keyHint}`,
          },
        },
      },
    }, null, 2);
  }

  async function refreshAll() {
    setConnStatus('更新中…', '');
    try {
      const [statusData, metricsData, analysisData, cmdData] = await Promise.all([
        apiFetch('/api/status'),
        apiFetch('/api/metrics'),
        apiFetch('/api/analysis'),
        apiFetch('/api/commands?limit=12'),
      ]);
      state.lastStatus = statusData;
      state.lastMetrics = metricsData;

      renderKpis(statusData, metricsData);
      renderModelMatrix(statusData, metricsData);
      renderEpochChart(metricsData);
      renderEnsembleTable(metricsData, statusData);
      renderClassErrors(metricsData, statusData);
      renderAnalysis(analysisData);
      renderCommands(cmdData);
      $('train-log-pre').textContent = (statusData.log_tail || []).join('\n') || 'ログはまだ同期されていません。';
      await renderPlots(metricsData.plots || []);
      renderIntegrationPanel();

      const nowStr = new Date().toLocaleTimeString('ja-JP', { hour12: false });
      setConnStatus(`接続済み (${nowStr})`, 'ok');
    } catch (err) {
      setConnStatus(err.message || '接続エラー', 'err');
    }
  }

  function selectedModels() {
    return Array.from(document.querySelectorAll('input[name="target-model"]:checked')).map((el) => el.value);
  }

  async function sendCommand(action, params = {}, source = 'web') {
    const cmd = await apiFetch('/api/commands', {
      method: 'POST',
      body: JSON.stringify({ action, params, source }),
    });
    showToast(`コマンドをキューへ投入しました: ${cmd.action} (${cmd.id})`, 'ok');
    const cmdData = await apiFetch('/api/commands?limit=12');
    renderCommands(cmdData);
    return cmd;
  }

  function registerWebMcpTools() {
    const badge = $('webmcp-status');
    if (!navigator.modelContext || typeof navigator.modelContext.registerTool !== 'function') {
      badge.textContent = 'WebMCP: 非対応ブラウザ (REST / MCP を利用可能)';
      return;
    }
    try {
      const tools = [
        {
          name: 'get_training_status',
          description: 'Get live GPU status, training progress, and auto-loop config.',
          inputSchema: { type: 'object', properties: {} },
          execute: async () => apiFetch('/api/status'),
        },
        {
          name: 'get_metrics_summary',
          description: 'Get CIFAR-10 validation/test accuracy, NLL, and ensemble summary.',
          inputSchema: { type: 'object', properties: {} },
          execute: async () => apiFetch('/api/metrics'),
        },
        {
          name: 'run_gemini_analysis',
          description: 'Run Gemini error analysis and get next-experiment recommendations.',
          inputSchema: { type: 'object', properties: {} },
          execute: async () => apiFetch('/api/analysis/run', { method: 'POST', body: '{}' }),
        },
        {
          name: 'enqueue_training_command',
          description: 'Queue a remote training/optimization/stop command for the GCP daemon.',
          inputSchema: {
            type: 'object',
            properties: {
              action: {
                type: 'string',
                enum: ['start_phase1', 'start_phase2', 'retrain_models', 'optimize_ensemble', 'run_analysis', 'pull_artifacts', 'stop'],
              },
              models: { type: 'array', items: { type: 'string' } },
              force_retrain: { type: 'boolean' },
            },
            required: ['action'],
          },
          execute: async (input) => sendCommand(input.action, {
            models: input.models,
            force_retrain: input.force_retrain,
          }, 'webmcp'),
        },
      ];
      tools.forEach((t) => navigator.modelContext.registerTool(t));
      badge.textContent = `WebMCP: ${tools.length} ツール登録済み`;
    } catch (e) {
      badge.textContent = `WebMCP: 登録失敗 (${e.message})`;
    }
  }

  function bindEvents() {
    $('auth-form').addEventListener('submit', async (ev) => {
      ev.preventDefault();
      state.apiKey = $('input-api-key').value.trim();
      localStorage.setItem(STORAGE_KEY, state.apiKey);
      $('auth-banner').classList.add('hidden');
      renderIntegrationPanel();
      await refreshAll();
    });

    $('btn-change-key').addEventListener('click', () => {
      $('input-api-key').value = state.apiKey;
      $('auth-banner').classList.remove('hidden');
    });

    $('btn-refresh').addEventListener('click', refreshAll);

    $('toggle-autorefresh').addEventListener('change', (ev) => {
      if (ev.target.checked) {
        clearInterval(state.refreshTimer);
        state.refreshTimer = setInterval(refreshAll, 30000);
      } else {
        clearInterval(state.refreshTimer);
        state.refreshTimer = null;
      }
    });

    $('btn-chart-acc').addEventListener('click', () => {
      state.chartMetric = 'acc';
      $('btn-chart-acc').classList.add('active');
      $('btn-chart-nll').classList.remove('active');
      if (state.lastMetrics) renderEpochChart(state.lastMetrics);
    });

    $('btn-chart-nll').addEventListener('click', () => {
      state.chartMetric = 'nll';
      $('btn-chart-nll').classList.add('active');
      $('btn-chart-acc').classList.remove('active');
      if (state.lastMetrics) renderEpochChart(state.lastMetrics);
    });

    $('btn-run-analysis').addEventListener('click', async () => {
      const btn = $('btn-run-analysis');
      btn.disabled = true;
      try {
        const rep = await apiFetch('/api/analysis/run', { method: 'POST', body: '{}' });
        renderAnalysis(rep);
        showToast(`Gemini/自動解析が完了しました (${rep.source})`, 'ok');
      } catch (err) {
        showToast(`解析エラー: ${err.message}`, 'err');
      } finally {
        btn.disabled = false;
      }
    });

    $('btn-apply-recommendation').addEventListener('click', async () => {
      const rec = state.lastAnalysis && state.lastAnalysis.recommended_action;
      if (!rec || rec === 'wait' || rec === 'done') return;
      try {
        await sendCommand(rec, state.lastAnalysis.recommended_params || {}, 'web-recommendation');
      } catch (err) {
        showToast(`実行エラー: ${err.message}`, 'err');
      }
    });

    $('btn-start-phase2').addEventListener('click', () =>
      sendCommand('start_phase2', { models: selectedModels() }).catch((e) => showToast(e.message, 'err')));

    $('btn-start-phase1').addEventListener('click', () =>
      sendCommand('start_phase1', { models: selectedModels(), force_retrain: $('chk-force-retrain').checked }).catch((e) => showToast(e.message, 'err')));

    $('btn-retrain-models').addEventListener('click', () =>
      sendCommand('retrain_models', { models: selectedModels(), force_retrain: $('chk-force-retrain').checked }).catch((e) => showToast(e.message, 'err')));

    $('btn-optimize-ensemble').addEventListener('click', () =>
      sendCommand('optimize_ensemble', {}).catch((e) => showToast(e.message, 'err')));

    $('btn-pull-artifacts').addEventListener('click', () =>
      sendCommand('pull_artifacts', {}).catch((e) => showToast(e.message, 'err')));

    $('btn-stop-training').addEventListener('click', () => {
      if (window.confirm('実行中の学習プロセスを安全に停止しますか？（チェックポイントは保持されます）')) {
        sendCommand('stop', {}).catch((e) => showToast(e.message, 'err'));
      }
    });

    $('btn-save-config').addEventListener('click', async () => {
      try {
        const updated = await apiFetch('/api/config', {
          method: 'PUT',
          body: JSON.stringify({
            auto_loop_enabled: $('chk-autoloop').checked,
            max_auto_steps: Number($('input-max-steps').value || 0),
          }),
        });
        showToast(`自律ループ設定を保存しました (enabled=${updated.auto_loop_enabled}, max=${updated.max_auto_steps})`, 'ok');
        await refreshAll();
      } catch (err) {
        showToast(`設定保存エラー: ${err.message}`, 'err');
      }
    });

    document.querySelectorAll('.btn-copy').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const target = $(btn.dataset.target);
        if (!target) return;
        try {
          await navigator.clipboard.writeText(target.textContent);
          showToast('クリップボードにコピーしました', 'ok');
        } catch (_) {
          showToast('コピーに失敗しました', 'err');
        }
      });
    });
  }

  async function init() {
    bindEvents();
    registerWebMcpTools();
    renderIntegrationPanel();

    try {
      const h = await fetch('/health').then((r) => r.json());
      state.authRequired = Boolean(h.auth_required);
      if (state.authRequired) {
        $('btn-change-key').classList.remove('hidden');
        if (!state.apiKey) {
          $('auth-banner').classList.remove('hidden');
          setConnStatus('APIキーを入力してください', 'warn');
          return;
        }
      }
    } catch (_) {
      // Proceed to refreshAll which reports connection error cleanly
    }

    await refreshAll();
    state.refreshTimer = setInterval(refreshAll, 30000);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
