(() => {
  'use strict';

  const STORAGE_KEY = 'cifar10_cloud_api_key';
  const TAB_STORAGE_KEY = 'cifar10_cloud_active_tab';
  const REFRESH_INTERVAL_MS = 15000;

  const MODEL_META = [
    { key: 'eva02', shortName: 'EVA-02-L', alias: 'eva02_large_336', v5Alias: 'v5_eva02', color: '#047857' },
    { key: 'dinov3', shortName: 'DINOv3-L', alias: 'dinov3_large', v5Alias: 'v5_dinov3', color: '#7c3aed' },
    { key: 'dinov2', shortName: 'DINOv2-L', alias: 'dinov2_large_336', v5Alias: 'v5_dinov2', color: '#1d4ed8' },
    { key: 'siglip2', shortName: 'SigLIP2-SO400M', alias: 'siglip2_so400m_336', v5Alias: 'v5_siglip2', color: '#b45309' },
    { key: 'convnext', shortName: 'ConvNeXt-L', alias: 'convnext_large_336', v5Alias: 'v5_convnext', color: '#52525b' },
  ];

  function getModelHistory(hists, m) {
    if (!hists) return null;
    return hists[`${m.v5Alias}_history.json`] || hists[`${m.alias}_val_history.json`] || hists[m.shortName] || null;
  }

  const state = {
    apiKey: localStorage.getItem(STORAGE_KEY) || '',
    authRequired: false,
    activeTab: localStorage.getItem(TAB_STORAGE_KEY) || 'live',
    chartMetric: 'acc',
    detailPane: 'models',
    lastMetrics: null,
    lastStatus: null,
    plotBlobMap: new Map(),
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
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function setConnStatus(text, cls = '') {
    const el = $('connection-state');
    el.textContent = text;
    el.className = `conn-pill mono ${cls}`.trim();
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

  function switchTab(tabName) {
    const target = tabName === 'results' ? 'results' : 'live';
    state.activeTab = target;
    localStorage.setItem(TAB_STORAGE_KEY, target);

    $('tab-btn-live').classList.toggle('active', target === 'live');
    $('tab-btn-live').setAttribute('aria-selected', String(target === 'live'));
    $('tab-btn-results').classList.toggle('active', target === 'results');
    $('tab-btn-results').setAttribute('aria-selected', String(target === 'results'));

    $('panel-live').classList.toggle('active', target === 'live');
    $('panel-results').classList.toggle('active', target === 'results');

    if (target === 'results' && state.lastMetrics) {
      renderEpochChart(state.lastMetrics);
    }
  }

  function formatUtcToJstShort(utcStr) {
    if (!utcStr) return '-';
    const raw = String(utcStr).trim();
    const iso = raw.includes('T')
      ? (raw.endsWith('Z') || /[+-]\d\d:\d\d$/.test(raw) ? raw : `${raw}Z`)
      : `${raw.replace(' ', 'T')}Z`;
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return raw;
    return dt.toLocaleTimeString('ja-JP', {
      hour12: false,
      timeZone: 'Asia/Tokyo',
    }) + ' JST';
  }

  function formatWeightsShort(weights) {
    if (!weights || typeof weights !== 'object') return '';
    const entries = Object.entries(weights)
      .filter(([, v]) => typeof v === 'number' && Number.isFinite(v))
      .map(([k, v]) => `${k.replace(/_/g, '-')}:${v.toFixed(2)}`);
    return entries.join(' ');
  }

  function statusTag(txt) {
    const s = String(txt || '未着手');
    let cls = '';
    if (s.includes('完了')) cls = 'ok';
    else if (s.includes('学習中') || s.includes('epoch')) cls = 'run';
    else if (s.includes('fail') || s.includes('error')) cls = 'err';
    return `<span class="tag ${cls}" title="${escapeHtml(s)}">${escapeHtml(s)}</span>`;
  }

  function renderLiveHero(statusData, metricsData) {
    const live = statusData.live_status || {};
    const ts = statusData.train_status || live.train_status || {};
    const tel = statusData.telemetry || {};
    const cfg = statusData.config || {};
    const parsed = tel.parsed_log || {};
    const gpu = tel.gpu || {};

    const healthState = tel.health_state || (live.running ? 'RUNNING' : 'IDLE');
    const stateClsMap = {
      RUNNING: 'running',
      STALE_DISCONNECTED: 'stale',
      STOPPED_ERROR: 'error',
      COMPLETED: 'completed',
      IDLE: 'idle',
    };
    const cls = stateClsMap[healthState] || 'idle';

    $('live-hero').className = `sheet hero-card state-${cls}`;
    $('hero-state-badge').className = `health-badge ${cls}`;
    $('hero-state-label').textContent = tel.health_label || healthState;
    $('hero-activity').textContent = tel.activity_label || ts.phase || '待機中';

    const hbStr = formatUtcToJstShort(tel.last_heartbeat_utc || live.timestamp || ts.updated_at);
    const ageLabel = tel.stale_age_label && tel.stale_age_label !== '-' ? ` (${tel.stale_age_label})` : '';
    $('hero-heartbeat').textContent = `最終同期: ${hbStr}${ageLabel}`;
    const activeNode = tel.gpu_node || live.gpu_node || '';
    const cfgNode = tel.configured_gpu_node || cfg.gpu_node || live.configured_gpu_node || 'auto';
    let nodeText = 'NODE: -';
    if (activeNode) {
      if (cfgNode && cfgNode !== 'auto' && cfgNode !== activeNode) {
        nodeText = `NODE: ${activeNode} (設定: ${cfgNode})`;
      } else if (cfgNode && cfgNode !== 'auto') {
        nodeText = `NODE: ${activeNode} (固定)`;
      } else {
        nodeText = `NODE: ${activeNode} (auto)`;
      }
    } else if (cfgNode) {
      nodeText = `NODE: ${cfgNode}`;
    }
    $('hero-node-badge').textContent = nodeText;
    $('hero-pid').textContent = `PID: ${ts.pid ?? live.pid ?? '-'}`;

    // GPU Gauges
    const util = typeof gpu.util_pct === 'number' ? Math.max(0, Math.min(100, gpu.util_pct)) : null;
    $('gauge-gpu-bar').style.width = util !== null ? `${util}%` : '0%';
    $('gauge-gpu-val').textContent = util !== null ? `${util.toFixed(0)}%` : '--%';

    const vramPct = typeof gpu.vram_pct === 'number' ? Math.max(0, Math.min(100, gpu.vram_pct)) : null;
    $('gauge-vram-bar').style.width = vramPct !== null ? `${vramPct}%` : '0%';
    $('gauge-vram-val').textContent = (gpu.vram_used_gb != null && gpu.vram_total_gb != null)
      ? `${gpu.vram_used_gb}/${gpu.vram_total_gb}G`
      : '-- / --G';

    const temp = typeof gpu.temp_c === 'number' ? gpu.temp_c : null;
    const tempPct = temp !== null ? Math.max(0, Math.min(100, (temp / 90) * 100)) : 0;
    $('gauge-temp-bar').style.width = `${tempPct}%`;
    $('gauge-temp-val').textContent = temp !== null ? `${temp.toFixed(0)}°C` : '--°C';

    // Real-time parsed log progress strip
    const stepBar = $('live-step-bar');
    const stepTrack = stepBar.parentElement;
    let pct = 0;
    let titleTxt = tel.phase_label || '待機中';
    let countTxt = '-';

    if (healthState === 'COMPLETED') {
      pct = 100;
      titleTxt = '全工程完了';
      countTxt = '100%';
    } else if (ts.phase === 'phase1_eval' || ts.phase === 'test_eval' || parsed.mode === 'eval') {
      const evalCount = Object.keys(parsed.eval_results || {}).length;
      pct = Math.min(100, Math.round((Math.max(1, evalCount) / MODEL_META.length) * 100));
      titleTxt = `${ts.phase === 'test_eval' ? 'Test' : 'Val'} TTA 評価 (${evalCount}/${MODEL_META.length} 完了)`;
      countTxt = parsed.model ? `現在: ${parsed.model}` : `${evalCount}/${MODEL_META.length}`;
    } else if (typeof parsed.step_pct === 'number' && parsed.step_pct < 100) {
      pct = parsed.step_pct;
      titleTxt = `${parsed.model || '-'} · Ep ${parsed.epoch || '-'}/${parsed.total_epochs || 10} ${parsed.stage || ''} (${parsed.resolution_px || '-'}px)`;
      countTxt = `${parsed.step ?? '-'} / ${parsed.total_steps ?? '-'} steps (${pct}%)`;
    } else if (parsed.last_epoch_summary) {
      pct = 100;
      titleTxt = parsed.last_epoch_summary;
      countTxt = parsed.peak_vram_gb ? `Peak VRAM ${parsed.peak_vram_gb} GB` : '完了';
    } else if (parsed.resume_ckpt) {
      pct = 25;
      titleTxt = `チェックポイント読込: ${parsed.resume_ckpt}`;
      countTxt = parsed.resume_size || '-';
    }

    stepBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    if (stepTrack) stepTrack.setAttribute('aria-valuenow', String(pct));
    $('live-step-title').textContent = titleTxt;
    $('live-step-count').textContent = countTxt;

    const epText = parsed.model
      ? `${parsed.model} · Ep${parsed.epoch ?? '-'}/${parsed.total_epochs ?? 10} (${parsed.resolution_px ?? '-'}px)`
      : (ts.current_model ? `${ts.current_model} · Ep${ts.current_epoch || 0}/${ts.total_epochs || 10}` : '-');
    $('pm-model-ep').textContent = epText;

    if (typeof parsed.live_loss === 'number' && typeof parsed.live_acc_pct === 'number') {
      $('pm-loss-acc').textContent = `loss ${parsed.live_loss.toFixed(3)} · ${parsed.live_acc_pct.toFixed(2)}%`;
    } else {
      $('pm-loss-acc').textContent = '-';
    }

    if (typeof parsed.last_epoch_val_acc === 'number') {
      const nllTxt = typeof parsed.last_epoch_val_nll === 'number' ? ` (NLL ${parsed.last_epoch_val_nll.toFixed(4)})` : '';
      $('pm-last-val').textContent = `${parsed.last_epoch_val_acc.toFixed(2)}%${nllTxt}`;
    } else if (parsed.last_epoch_summary) {
      $('pm-last-val').textContent = parsed.last_epoch_summary;
    } else {
      $('pm-last-val').textContent = '-';
    }

    const hists = (metricsData && metricsData.val_histories) || {};
    let topAcc = typeof tel.best_single_val_acc === 'number' ? tel.best_single_val_acc : null;
    let topName = tel.best_single_model || '';
    MODEL_META.forEach((m) => {
      const h = getModelHistory(hists, m);
      if (h && typeof h.best_valid_acc === 'number' && (topAcc === null || h.best_valid_acc > topAcc)) {
        topAcc = h.best_valid_acc;
        topName = m.shortName;
      }
    });
    $('pm-top-val').textContent = topAcc !== null ? `${topName} · ${(topAcc * 100).toFixed(2)}%` : '-';
  }

  function renderModelMiniGrid(statusData, metricsData) {
    const live = statusData.live_status || {};
    const ts = statusData.train_status || live.train_status || {};
    const ckpts = live.checkpoints || [];
    const ckptMap = {};
    ckpts.forEach((c) => { if (c && c.name) ckptMap[c.name] = c; });
    const hists = (metricsData && metricsData.val_histories) || {};
    const tsModels = ts.models || {};

    const activeName = ts.current_model || '';
    $('model-mini-grid').innerHTML = MODEL_META.map((m) => {
      const ck = ckptMap[m.shortName] || {};
      const tm = tsModels[m.shortName] || {};
      const histObj = getModelHistory(hists, m) || {};

      const bestVal = typeof histObj.best_valid_acc === 'number'
        ? histObj.best_valid_acc
        : (typeof tm.best_val_acc === 'number' ? tm.best_val_acc : null);
      const bestLoss = typeof histObj.best_valid_loss === 'number' ? histObj.best_valid_loss : null;
      const bestEp = histObj.best_epoch || tm.best_epoch;
      const valStr = bestVal !== null ? `${(bestVal * 100).toFixed(2)}%` : '--';
      const epStr = bestEp ? `@Ep${bestEp}` : '';
      const accTitle = bestLoss !== null ? `Val NLL ${bestLoss.toFixed(4)}` : '';

      const p1Raw = ck.phase1 || tm.phase1 || '未着手';
      const p1Label = p1Raw.includes('完了') || p1Raw === 'completed'
        ? (p1Raw.includes('推論済') ? 'P1+Val済' : 'P1済')
        : (p1Raw.includes('学習中') ? 'P1学習' : p1Raw);
      const p2Raw = ck.phase2 || tm.phase2 || '未着手';
      const p2Label = (p2Raw.includes('完了') || p2Raw === 'completed') ? '50k済' : (p2Raw === '未着手' ? '50k未' : p2Raw);

      const isActive = activeName === m.shortName;
      return `
        <article class="sheet model-mini-card ${isActive ? 'active' : ''}">
          <div class="model-mini-top">
            <span class="model-mini-name">${escapeHtml(m.shortName)}</span>
            <span class="model-mini-acc mono" title="${escapeHtml(accTitle)}">${escapeHtml(valStr)} <small class="muted">${escapeHtml(epStr)}</small></span>
          </div>
          <div class="model-mini-phases">
            ${statusTag(p1Label)}
            ${statusTag(p2Label)}
          </div>
        </article>
      `;
    }).join('');
  }

  function renderWatchdog(statusData) {
    const cfg = statusData.config || {};
    const tel = statusData.telemetry || {};
    const alertObj = statusData.latest_alert;

    const maxRec = cfg.max_auto_recoveries ?? 5;
    const execRec = cfg.auto_recoveries_executed ?? 0;
    $('watchdog-counter').textContent = `自動復旧: ${execRec} / ${maxRec}`;

    const activeEl = document.activeElement;
    if (activeEl !== $('chk-autorecover')) {
      $('chk-autorecover').checked = Boolean(cfg.auto_recover_enabled);
    }
    if (activeEl !== $('input-max-recoveries')) {
      $('input-max-recoveries').value = maxRec;
    }
    if (activeEl !== $('input-stale-sec')) {
      $('input-stale-sec').value = cfg.stale_threshold_sec ?? 240;
    }
    if (activeEl !== $('input-webhook-url')) {
      $('input-webhook-url').value = cfg.recovery_webhook_url || '';
    }
    if ($('select-gpu-node') && activeEl !== $('select-gpu-node')) {
      $('select-gpu-node').value = cfg.gpu_node || 'auto';
    }

    const note = $('watchdog-alert-note');
    if (tel.needs_recovery) {
      note.className = 'wd-note mono alert';
      note.textContent = `停止検知: ${tel.recovery_reason}`;
    } else if (alertObj && alertObj.timestamp) {
      note.className = 'wd-note mono muted';
      const tStr = formatUtcToJstShort(alertObj.timestamp);
      const recTxt = alertObj.auto_recovered ? `→ 自動復旧済み (${alertObj.recovery_command_id || ''})` : '→ 通知済み';
      note.textContent = `直近アラート (${tStr}): ${alertObj.health_state || '-'} ${recTxt}`;
    } else {
      note.className = 'wd-note mono muted';
      note.textContent = cfg.auto_recover_enabled
        ? 'Watchdog 有効 · 停止時は force_retrain=false で自動再開します'
        : '正常監視中 · 停止時はボタンまたは自動復旧で再開可能';
    }
  }

  function renderCommands(cmdData) {
    const cmds = (cmdData && cmdData.commands) || [];
    $('cmd-active-count').textContent = `${cmds.length} 件`;
    if (!cmds.length) {
      $('command-history-body').innerHTML = '<tr><td colspan="4" class="empty-cell">コマンド履歴はまだありません</td></tr>';
      return;
    }
    $('command-history-body').innerHTML = cmds.slice(0, 15).map((c) => {
      const st = c.status || 'pending';
      let cls = '';
      if (st === 'completed') cls = 'ok';
      else if (st === 'running') cls = 'run';
      else if (st === 'pending') cls = 'warn';
      else if (st === 'failed') cls = 'err';
      const ts = formatUtcToJstShort(c.created_at).replace(' JST', '');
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

  function pickBestEntry(summaryMap) {
    if (!summaryMap || typeof summaryMap !== 'object') return null;
    let best = null;
    for (const [k, v] of Object.entries(summaryMap)) {
      if (!v || typeof v.acc !== 'number') continue;
      if (!best) {
        best = Object.assign({ method: k }, v);
        continue;
      }
      const hasNll = typeof v.nll === 'number' && typeof best.nll === 'number';
      if (hasNll) {
        if (v.nll < best.nll || (v.nll === best.nll && v.acc > best.acc)) {
          best = Object.assign({ method: k }, v);
        }
      } else if (v.acc > best.acc) {
        best = Object.assign({ method: k }, v);
      }
    }
    return best;
  }

  function renderResultsKpis(statusData, metricsData) {
    const live = statusData.live_status || {};
    const fs = metricsData.final_summary || live.final_summary || {};
    const opt = metricsData.ensemble_opt_summary || {};
    const frozen = metricsData.v5_frozen_ensemble || {};
    const s5 = metricsData.v5_stage5_report || {};

    const s5Test = (s5.test_result && typeof s5.test_result.acc === 'number') ? s5.test_result : null;
    const bestTest = s5Test
      || ((opt.best_test_result && typeof opt.best_test_result.acc === 'number') ? opt.best_test_result : null)
      || pickBestEntry(fs.test_ensemble);

    if (bestTest) {
      $('kpi-test-acc').textContent = `${(bestTest.acc * 100).toFixed(2)}%`;
      const methodTxt = bestTest.method || 'Stage 5 Sealed Test';
      const errTxt = bestTest.errors !== undefined ? `誤分類 ${bestTest.errors}/${bestTest.total || 10000}` : '誤分類 -';
      const nllTxt = typeof bestTest.nll === 'number' ? ` · NLL ${Number(bestTest.nll).toFixed(4)}` : '';
      $('kpi-test-sub').textContent = `${methodTxt} · ${errTxt}${nllTxt}`;
    } else if (opt.test_sealed || frozen.test_sealed) {
      $('kpi-test-acc').textContent = '封印中';
      $('kpi-test-sub').textContent = '封印中 (Stage 5 実行までゼロテストリーク)';
    } else {
      $('kpi-test-acc').textContent = '--';
      $('kpi-test-sub').textContent = '最終テスト未実行/実行中';
    }

    const optOof = (opt.best_oof_val_result && typeof opt.best_oof_val_result.acc === 'number')
      ? Object.assign({ method: opt.best_val_method || 'Nested-CV OOF' }, opt.best_oof_val_result)
      : null;
    const bestVal = pickBestEntry(fs.val_ensemble) || optOof;
    if (bestVal) {
      $('kpi-val-acc').textContent = `${(bestVal.acc * 100).toFixed(2)}%`;
      const nllTxt = typeof bestVal.nll === 'number' ? ` · NLL ${Number(bestVal.nll).toFixed(4)}` : '';
      $('kpi-val-sub').textContent = `${bestVal.method} · 誤分類 ${bestVal.errors ?? '-'}/${bestVal.total || 5000}${nllTxt}`;
    } else {
      $('kpi-val-acc').textContent = '--';
      $('kpi-val-sub').textContent = 'Phase 1 / Nested-CV アンサンブル集計待ち';
    }

    const hists = metricsData.val_histories || {};
    let topAcc = null;
    let topLoss = null;
    let topName = '';
    let topEp = '';
    MODEL_META.forEach((m) => {
      const h = getModelHistory(hists, m);
      if (!h || typeof h.best_valid_acc !== 'number') return;
      const loss = typeof h.best_valid_loss === 'number' ? h.best_valid_loss : null;
      const betterByLoss = loss !== null && topLoss !== null
        ? (loss < topLoss || (loss === topLoss && h.best_valid_acc > topAcc))
        : (topAcc === null || h.best_valid_acc > topAcc);
      if (betterByLoss) {
        topAcc = h.best_valid_acc;
        topLoss = loss;
        topName = m.shortName;
        topEp = h.best_epoch || '-';
      }
    });
    if (topAcc !== null) {
      $('kpi-single-best').textContent = `${(topAcc * 100).toFixed(2)}%`;
      const lossTxt = topLoss !== null ? ` · NLL ${topLoss.toFixed(4)}` : '';
      $('kpi-single-sub').textContent = `${topName} @ Ep${topEp}${lossTxt}`;
    } else {
      $('kpi-single-best').textContent = '--';
      $('kpi-single-sub').textContent = '学習履歴待ち';
    }

    const ov = (opt.best_oof_val_result && typeof opt.best_oof_val_result.acc === 'number')
      ? Object.assign({ method: opt.best_val_method || 'Nested-CV Cal+Reg' }, opt.best_oof_val_result)
      : ((opt.best_val_result && typeof opt.best_val_result.acc === 'number') ? opt.best_val_result : null);
    if (ov) {
      const oofVal = typeof ov.oof_acc === 'number' ? ` · OOF ${(ov.oof_acc * 100).toFixed(2)}%` : '';
      const wText = formatWeightsShort(frozen.weights || opt.weights || ov.weights);
      $('kpi-opt-val').textContent = `${(ov.acc * 100).toFixed(2)}%`;
      $('kpi-opt-sub').textContent = `${ov.method || 'Nested-CV'}${oofVal} · NLL ${Number(ov.nll || 0).toFixed(4)}${wText ? ` · ${wText}` : ''}`;
    } else if (frozen && Array.isArray(frozen.models) && frozen.models.length) {
      const wText = formatWeightsShort(frozen.weights);
      $('kpi-opt-val').textContent = '凍結済';
      $('kpi-opt-sub').textContent = `${frozen.best_val_method || 'Frozen v5'}${wText ? ` · ${wText}` : ''}`;
    } else {
      $('kpi-opt-val').textContent = '--';
      $('kpi-opt-sub').textContent = '「Nested-CV最適化」で探索可能';
    }
  }

  function renderEpochChart(metricsData) {
    const container = $('svg-epoch-chart');
    const hists = metricsData.val_histories || {};
    const series = [];

    MODEL_META.forEach((m) => {
      const hObj = getModelHistory(hists, m);
      const hist = hObj && hObj.history;
      if (!hist) return;
      const arr = state.chartMetric === 'acc' ? hist.valid_acc : hist.valid_loss;
      if (!Array.isArray(arr) || arr.length === 0) return;
      const vals = arr.map((v) => state.chartMetric === 'acc' ? v * 100 : v);
      series.push({ name: m.shortName, color: m.color, vals });
    });

    if (series.length === 0) {
      container.innerHTML = '<p class="empty-cell">モデル履歴 (`*_history.json`) が届くと曲線を描画します</p>';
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
    const H = 200;
    const padL = 48;
    const padR = 14;
    const padT = 12;
    const padB = 24;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const xPos = (idx) => padL + (maxEpochs <= 1 ? 0 : (idx / (maxEpochs - 1)) * plotW);
    const yPos = (val) => padT + (1 - (val - minY) / (maxY - minY)) * plotH;

    let gridSvg = '';
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const yVal = minY + (1 - frac) * (maxY - minY);
      const y = padT + frac * plotH;
      const label = state.chartMetric === 'acc' ? `${yVal.toFixed(2)}%` : yVal.toFixed(3);
      gridSvg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e2dfd5" stroke-width="1" />`;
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
        linesSvg += `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(v).toFixed(1)}" r="3.1" fill="${s.color}" />`;
      });
    });

    const legendHtml = series.map((s) =>
      `<span class="legend-item"><span class="legend-swatch" style="background:${s.color}"></span>${escapeHtml(s.name)}</span>`
    ).join('');

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Validation curve chart">
        ${gridSvg}
        ${linesSvg}
      </svg>
      <div class="chart-legend">${legendHtml}</div>
    `;
  }

  function renderEnsembleTable(metricsData, statusData) {
    const fs = metricsData.final_summary || (statusData.live_status || {}).final_summary || {};
    const opt = metricsData.ensemble_opt_summary || {};
    const frozen = metricsData.v5_frozen_ensemble || {};
    const s5 = metricsData.v5_stage5_report || {};
    const valMap = fs.val_ensemble || {};
    const testMap = fs.test_ensemble || {};

    const rows = [];
    if (s5.test_result && typeof s5.test_result.acc === 'number') {
      const st = s5.test_result;
      const ov = opt.best_oof_val_result || opt.best_val_result || null;
      const wText = formatWeightsShort(frozen.weights || opt.weights);
      rows.push(`
        <tr>
          <td>
            <span class="tag ok">Stage 5</span> ${escapeHtml(st.method || 'Stage 5 Sealed Test')}
            ${wText ? `<div class="opt-weights">${escapeHtml(wText)}</div>` : ''}
          </td>
          <td class="num">${ov && typeof ov.acc === 'number' ? `${(ov.acc * 100).toFixed(2)}%` : '-'}</td>
          <td class="num"><strong>${(st.acc * 100).toFixed(2)}%</strong></td>
          <td class="num">${st.errors ?? '-'} / ${st.total ?? 10000}</td>
          <td class="num">${typeof st.nll === 'number' ? Number(st.nll).toFixed(4) : '-'}</td>
        </tr>
      `);
    }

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
      const bestValMethod = opt.best_val_method || (opt.best_val_result && opt.best_val_result.method) || '';
      const bestValTta = opt.best_tta || opt.best_val_tta || '';
      for (const [ttaKey, ttaEntry] of Object.entries(opt.by_tta)) {
        const methods = ttaEntry.methods || {};
        for (const [mk, mv] of Object.entries(methods)) {
          if (!mk.includes('(Val-Opt') && !mk.includes('Nested-CV')) continue;
          const ttaMatch = !bestValTta || ttaKey === bestValTta || ttaEntry.tta_label === bestValTta || ttaEntry.label === bestValTta || mk.includes(bestValTta);
          const isAdopted = Boolean(bestValMethod && (mk === bestValMethod || bestValMethod.endsWith(mk)) && ttaMatch);
          const weightsObj = mv.weights || ttaEntry.weights || (isAdopted ? opt.weights : null);
          const weightsText = formatWeightsShort(weightsObj);
          const valAccStr = mv.val ? `${(mv.val.acc * 100).toFixed(2)}%` : '-';
          const oofValAcc = (mv.oof_val && typeof mv.oof_val.acc === 'number')
            ? mv.oof_val.acc
            : (mv.val && typeof mv.val.oof_acc === 'number' ? mv.val.oof_acc : null);
          const oofNll = (mv.oof_val && typeof mv.oof_val.nll === 'number') ? mv.oof_val.nll : null;
          const oofAccStr = oofValAcc !== null
            ? `<div class="opt-weights">OOF ${(oofValAcc * 100).toFixed(2)}%${oofNll !== null ? ` · NLL ${Number(oofNll).toFixed(4)}` : ''}</div>`
            : '';
          const adoptedTag = isAdopted ? '<span class="opt-badge">採用</span>' : '';
          const sealedBadge = opt.test_sealed ? '<span class="muted">封印中 (Stage 5)</span>' : '-';
          const testAccCell = mv.test ? `<strong>${(mv.test.acc * 100).toFixed(2)}%</strong>` : sealedBadge;
          const testErrCell = mv.test ? `${mv.test.errors} / ${mv.test.total}` : sealedBadge;
          const testNllCell = mv.test
            ? Number(mv.test.nll).toFixed(4)
            : (oofNll !== null ? `<span class="muted" title="OOF/Val NLL">OOF ${Number(oofNll).toFixed(4)}</span>` : '-');
          const tagLabel = mk.includes('Nested-CV') ? 'Nested-CV' : 'Val-Opt';
          rows.push(`
            <tr>
              <td>
                <span class="tag ok">${tagLabel}</span> ${escapeHtml(mk)}${adoptedTag}
                ${weightsText ? `<div class="opt-weights">${escapeHtml(weightsText)}</div>` : ''}
              </td>
              <td class="num">${valAccStr}${oofAccStr}</td>
              <td class="num">${testAccCell}</td>
              <td class="num">${testErrCell}</td>
              <td class="num">${testNllCell}</td>
            </tr>
          `);
        }
      }
    }

    $('ensemble-table-body').innerHTML = rows.length
      ? rows.join('')
      : '<tr><td colspan="5" class="empty-cell">評価完了後に表示されます</td></tr>';
  }

  function renderDetailPanel(metricsData, statusData) {
    const fs = metricsData.final_summary || (statusData.live_status || {}).final_summary || {};
    const opt = metricsData.ensemble_opt_summary || {};
    const s5 = metricsData.v5_stage5_report || {};
    const hists = metricsData.val_histories || {};
    const singleTest = fs.single_model_test || s5.single_model_test || {};
    const parsedEval = ((statusData.telemetry || {}).parsed_log || {}).eval_results || {};

    $('detail-model-body').innerHTML = MODEL_META.map((m) => {
      const hObj = getModelHistory(hists, m) || {};
      const ev = parsedEval[m.shortName] || {};
      const evVal = ev.val || {};
      const st = singleTest[m.shortName] || {};

      const epBest = typeof hObj.best_valid_acc === 'number'
        ? `${(hObj.best_valid_acc * 100).toFixed(2)}% (Ep${hObj.best_epoch || '-'})`
        : '-';
      const v1 = evVal.single ? `${evVal.single.acc_pct.toFixed(2)}%` : '-';
      const v2 = evVal.tta2 ? `${evVal.tta2.acc_pct.toFixed(2)}%` : '-';
      const v8 = evVal.tta8 ? `${evVal.tta8.acc_pct.toFixed(2)}%` : '-';
      const t8 = typeof st.tta8_acc === 'number'
        ? `${(st.tta8_acc * 100).toFixed(2)}%`
        : (typeof st.acc === 'number'
          ? `${(st.acc * 100).toFixed(2)}%`
          : (ev.test && ev.test.tta8 ? `${ev.test.tta8.acc_pct.toFixed(2)}%` : (opt.test_sealed ? '封印中 (Stage 5)' : '-')));

      return `
        <tr>
          <td><strong>${escapeHtml(m.shortName)}</strong></td>
          <td class="num">${escapeHtml(epBest)}</td>
          <td class="num">${escapeHtml(v1)}</td>
          <td class="num">${escapeHtml(v2)}</td>
          <td class="num">${escapeHtml(v8)}</td>
          <td class="num"><strong>${escapeHtml(t8)}</strong></td>
        </tr>
      `;
    }).join('');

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

  async function renderPlots(plotNames) {
    const gallery = $('plots-gallery');
    if (!Array.isArray(plotNames) || plotNames.length === 0) {
      state.plotBlobMap.forEach((u) => URL.revokeObjectURL(u));
      state.plotBlobMap.clear();
      gallery.innerHTML = '<p class="empty-cell">グラフが GCS に同期されるとここに表示されます</p>';
      return;
    }

    const nextSet = new Set(plotNames);
    for (const [k, u] of state.plotBlobMap.entries()) {
      if (!nextSet.has(k)) {
        URL.revokeObjectURL(u);
        state.plotBlobMap.delete(k);
      }
    }

    const cards = [];
    for (const name of plotNames) {
      let url = state.plotBlobMap.get(name);
      if (!url) {
        try {
          const headers = state.apiKey ? { Authorization: `Bearer ${state.apiKey}` } : {};
          const resp = await fetch(`/api/plots/${encodeURIComponent(name)}`, { headers });
          if (!resp.ok) continue;
          const blob = await resp.blob();
          url = URL.createObjectURL(blob);
          state.plotBlobMap.set(name, url);
        } catch (_) {
          continue;
        }
      }
      cards.push(`
        <figure class="plot-card" data-plot-name="${escapeHtml(name)}" data-plot-url="${url}" tabindex="0" role="button" aria-label="${escapeHtml(name)} を拡大">
          <img src="${url}" alt="${escapeHtml(name)}" loading="lazy" />
          <figcaption class="plot-caption">${escapeHtml(name)}</figcaption>
        </figure>
      `);
    }
    gallery.innerHTML = cards.length ? cards.join('') : '<p class="empty-cell">グラフの取得に失敗しました</p>';
  }

  function renderIntegrationModal(statusData) {
    const origin = window.location.origin;
    const keyHint = state.apiKey ? state.apiKey : '<YOUR_DASHBOARD_API_KEY>';
    $('code-openapi-url').textContent = `${origin}/openapi.json`;
    $('code-curl-example').textContent = `curl -s -X POST -H "Authorization: Bearer ${keyHint}" -H "Content-Type: application/json" -d '{"auto_enqueue":true}' "${origin}/api/watchdog/check" | jq .`;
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
    const tel = (statusData && statusData.telemetry) || {};
    $('code-muse-prompt').textContent = tel.muse_recovery_prompt || (
      'cifar10-cloud-lab MCP の check_and_recover(auto_enqueue=true) を実行し、学習が停止していれば force_retrain=false で再開してください。'
    );
  }

  async function refreshAll() {
    setConnStatus('更新中…', '');
    try {
      const [statusData, metricsData, cmdData] = await Promise.all([
        apiFetch('/api/status'),
        apiFetch('/api/metrics'),
        apiFetch('/api/commands?limit=15'),
      ]);
      state.lastStatus = statusData;
      state.lastMetrics = metricsData;

      renderLiveHero(statusData, metricsData);
      renderModelMiniGrid(statusData, metricsData);
      renderWatchdog(statusData);
      renderCommands(cmdData);

      const logLines = statusData.log_tail || [];
      $('log-line-meta').textContent = `${logLines.length} lines`;
      const logEl = $('train-log-pre');
      logEl.textContent = logLines.join('\n') || 'ログはまだ同期されていません。';
      if ($('chk-follow-log').checked) {
        logEl.scrollTop = logEl.scrollHeight;
      }

      renderResultsKpis(statusData, metricsData);
      renderEpochChart(metricsData);
      renderEnsembleTable(metricsData, statusData);
      renderDetailPanel(metricsData, statusData);
      renderIntegrationModal(statusData);
      await renderPlots(metricsData.plots || []);

      const nowStr = new Date().toLocaleTimeString('ja-JP', { hour12: false });
      setConnStatus(`接続 (${nowStr})`, 'ok');
    } catch (err) {
      setConnStatus(err.message || '接続エラー', 'err');
    }
  }

  function selectedModels() {
    return Array.from(document.querySelectorAll('input[name="target-model"]:checked')).map((el) => el.value);
  }

  function selectedGpuNode() {
    return ($('select-gpu-node') && $('select-gpu-node').value) || 'auto';
  }

  async function sendCommand(action, params = {}, source = 'web') {
    const cmd = await apiFetch('/api/commands', {
      method: 'POST',
      body: JSON.stringify({ action, params, source }),
    });
    showToast(`コマンド投入: ${cmd.action} (${cmd.id})`, 'ok');
    const cmdData = await apiFetch('/api/commands?limit=15');
    renderCommands(cmdData);
    return cmd;
  }

  function openModal(id) {
    const el = $(id);
    if (el) el.classList.remove('hidden');
  }

  function closeAllModals() {
    document.querySelectorAll('.modal').forEach((m) => m.classList.add('hidden'));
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
          description: 'Get live GPU status, parsed train.log telemetry, and watchdog config.',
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
          name: 'check_and_recover',
          description: 'Detect stall/disconnect and safely re-enqueue training from checkpoints when auto_enqueue=true.',
          inputSchema: {
            type: 'object',
            properties: {
              auto_enqueue: { type: 'boolean' },
            },
          },
          execute: async (input) => apiFetch('/api/watchdog/check', {
            method: 'POST',
            body: JSON.stringify({ auto_enqueue: Boolean(input && input.auto_enqueue), source: 'webmcp' }),
          }),
        },
        {
          name: 'enqueue_training_command',
          description: 'Queue a remote v5 training/stage/optimization/stop command for the GCP daemon.',
          inputSchema: {
            type: 'object',
            properties: {
              action: {
                type: 'string',
                enum: [
                  'run_stage0', 'run_stage1', 'run_stage2', 'run_stage3', 'run_stage4', 'run_stage5',
                  'start_phase1', 'start_phase2', 'retrain_models', 'optimize_ensemble',
                  'pull_artifacts', 'switch_node', 'self_update', 'stop',
                ],
              },
              models: { type: 'array', items: { type: 'string' } },
              folds: { type: 'array', items: { type: 'integer' } },
              cv_models: { type: 'array', items: { type: 'string' } },
              unified_224: { type: 'boolean' },
              convnext_final_size: { type: 'integer' },
              norm_mode: { type: 'string', enum: ['pretrained', 'imagenet', 'cifar10'] },
              no_fold_perturb: { type: 'boolean' },
              confirm_final_test: { type: 'boolean' },
              allow_rerun_stage5: { type: 'boolean' },
              source: { type: 'string', enum: ['auto', 'oof50k', 'val5k', 'legacy'] },
              force_retrain: { type: 'boolean' },
              gpu_node: { type: 'string' },
              restart: { type: 'boolean' },
              force_restart: { type: 'boolean' },
            },
            required: ['action'],
          },
          execute: async (input) => {
            const payload = {};
            const keys = [
              'models', 'folds', 'cv_models', 'unified_224', 'convnext_final_size',
              'norm_mode', 'no_fold_perturb', 'confirm_final_test', 'allow_rerun_stage5',
              'source', 'force_retrain', 'gpu_node', 'restart', 'force_restart',
            ];
            keys.forEach((k) => {
              if (input && input[k] !== undefined) payload[k] = input[k];
            });
            return sendCommand(input.action, payload, 'webmcp');
          },
        },
      ];
      tools.forEach((t) => navigator.modelContext.registerTool(t));
      badge.textContent = `WebMCP: ${tools.length} ツール登録済み`;
    } catch (e) {
      badge.textContent = `WebMCP: 登録失敗 (${e.message})`;
    }
  }

  function bindEvents() {
    $('tab-btn-live').addEventListener('click', () => switchTab('live'));
    $('tab-btn-results').addEventListener('click', () => switchTab('results'));

    $('auth-form').addEventListener('submit', async (ev) => {
      ev.preventDefault();
      state.apiKey = $('input-api-key').value.trim();
      localStorage.setItem(STORAGE_KEY, state.apiKey);
      $('auth-banner').classList.add('hidden');
      renderIntegrationModal(state.lastStatus);
      await refreshAll();
    });

    $('btn-change-key').addEventListener('click', () => {
      $('input-api-key').value = state.apiKey;
      $('auth-banner').classList.toggle('hidden');
    });

    $('btn-refresh').addEventListener('click', refreshAll);

    $('toggle-autorefresh').addEventListener('change', (ev) => {
      clearInterval(state.refreshTimer);
      if (ev.target.checked) {
        state.refreshTimer = setInterval(refreshAll, REFRESH_INTERVAL_MS);
      } else {
        state.refreshTimer = null;
      }
    });

    $('btn-chart-acc').addEventListener('click', () => {
      state.chartMetric = 'acc';
      $('btn-chart-acc').classList.add('active');
      $('btn-chart-acc').setAttribute('aria-pressed', 'true');
      $('btn-chart-nll').classList.remove('active');
      $('btn-chart-nll').setAttribute('aria-pressed', 'false');
      if (state.lastMetrics) renderEpochChart(state.lastMetrics);
    });

    $('btn-chart-nll').addEventListener('click', () => {
      state.chartMetric = 'nll';
      $('btn-chart-nll').classList.add('active');
      $('btn-chart-nll').setAttribute('aria-pressed', 'true');
      $('btn-chart-acc').classList.remove('active');
      $('btn-chart-acc').setAttribute('aria-pressed', 'false');
      if (state.lastMetrics) renderEpochChart(state.lastMetrics);
    });

    $('btn-detail-models').addEventListener('click', () => {
      state.detailPane = 'models';
      $('btn-detail-models').classList.add('active');
      $('btn-detail-classes').classList.remove('active');
      $('detail-models-pane').classList.remove('hidden');
      $('detail-classes-pane').classList.add('hidden');
    });

    $('btn-detail-classes').addEventListener('click', () => {
      state.detailPane = 'classes';
      $('btn-detail-classes').classList.add('active');
      $('btn-detail-models').classList.remove('active');
      $('detail-classes-pane').classList.remove('hidden');
      $('detail-models-pane').classList.add('hidden');
    });

    // Operations Panel Actions
    if ($('btn-run-stage') && $('select-v5-stage')) {
      $('btn-run-stage').addEventListener('click', () => {
        const stageAction = $('select-v5-stage').value || 'run_stage1';
        const payload = {
          models: selectedModels(),
          force_retrain: $('chk-force-retrain').checked,
          gpu_node: selectedGpuNode(),
        };
        if (stageAction === 'run_stage5') {
          if (
            !window.confirm(
              'Stage 5（封印済み Test 10,000 枚の最終 1 回評価）を実行しますか？\n'
              + '※v5_frozen_ensemble.json の確定後に 1 度だけ実行してください（ゼロテストリーク規定）。',
            )
          ) {
            return;
          }
          payload.confirm_final_test = true;
        }
        sendCommand(stageAction, payload).catch((e) => showToast(e.message, 'err'));
      });
    }

    $('btn-start-phase2').addEventListener('click', () =>
      sendCommand('start_phase2', { models: selectedModels(), gpu_node: selectedGpuNode() }).catch((e) => showToast(e.message, 'err')));

    $('btn-start-phase1').addEventListener('click', () =>
      sendCommand('start_phase1', { models: selectedModels(), force_retrain: $('chk-force-retrain').checked, gpu_node: selectedGpuNode() }).catch((e) => showToast(e.message, 'err')));

    $('btn-retrain-models').addEventListener('click', () =>
      sendCommand('retrain_models', { models: selectedModels(), force_retrain: $('chk-force-retrain').checked, gpu_node: selectedGpuNode() }).catch((e) => showToast(e.message, 'err')));

    $('btn-optimize-ensemble').addEventListener('click', () =>
      sendCommand('optimize_ensemble', { gpu_node: selectedGpuNode() }).catch((e) => showToast(e.message, 'err')));

    $('btn-pull-artifacts').addEventListener('click', () =>
      sendCommand('pull_artifacts', { gpu_node: selectedGpuNode() }).catch((e) => showToast(e.message, 'err')));

    if ($('select-gpu-node')) {
      $('select-gpu-node').addEventListener('change', async () => {
        const node = selectedGpuNode();
        try {
          const updated = await apiFetch('/api/config', {
            method: 'PUT',
            body: JSON.stringify({ gpu_node: node }),
          });
          showToast(`GPUノード設定を保存 (${updated.gpu_node || node})`, 'ok');
          await refreshAll();
        } catch (err) {
          showToast(`ノード設定エラー: ${err.message}`, 'err');
        }
      });
    }

    if ($('btn-switch-node')) {
      $('btn-switch-node').addEventListener('click', () => {
        const node = selectedGpuNode();
        const st = state.lastStatus;
        const isRunning = Boolean(
          (st && st.telemetry && st.telemetry.health_state === 'RUNNING')
          || (st && st.live_status && st.live_status.running)
          || ($('hero-state-badge') && $('hero-state-badge').classList.contains('running'))
        );
        if (
          isRunning
          && !window.confirm(
            `GPUノードを「${node}」へ切り替えますか？\n現在の接続トンネルは切断されます（ノード別のチェックポイントは保持されます）。`,
          )
        ) {
          return;
        }
        sendCommand('switch_node', { gpu_node: node }).catch((e) => showToast(e.message, 'err'));
      });
    }

    if ($('btn-self-update')) {
      $('btn-self-update').addEventListener('click', () => {
        const st = state.lastStatus;
        const isRunning = Boolean(
          (st && st.telemetry && st.telemetry.health_state === 'RUNNING')
          || (st && st.live_status && st.live_status.running)
          || ($('hero-state-badge') && $('hero-state-badge').classList.contains('running'))
        );
        const msg = isRunning
          ? 'cifar10-controller で git pull とデーモン自動再起動を実行しますか？\n※現在学習中のため、更新時に接続トンネルが一時切断されます。'
          : 'cifar10-controller で git pull とデーモン自動再起動を実行しますか？';
        if (!window.confirm(msg)) {
          return;
        }
        sendCommand('self_update', { restart: true }).catch((e) => showToast(e.message, 'err'));
      });
    }

    $('btn-stop-training').addEventListener('click', () => {
      if (window.confirm('実行中の学習プロセスを安全に停止しますか？（チェックポイントは保持されます）')) {
        sendCommand('stop', {}).catch((e) => showToast(e.message, 'err'));
      }
    });

    // Watchdog & Muse Recovery Actions
    $('btn-save-watchdog').addEventListener('click', async () => {
      try {
        const updated = await apiFetch('/api/config', {
          method: 'PUT',
          body: JSON.stringify({
            auto_recover_enabled: $('chk-autorecover').checked,
            max_auto_recoveries: Number($('input-max-recoveries').value || 5),
            stale_threshold_sec: Number($('input-stale-sec').value || 240),
            recovery_webhook_url: $('input-webhook-url').value.trim(),
          }),
        });
        showToast(`Watchdog設定を保存 (auto=${updated.auto_recover_enabled}, 上限=${updated.max_auto_recoveries})`, 'ok');
        await refreshAll();
      } catch (err) {
        showToast(`設定エラー: ${err.message}`, 'err');
      }
    });

    $('btn-test-webhook').addEventListener('click', async () => {
      try {
        const res = await apiFetch('/api/watchdog/test-webhook', {
          method: 'POST',
          body: JSON.stringify({ webhook_url: $('input-webhook-url').value.trim() }),
        });
        if (res.ok) {
          showToast(`Webhook テスト送信成功 (${res.detail})`, 'ok');
        } else {
          showToast(`Webhook 送信失敗: ${res.detail}`, 'err');
        }
      } catch (err) {
        showToast(`Webhook エラー: ${err.message}`, 'err');
      }
    });

    $('btn-watchdog-recover').addEventListener('click', async () => {
      try {
        const res = await apiFetch('/api/watchdog/check', {
          method: 'POST',
          body: JSON.stringify({ auto_enqueue: true, source: 'web-watchdog' }),
        });
        const tel = res.telemetry || {};
        if (res.enqueued_command) {
          showToast(`停止検知 → 再開コマンド投入: ${res.enqueued_command.action} (${res.enqueued_command.id})`, 'ok');
          await refreshAll();
        } else if (!tel.needs_recovery) {
          showToast(`復旧不要です (${tel.health_label}: ${tel.activity_label})`, 'ok');
        } else {
          showToast(`停止中ですがクールダウンまたは保留コマンド待機中 (${tel.recovery_reason})`, 'err');
        }
      } catch (err) {
        showToast(`復旧チェック失敗: ${err.message}`, 'err');
      }
    });

    $('btn-copy-muse-prompt').addEventListener('click', async () => {
      const promptTxt = (state.lastStatus && state.lastStatus.telemetry && state.lastStatus.telemetry.muse_recovery_prompt)
        || $('code-muse-prompt').textContent;
      try {
        await navigator.clipboard.writeText(promptTxt);
        showToast('Muse 向け状況・自動再始動プロンプトをコピーしました', 'ok');
      } catch (_) {
        openModal('modal-muse');
        showToast('コピーできなかったためモーダルを開きました', 'err');
      }
    });

    // Modals & Lightbox
    $('btn-open-muse').addEventListener('click', () => {
      renderIntegrationModal(state.lastStatus);
      openModal('modal-muse');
    });

    document.querySelectorAll('[data-close-modal]').forEach((el) => {
      el.addEventListener('click', closeAllModals);
    });

    document.addEventListener('keydown', (ev) => {
      if (ev.key === 'Escape') closeAllModals();
    });

    $('plots-gallery').addEventListener('click', (ev) => {
      const card = ev.target.closest('.plot-card');
      if (!card) return;
      $('modal-plot-title').textContent = card.dataset.plotName || 'plot.png';
      $('lightbox-img').src = card.dataset.plotUrl || '';
      openModal('modal-plot');
    });

    $('plots-gallery').addEventListener('keydown', (ev) => {
      if (ev.key !== 'Enter' && ev.key !== ' ') return;
      const card = ev.target.closest('.plot-card');
      if (!card) return;
      ev.preventDefault();
      $('modal-plot-title').textContent = card.dataset.plotName || 'plot.png';
      $('lightbox-img').src = card.dataset.plotUrl || '';
      openModal('modal-plot');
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
    switchTab(state.activeTab);
    bindEvents();
    registerWebMcpTools();
    renderIntegrationModal(null);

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
    state.refreshTimer = setInterval(refreshAll, REFRESH_INTERVAL_MS);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
