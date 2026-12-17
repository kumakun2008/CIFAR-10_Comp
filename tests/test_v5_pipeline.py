#!/usr/bin/env python3
"""Comprehensive offline verification tests for the CIFAR-10 v5 pipeline."""

from __future__ import annotations

import ast
import datetime
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import optimize_ensemble  # noqa: E402
from web.app import analyzer, log_parser, mcp, store as store_mod  # noqa: E402

try:
    from fastapi import HTTPException  # noqa: E402
    from web.app import main as web_main  # noqa: E402
except ImportError:  # pragma: no cover
    HTTPException = None
    web_main = None


def _probs_from_logits(logits: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for row in logits:
        m = max(row)
        exps = [math.exp(v - m) for v in row]
        s = sum(exps) or 1.0
        out.append([e / s for e in exps])
    return out


class TestOptimizeEnsembleV5(unittest.TestCase):
    """Spec Section 4.6 Nested 5-Fold CV, calibration, pruning, and zero test leakage."""

    def test_fit_temperature_wide_bounds_under_and_over_confident(self) -> None:
        n_classes = 10
        y = [i % n_classes for i in range(100)]

        # Under-confident logits: uniform moderate positive margin on true class
        # Temperature < 0.75 (pushed down toward 0.3) sharply reduces NLL.
        under_logits = [
            [1.8 if c == yi else 0.0 for c in range(n_classes)]
            for yi in y
        ]
        t_under = optimize_ensemble.fit_temperature(under_logits, y, bounds=(0.3, 3.0))
        self.assertGreaterEqual(t_under, 0.299)
        self.assertLess(t_under, 0.75)

        # Over-confident mixed logits: 60% strongly right (+6), 40% strongly wrong (+6)
        # Softening with T > 2.0 (toward 3.0) cuts wrong-sample NLL dramatically.
        over_logits: list[list[float]] = []
        for idx, yi in enumerate(y):
            row = [0.0] * n_classes
            if idx % 5 in (0, 1, 2):
                row[yi] = 6.0
            else:
                row[(yi + 1) % n_classes] = 6.0
            over_logits.append(row)
        t_over = optimize_ensemble.fit_temperature(over_logits, y, bounds=(0.3, 3.0))
        self.assertGreater(t_over, 2.0)
        self.assertLessEqual(t_over, 3.001)

    def test_nested_cv_weights_pruning_cap_and_nll_gain(self) -> None:
        rng = random.Random(42)
        n_classes = 10
        n_samples = 150
        y = [i % n_classes for i in range(n_samples)]

        strong_a: list[list[float]] = []
        compl_b: list[list[float]] = []
        noisy_bad: list[list[float]] = []

        for idx, yi in enumerate(y):
            # Model A: 95% accurate, modest error on idx % 20 == 0
            row_a = [rng.uniform(-0.2, 0.2) for _ in range(n_classes)]
            if idx % 20 == 0:
                row_a[(yi + 1) % n_classes] = 2.6
                row_a[yi] = 0.2
            else:
                row_a[yi] = 4.5
            strong_a.append(row_a)

            # Model B: 88% accurate, complementary on idx % 20 == 0, misses idx % 9 == 4
            row_b = [rng.uniform(-0.2, 0.2) for _ in range(n_classes)]
            if idx % 9 == 4 and idx % 20 != 0:
                row_b[(yi + 2) % n_classes] = 2.5
                row_b[yi] = 0.1
            else:
                row_b[yi] = 3.6
            compl_b.append(row_b)

            # Noisy/unhelpful model: random class peak unrelated to truth
            row_n = [rng.uniform(-1.0, 1.0) for _ in range(n_classes)]
            row_n[(yi + 3 + (idx % 5)) % n_classes] = 3.8
            noisy_bad.append(row_n)

        models = {'EVA-02-L': strong_a, 'DINOv3-L': compl_b, 'NoisyModel': noisy_bad}

        eq = optimize_ensemble.evaluate_ensemble_nested_cv(
            models,
            y,
            fusion='log_prob',
            n_splits=5,
            seed=42,
            temp_bounds=(1.0, 1.0),
            weight_bounds=(1.0 / 3.0, 1.0 / 3.0),
            reg_lambda=0.0,
        )

        for fusion in ('log_prob', 'prob'):
            opt = optimize_ensemble.evaluate_ensemble_nested_cv(
                models,
                y,
                fusion=fusion,
                n_splits=5,
                seed=42,
                temp_bounds=(0.3, 3.0),
                weight_bounds=(0.0, 0.85),
                reg_lambda=1e-4,
            )
            self.assertLess(opt['nll'], eq['nll'], f'Expected NLL improvement for {fusion}')
            self.assertLessEqual(opt['mean_weights']['NoisyModel'], 0.02)
            self.assertGreater(opt['mean_weights']['EVA-02-L'], 0.45)
            self.assertLessEqual(max(opt['mean_weights'].values()), 0.8505)
            self.assertAlmostEqual(sum(opt['mean_weights'].values()), 1.0, places=3)
            for t_val in opt['mean_temps'].values():
                self.assertGreaterEqual(t_val, 0.299)
                self.assertLessEqual(t_val, 3.001)

        pruned = optimize_ensemble._prune_and_renormalize_weights(
            {'EVA-02-L': 0.84, 'DINOv3-L': 0.15995, 'NoisyModel': 5e-5},
            threshold=1e-4,
        )
        self.assertEqual(pruned['NoisyModel'], 0.0)
        self.assertAlmostEqual(sum(pruned.values()), 1.0, places=5)

    def test_evaluate_single_model_nested_cv(self) -> None:
        n_classes = 10
        y = [i % n_classes for i in range(100)]
        miscalibrated = []
        for idx, yi in enumerate(y):
            row = [0.0] * n_classes
            if idx % 4 == 0:
                row[(yi + 1) % n_classes] = 5.5
            else:
                row[yi] = 5.5
            miscalibrated.append(row)
        sm = optimize_ensemble.evaluate_single_model_nested_cv(
            miscalibrated,
            y,
            n_splits=5,
            seed=42,
            temp_bounds=(0.3, 3.0),
        )
        self.assertLess(sm['cal_nll'], sm['raw_nll'])
        self.assertGreater(sm['mean_temp'], 1.5)

    def test_error_jaccard_and_mcnemar_exact(self) -> None:
        y = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        preds_a = [0, 9, 9, 3, 4, 5, 6, 7, 8, 9]  # wrong at 1, 2
        preds_b = [0, 9, 2, 9, 9, 5, 6, 7, 8, 9]  # wrong at 1, 3, 4

        jac = optimize_ensemble.compute_error_jaccard(preds_a, preds_b, y)
        self.assertEqual(jac['err_a'], 2)
        self.assertEqual(jac['err_b'], 3)
        self.assertEqual(jac['intersection'], 1)
        self.assertEqual(jac['union'], 4)
        self.assertAlmostEqual(jac['jaccard'], 0.25, places=6)

        mc = optimize_ensemble.compute_mcnemar_exact(preds_a, preds_b, y)
        self.assertEqual(mc['n01_a_right_b_wrong'], 2)
        self.assertEqual(mc['n10_a_wrong_b_right'], 1)
        self.assertEqual(mc['discordant_total'], 3)
        self.assertAlmostEqual(mc['p_value'], 1.0, places=6)

        # Asymmetric 10 vs 0 discordant pairs -> exact binomial two-sided 2 * (0.5 ** 10)
        y10 = [0] * 10
        right_all = [0] * 10
        wrong_all = [1] * 10
        mc_asym = optimize_ensemble.compute_mcnemar_exact(right_all, wrong_all, y10)
        self.assertEqual(mc_asym['n01_a_right_b_wrong'], 10)
        self.assertEqual(mc_asym['n10_a_wrong_b_right'], 0)
        self.assertAlmostEqual(mc_asym['p_value'], 2.0 * (0.5 ** 10), places=8)

    def test_optimize_weights_from_lists_sealed_test_and_nll_primary(self) -> None:
        # Verify NLL-primary tie/selection preference directly
        score_low_nll = optimize_ensemble._select_score_key(
            0.025, 12, [0.5, 0.5]
        )
        score_high_nll = optimize_ensemble._select_score_key(
            0.045, 8, [0.5, 0.5]
        )
        self.assertLess(score_low_nll, score_high_nll)

        n_classes = 10
        n_samples = 100
        y = [i % n_classes for i in range(n_samples)]
        logits_a = [
            [4.0 if c == yi else 0.0 for c in range(n_classes)]
            for yi in y
        ]
        logits_b = [
            [3.0 if c == yi else (1.5 if idx % 10 == 0 and c == (yi + 1) % n_classes else 0.0) for c in range(n_classes)]
            for idx, yi in enumerate(y)
        ]
        logits_c = [
            [2.0 if c == (yi + 2) % n_classes else 0.0 for c in range(n_classes)]
            for yi in y
        ]
        probs_list = [_probs_from_logits(m) for m in (logits_a, logits_b, logits_c)]

        sealed_res = optimize_ensemble.optimize_weights_and_temps_from_lists(
            val_probs_list=probs_list,
            val_targets=y,
            test_probs_list=None,
            test_targets=None,
            model_names=['EVA-02-L', 'DINOv3-L', 'Noisy'],
            tta_label='2-View HFlip TTA',
            min_weight=0.0,
            max_weight=0.85,
            min_temp=0.3,
            max_temp=3.0,
            cv_folds=5,
            reg_lambda=1e-4,
        )
        self.assertIsNone(sealed_res['best_test_result'])
        self.assertIn('best_oof_val_result', sealed_res)
        for entry in sealed_res['methods'].values():
            self.assertIsNone(entry['test'])

        unsealed_res = optimize_ensemble.optimize_weights_and_temps_from_lists(
            val_probs_list=probs_list,
            val_targets=y,
            test_probs_list=probs_list,
            test_targets=y,
            model_names=['EVA-02-L', 'DINOv3-L', 'Noisy'],
        )
        self.assertIsNotNone(unsealed_res['best_test_result'])
        self.assertIn('nll', unsealed_res['best_test_result'])


class TestLogParserV5(unittest.TestCase):
    """Verify v5 log patterns and Stage 5 Watchdog auto-recovery block."""

    def test_parse_v5_log_lines(self) -> None:
        lines = [
            '[Error] Training aborted previously',
            '[Runner Launch] starting run_stage2',
            '=== v5_dinov3_fold0 Ready: DINOv3-L ===',
            '[Skip] v5_eva02: already trained',
            '[Resume] Loading v5_dinov3_resume.pt (1.23 GB)',
            '[DINOv3-L Ep 9/10 Clean-Tail (384px)] 50/100 (50%) | loss=0.045 | acc=99.40%',
            '[DINOv3-L] Epoch: 9/10 [384px] | Time: 1m 20s | Peak VRAM: 16.5 GB',
            '  Train Loss: 0.0412 | Train Acc: 99.50%',
            '  Val. NLL : 0.0150 | Val. Acc (EMA): 99.62%',
            '[DINOv3-L]',
            '  2-View TTA Val NLL : 0.0140 | Val Acc: 99.66% (4983/5000, 誤分類 17 枚)',
        ]
        parsed = log_parser.parse_log_lines(lines)
        self.assertFalse(parsed['has_error'])
        self.assertEqual(parsed['model'], 'DINOv3-L')
        self.assertEqual(parsed['model_key'], 'dinov3')
        self.assertEqual(parsed['stage'], 'Clean-Tail')
        self.assertEqual(parsed['resolution_px'], 384)
        self.assertEqual(parsed['epoch'], 9)
        self.assertEqual(parsed['total_epochs'], 10)
        self.assertIsNone(parsed['resume_ckpt'])
        self.assertAlmostEqual(parsed['last_epoch_val_acc'], 99.62, places=2)
        self.assertAlmostEqual(parsed['last_epoch_val_nll'], 0.015, places=4)
        self.assertIn('DINOv3-L', parsed['eval_results'])
        self.assertAlmostEqual(parsed['eval_results']['DINOv3-L']['val']['tta2']['acc_pct'], 99.66, places=2)

        resume_only = log_parser.parse_log_lines([
            '=== v5_dinov3_fold0 Ready: DINOv3-L ===',
            '[Resume] Loading v5_dinov3_resume.pt (1.23 GB)',
        ])
        self.assertEqual(resume_only['mode'], 'loading_resume')
        self.assertEqual(resume_only['resume_ckpt'], 'v5_dinov3_resume.pt')
        self.assertEqual(resume_only['resume_size'], '1.23 GB')

        skip_only = log_parser.parse_log_lines(['[Skip] v5_eva02: checkpoint exists'])
        self.assertEqual(skip_only['mode'], 'skipped')
        self.assertEqual(skip_only['model'], 'EVA-02-L')
        self.assertEqual(skip_only['model_key'], 'eva02')

    def test_watchdog_recovery_supports_stage0_to_4_and_blocks_stage5(self) -> None:
        now = datetime.datetime.now(datetime.timezone.utc)
        old_ts = (now - datetime.timedelta(seconds=600)).isoformat()

        live_stale = {'running': True, 'timestamp': old_ts}
        ts_stage3 = {'state': 'running', 'phase': 'stage3_cv', 'version': 'v5', 'updated_at': old_ts}
        cmds_stage3 = [{
            'id': 'cmd_s3',
            'action': 'run_stage3',
            'status': 'completed',
            'created_at': old_ts,
            'updated_at': old_ts,
            'params': {'models': ['eva02'], 'folds': [0, 1], 'norm_mode': 'pretrained'},
        }]
        tel_s3 = log_parser.parse_live_telemetry(
            live_stale,
            ts_stage3,
            log_tail=['[Runner Launch] stage 3'],
            commands=cmds_stage3,
            stale_threshold_sec=240,
            recovery_cooldown_sec=180,
            now_utc=now,
        )
        self.assertTrue(tel_s3['needs_recovery'])
        self.assertTrue(tel_s3['can_auto_recover'])
        self.assertIsNotNone(tel_s3['recommended_command'])
        self.assertEqual(tel_s3['recommended_command']['action'], 'run_stage3')
        self.assertFalse(tel_s3['recommended_command']['params']['force_retrain'])
        self.assertEqual(tel_s3['recommended_command']['params']['folds'], [0, 1])

        ts_stage5 = {'state': 'error', 'phase': 'stage5_test_eval', 'version': 'v5', 'error': 'oom', 'updated_at': old_ts}
        cmds_stage5 = [{
            'id': 'cmd_s5',
            'action': 'run_stage5',
            'status': 'failed',
            'created_at': old_ts,
            'updated_at': old_ts,
            'params': {'confirm_final_test': True},
        }]
        tel_s5 = log_parser.parse_live_telemetry(
            {'running': False, 'timestamp': old_ts},
            ts_stage5,
            log_tail=['[Error] Training aborted: oom'],
            commands=cmds_stage5,
            stale_threshold_sec=240,
            recovery_cooldown_sec=180,
            now_utc=now,
        )
        self.assertTrue(tel_s5['needs_recovery'])
        self.assertFalse(tel_s5['can_auto_recover'])
        self.assertIsNone(tel_s5['recommended_command'])
        self.assertIn('Stage 5', tel_s5['recovery_reason'])


class TestWebControlPlaneV5(unittest.TestCase):
    """Test ArtifactStore, MCP, Analyzer, and FastAPI endpoints for v5 rules."""

    def test_store_mcp_analyzer_and_main_handlers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = store_mod.ArtifactStore(gcs_bucket='', local_dir=tmpdir)

            # Stage 0..4 accepted
            for idx in range(5):
                cmd = store.enqueue_command(f'run_stage{idx}', {'models': ['eva02', 'dinov3']})
                self.assertEqual(cmd['status'], 'pending')

            # Stage 5 rejected without confirm_final_test=True
            with self.assertRaises(ValueError):
                store.enqueue_command('run_stage5', {'models': ['eva02', 'dinov3']})
            cmd_s5 = store.enqueue_command('run_stage5', {'confirm_final_test': True})
            self.assertTrue(cmd_s5['params']['confirm_final_test'])

            # Populate v5 artifacts & histories
            store.write_json('metrics/v5_dinov3_history.json', {
                'best_valid_acc': 0.9965,
                'best_valid_loss': 0.0142,
                'best_epoch': 10,
                'history': {'valid_acc': [0.98, 0.9965], 'valid_loss': [0.06, 0.0142]},
            })
            store.write_json('metrics/v5_eva02_history.json', {
                'best_valid_acc': 0.9966,
                'best_valid_loss': 0.0165,
                'best_epoch': 9,
                'history': {'valid_acc': [0.98, 0.9966], 'valid_loss': [0.065, 0.0165]},
            })
            store.write_json('stage1_report.json', {'stage': '1', 'passed': True})
            store.write_json('v5_frozen_ensemble.json', {
                'version': 'v5',
                'test_sealed': True,
                'models': [{'key': 'dinov3', 'active': True, 'weight': 0.52, 'temperature': 1.1}],
                'weights': {'DINOv3-L': 0.52, 'EVA-02-L': 0.48},
            })
            store.write_json('ensemble_opt_summary.json', {
                'version': 'v5',
                'test_sealed': True,
                'best_val_method': '2-View HFlip TTA | 対数確率融合 (Nested-CV Cal+Reg)',
                'best_oof_val_result': {'acc': 0.9978, 'nll': 0.0085, 'errors': 11, 'total': 5000},
                'best_test_result': None,
                'weights': {'DINOv3-L': 0.52, 'EVA-02-L': 0.48},
            })

            bundle = store.get_all_metrics_bundle()
            self.assertIn('v5_dinov3_history.json', bundle['val_histories'])
            self.assertIn('stage1', bundle['stage_reports'])
            self.assertEqual(bundle['v5_frozen_ensemble']['version'], 'v5')

            # MCP schema & tool execution
            tools_resp = mcp.handle_mcp_request(
                {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list', 'params': {}},
                store,
            )
            tool_map = {t['name']: t for t in tools_resp['result']['tools']}
            enq_schema = tool_map['enqueue_training_command']['inputSchema']
            self.assertIn('run_stage5', enq_schema['properties']['action']['enum'])
            self.assertIn('dinov3', enq_schema['properties']['models']['items']['enum'])

            bad_s5 = mcp.handle_mcp_request(
                {
                    'jsonrpc': '2.0',
                    'id': 2,
                    'method': 'tools/call',
                    'params': {'name': 'enqueue_training_command', 'arguments': {'action': 'run_stage5'}},
                },
                store,
            )
            self.assertTrue(bad_s5['result']['isError'])

            good_s5 = mcp.handle_mcp_request(
                {
                    'jsonrpc': '2.0',
                    'id': 3,
                    'method': 'tools/call',
                    'params': {
                        'name': 'enqueue_training_command',
                        'arguments': {'action': 'run_stage5', 'confirm_final_test': True},
                    },
                },
                store,
            )
            self.assertFalse(good_s5['result']['isError'])

            metrics_mcp = mcp.handle_mcp_request(
                {'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call', 'params': {'name': 'get_metrics_summary', 'arguments': {}}},
                store,
            )
            self.assertIn('v5_frozen_ensemble', metrics_mcp['result']['structuredContent'])
            self.assertIn('stage_reports', metrics_mcp['result']['structuredContent'])

            # Analyzer NLL-primary ordering & sealed Test behavior
            analysis = analyzer.build_deterministic_analysis(bundle)
            self.assertIsNone(analysis['metrics_overview']['best_test'])
            self.assertEqual(analysis['recommended_action'], 'run_stage5')
            self.assertIn('Test 封印中', analysis['headline'])
            comp = analysis['model_comparison']
            self.assertGreaterEqual(len(comp), 2)
            # DINOv3-L has lower val_best_loss (0.0142 < 0.0165) -> ranked first despite slightly lower acc
            self.assertEqual(comp[0]['model'], 'DINOv3-L')

            # FastAPI direct endpoint handler checks
            if web_main is None:
                self.skipTest('fastapi not available in this interpreter')
            metrics_api = web_main.api_metrics(store=store)
            self.assertEqual(metrics_api['v5_frozen_ensemble']['version'], 'v5')
            self.assertIn('stage1', metrics_api['stage_reports'])
            status_api = web_main.api_status(store=store)
            self.assertIn('telemetry', status_api)
            analysis_api = web_main.api_get_analysis(store=store)
            self.assertEqual(analysis_api['recommended_action'], 'run_stage5')

            with self.assertRaises(HTTPException) as exc_ctx:
                web_main.api_enqueue_command(
                    web_main.CommandCreateRequest(action='run_stage5', params={}),
                    store=store,
                )
            self.assertEqual(exc_ctx.exception.status_code, 400)

            created_cmd = web_main.api_enqueue_command(
                web_main.CommandCreateRequest(action='run_stage5', params={'confirm_final_test': True}),
                store=store,
            )
            self.assertEqual(created_cmd['action'], 'run_stage5')


class TestTrainScriptV5Invariants(unittest.TestCase):
    """AST and source invariants for scripts/train_cifar10_998.py (no torch needed)."""

    source: str
    tree: ast.Module
    defs: dict[str, ast.FunctionDef]
    classes: dict[str, ast.ClassDef]

    @classmethod
    def setUpClass(cls) -> None:
        train_path = SCRIPTS_DIR / 'train_cifar10_998.py'
        cls.source = train_path.read_text(encoding='utf-8')
        cls.tree = ast.parse(cls.source)
        cls.defs = {n.name: n for n in cls.tree.body if isinstance(n, ast.FunctionDef)}
        cls.classes = {n.name: n for n in cls.tree.body if isinstance(n, ast.ClassDef)}

    def _node_src(self, node: ast.AST) -> str:
        return ast.get_source_segment(self.source, node) or ''

    def test_dinov3_classifier_structure(self) -> None:
        self.assertIn('DINOv3Classifier', self.classes)
        cls_src = self._node_src(self.classes['DINOv3Classifier'])
        self.assertIn('vit_large_patch16_dinov3.lvd1689m', cls_src)
        self.assertIn('num_prefix_tokens', cls_src)
        self.assertIn('self.head_norm', cls_src)
        self.assertIn('self.head', cls_src)
        self.assertIn('antialias=self.antialias', cls_src)

    def test_foreach_warmup_ema_max_decay(self) -> None:
        ema_const = None
        for node in self.tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == 'EMA_MAX_DECAY' and isinstance(node.value, ast.Constant):
                        ema_const = node.value.value
        self.assertEqual(ema_const, 0.999)

        ema_node = self.classes.get('ForeachWarmupEMA')
        self.assertIsNotNone(ema_node)
        init_fn = next(n for n in ema_node.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        max_decay_val = None
        for arg, default in zip(reversed(init_fn.args.args), reversed(init_fn.args.defaults)):
            if arg.arg == 'max_decay':
                if isinstance(default, ast.Constant):
                    max_decay_val = default.value
                elif isinstance(default, ast.Name) and default.id == 'EMA_MAX_DECAY':
                    max_decay_val = ema_const
        self.assertEqual(max_decay_val, 0.999)
        self.assertIn('_foreach_lerp_', self._node_src(ema_node))

    def test_build_transforms_32px_native_no_colorjitter(self) -> None:
        fn = self.defs['build_transforms']
        fn_src = self._node_src(fn)
        for node in ast.walk(fn):
            if isinstance(node, ast.Attribute) and node.attr == 'ColorJitter':
                self.fail('ColorJitter must NOT appear in build_transforms')
            if isinstance(node, ast.Name) and node.id == 'ColorJitter':
                self.fail('ColorJitter must NOT appear in build_transforms')
        self.assertIn('RandAugment(num_ops=2, magnitude=7)', fn_src)
        self.assertIn('RandomErasing(p=0.10', fn_src)
        self.assertIn("phase == 'clean_tail'", fn_src)
        self.assertIn('RandomCrop(32, padding=2', fn_src)

    def test_eva_5fold_configs_exact_spec_4_5(self) -> None:
        target_val: Any = None
        for node in self.tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == 'EVA_5FOLD_CONFIGS':
                target_val = ast.literal_eval(node.value)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == 'EVA_5FOLD_CONFIGS':
                        target_val = ast.literal_eval(node.value)
        expected = [
            {'fold': 0, 'seed': 101, 'lr': 5.0e-5, 'llrd': 0.75, 'drop_path': 0.20, 'p_mix': 0.50},
            {'fold': 1, 'seed': 202, 'lr': 4.2e-5, 'llrd': 0.80, 'drop_path': 0.25, 'p_mix': 0.60},
            {'fold': 2, 'seed': 303, 'lr': 5.8e-5, 'llrd': 0.72, 'drop_path': 0.20, 'p_mix': 0.40},
            {'fold': 3, 'seed': 404, 'lr': 4.8e-5, 'llrd': 0.78, 'drop_path': 0.28, 'p_mix': 0.50},
            {'fold': 4, 'seed': 505, 'lr': 5.2e-5, 'llrd': 0.75, 'drop_path': 0.22, 'p_mix': 0.55},
        ]
        self.assertEqual(target_val, expected)

    def test_siglip2_norm_protection_and_convnext_clean_tail_initial_lr(self) -> None:
        norm_fn_src = self._node_src(self.defs['resolve_norm_for_spec'])
        self.assertIn("ARGS.norm_mode == 'imagenet'", norm_fn_src)
        self.assertIn("spec.get('key') == 'siglip2'", norm_fn_src)
        self.assertIn('SIGLIP_MEAN, SIGLIP_STD', norm_fn_src)

        self.assertTrue("'tail_lr': 2.0e-5" in self.source, "ConvNeXt spec missing 'tail_lr': 2.0e-5")
        self.assertTrue("pg['initial_lr'] = target_lr" in self.source, "Missing pg['initial_lr'] = target_lr")
        self.assertTrue("pg['lr'] = target_lr" in self.source, "Missing pg['lr'] = target_lr")

    def test_zero_test_leakage_strictly_isolated_to_stage5(self) -> None:
        cifar_false_owners: list[str] = []
        loader_callers: list[str] = []

        for fn_node in [n for n in self.tree.body if isinstance(n, ast.FunctionDef)]:
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Call):
                    func = sub.func
                    if isinstance(func, ast.Attribute) and func.attr == 'CIFAR10':
                        if any(
                            kw.arg == 'train' and isinstance(kw.value, ast.Constant) and kw.value.value is False
                            for kw in sub.keywords
                        ):
                            cifar_false_owners.append(fn_node.name)
                    if isinstance(func, ast.Name) and func.id == 'load_cifar10_test_data':
                        loader_callers.append(fn_node.name)

        self.assertEqual(cifar_false_owners, ['load_cifar10_test_data'])
        self.assertEqual(loader_callers, ['run_stage5'])

        load_src = self._node_src(self.defs['load_cifar10_test_data'])
        self.assertIn("ARGS.stage != '5'", load_src)
        self.assertIn('ARGS.confirm_final_test', load_src)

        s5_src = self._node_src(self.defs['run_stage5'])
        self.assertIn('ARGS.confirm_final_test', s5_src)

    def test_remote_runner_forwards_hf_token(self) -> None:
        runner_src = (SCRIPTS_DIR / 'jupyter_remote_runner.py').read_text(encoding='utf-8')
        self.assertIn("os.environ.get('HF_TOKEN')", runner_src)
        self.assertIn("env['HF_TOKEN'] = _hf_tok", runner_src)
        self.assertIn("env['HUGGING_FACE_HUB_TOKEN'] = _hf_tok", runner_src)


if __name__ == '__main__':
    unittest.main()
