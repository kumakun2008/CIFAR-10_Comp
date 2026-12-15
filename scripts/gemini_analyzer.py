#!/usr/bin/env python3
"""
CLI wrapper around web/app/analyzer.py for offline or GCP VM analysis of CIFAR-10 results.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / 'web'))

from app.analyzer import run_gemini_analysis  # noqa: E402


def _read_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def collect_local_bundle(input_dir: Path) -> dict[str, Any]:
    live_status = _read_json_if_exists(input_dir / 'live_status.json') or {}
    train_status = _read_json_if_exists(input_dir / 'train_status.json') or {}
    final_summary = _read_json_if_exists(input_dir / 'final_summary.json') or {}
    ensemble_opt = _read_json_if_exists(input_dir / 'ensemble_opt_summary.json') or {}

    val_histories: dict[str, Any] = {}
    for search_dir in (input_dir / 'metrics', input_dir):
        if search_dir.is_dir():
            for p in sorted(search_dir.glob('*_val_history.json')):
                data = _read_json_if_exists(p)
                if data is not None:
                    val_histories[p.name] = data

    log_tail: list[str] = []
    log_path = input_dir / 'train.log'
    if log_path.is_file():
        lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
        log_tail = lines[-40:]

    return {
        'live_status': live_status,
        'train_status': train_status,
        'final_summary': final_summary,
        'ensemble_opt_summary': ensemble_opt,
        'val_histories': val_histories,
        'log_tail': log_tail,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description='Run CIFAR-10 error analysis & Gemini report generation')
    parser.add_argument('--input-dir', default='./remote_outputs', help='Directory with pulled artifacts')
    parser.add_argument('--output-dir', default='./remote_outputs/analysis', help='Directory to write report')
    parser.add_argument('--model', default=os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash'), help='Gemini model ID')
    parser.add_argument('--api-key', default=os.environ.get('GEMINI_API_KEY', ''), help='Optional Gemini API key')
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    bundle = collect_local_bundle(in_dir)
    report = run_gemini_analysis(bundle, api_key=args.api_key, model=args.model)

    json_path = out_dir / 'latest_report.json'
    md_path = out_dir / 'latest_report.md'
    _atomic_write_text(json_path, json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    _atomic_write_text(md_path, report.get('markdown', '') + '\n')

    print(f"[Analysis OK] source={report.get('source')} | action={report.get('recommended_action')}")
    print(f"  Headline : {report.get('headline')}")
    print(f"  Saved    : {json_path} & {md_path}")
    if report.get('gemini_error'):
        print(f"  [Note] Gemini fallback used: {report['gemini_error']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
