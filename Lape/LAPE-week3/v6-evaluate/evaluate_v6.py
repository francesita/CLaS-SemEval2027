#!/usr/bin/env python3
"""Run the existing official CLI separately for five V6 conditions. No model downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib.metadata import version, PackageNotFoundError

CONDITIONS = ['control', 'additive_alpha1', 'replacement_alpha1',
              'additive_source_zero_alpha1', 'replacement_source_zero_alpha1']
RUN = 'steering-noprompt-v6-63789599-runtime-steering-noprompt-v6-63789599-WCiwwg'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def snapshot(hub, repo):
    base = hub / ('models--' + repo.replace('/', '--'))
    ref = base / 'refs/main'
    if not ref.is_file():
        raise ValueError(f'Missing cached main reference for {repo}; no download attempted.')
    revision = ref.read_text().strip()
    if not revision or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError(f'Unexpected revision for {repo}')
    path = base / 'snapshots' / revision
    if not path.is_dir():
        raise ValueError(f'Missing cached snapshot: {path}')
    return path


def check_scores(data):
    if set(data['by_pair']) != {'en_to_sw'}:
        raise ValueError('Expected exactly the English to Swahili pair.')
    row = data['by_pair']['en_to_sw']
    if row['n_items'] != 10 or (row['source'], row['target']) != ('en', 'sw'):
        raise ValueError('Expected ten items in en_to_sw.')
    vals = [row[m] for m in ['lfs', 'or', 'lq']]
    if any(not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in vals + [row['lss']]):
        raise ValueError('Invalid metric value.')
    expected = 0 if min(vals) == 0 else 3 / sum(1 / v for v in vals)
    if abs(row['lss'] - expected) > 1e-10:
        raise ValueError('Unexpected LSS formula.')
    for metric in ['lfs', 'or', 'lq', 'lss']:
        if abs(data['overall'][metric] - row[metric]) > 1e-10:
            raise ValueError('One-pair aggregate mismatch.')
    for metric in ['or', 'lq']:
        n = row['n_unparsed_judge'][metric]
        if type(n) is not int or not 0 <= n <= 10:
            raise ValueError('Invalid unparsed judge count.')
    return row


def run(args, out):
    start = time.monotonic()
    root = args.project.resolve()
    source = root / 'LAPE实验/04_Steering干预' / RUN
    official = root / 'evaluate.py'
    if not official.is_file():
        raise ValueError('Official evaluate.py is missing.')
    summary = read(source / 'summary.json')
    if summary['status'] != 'PASS' or summary['n_main_answers'] != 50 or summary['n_questions'] != 10:
        raise ValueError('V6 generation summary mismatch.')
    config = read(source / 'config.json')
    if (config['source'], config['target'], config['alpha'], config['generation']['max_new_tokens']) != ('en', 'sw', 1.0, 1024):
        raise ValueError('V6 settings mismatch.')
    inputs = read(source / 'input_manifest.json')['questions']
    expected_questions = [r['text'] for r in inputs]
    if len(inputs) != 10 or [r['question_idx'] for r in inputs] != list(range(10)):
        raise ValueError('V6 question inventory mismatch.')
    protected = [official, root / 'clas/languages.py', root / 'clas/io_utils.py',
                 source / 'config.json', source / 'summary.json', source / 'input_manifest.json']
    for name in CONDITIONS:
        path = source / name / 'en_to_sw.json'
        doc = read(path)
        if (doc['source_language'], doc['target_language']) != ('en', 'sw'):
            raise ValueError(f'Wrong pair: {name}')
        rows = doc['results']
        if len(rows) != 10 or [r['question_idx'] for r in rows] != list(range(10)):
            raise ValueError(f'Wrong question count/order: {name}')
        if [r['original_prompt'] for r in rows] != expected_questions or [r['input'] for r in rows] != expected_questions:
            raise ValueError(f'Question mismatch: {name}')
        if any(not isinstance(r['output'], str) for r in rows):
            raise ValueError(f'Invalid output: {name}')
        protected.append(path)
    before = {str(p): sha(p) for p in protected}
    hub = root.parent / 'hf-cache/hub'
    judge = snapshot(hub, 'Qwen/Qwen3-8B')
    lid = snapshot(hub, 'facebook/fasttext-language-identification')
    if not (lid / 'model.bin').is_file():
        raise ValueError('Cached fastText model.bin is missing; no download attempted.')
    if not (judge / 'config.json').is_file() or not (judge / 'tokenizer_config.json').is_file():
        raise ValueError('Cached judge configuration/tokenizer is missing.')
    index = judge / 'model.safetensors.index.json'
    weights = sorted(set(read(index)['weight_map'].values())) if index.is_file() else ['model.safetensors']
    if any(not (judge / w).is_file() for w in weights):
        raise ValueError('Cached judge weights incomplete; no download attempted.')
    versions = {}
    for package in ['torch', 'transformers', 'vllm', 'fasttext-wheel', 'huggingface-hub']:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = 'NOT INSTALLED'
    write(out / 'manifest.json', {'source': str(source), 'official_evaluator': str(official),
        'protected_file_hashes': before, 'judge_snapshot': str(judge), 'lid_snapshot': str(lid),
        'lid_model_sha256': sha(lid / 'model.bin'), 'versions': versions,
        'settings': {'lid_min_confidence': 0.9, 'judge_thinking': False,
                     'max_model_len': 8192, 'gpu_memory_utilization': 0.80,
                     'judge_max_tokens': 512, 'judge_seed': 0, 'judge_temperature': 0},
        'scope': 'official evaluation of ten validation questions in one pair, not competition test score'})
    env = dict(os.environ)
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_CACHE=str(hub), PYTHONUNBUFFERED='1')
    results = {}
    for name in CONDITIONS:
        dest = out / name
        dest.mkdir()
        command = [sys.executable, '-B', '-u', str(official), '--gen-dir', str(source / name),
                   '--out-dir', str(dest), '--judge-model', str(judge),
                   '--gpu-memory-utilization', '0.80', '--max-model-len', '8192',
                   '--lid-min-confidence', '0.9']
        write(dest / 'command.json', command)
        print(f'Start official evaluation: {name} (10 answers)', flush=True)
        with (dest / 'evaluate.log').open('x', encoding='utf-8') as log:
            proc = subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f'{name} official evaluator exited {proc.returncode}; see {dest / "evaluate.log"}')
        results[name] = check_scores(read(dest / 'scores.json'))
        print(name + ': ' + json.dumps(results[name], ensure_ascii=False), flush=True)
    for p in protected:
        if sha(p) != before[str(p)]:
            raise ValueError(f'Protected file changed during evaluation: {p}')
    unparsed = sum(row['n_unparsed_judge'][m] for row in results.values() for m in ['or', 'lq'])
    write(out / 'comparison_scores.json', {'status': 'PASS' if not unparsed else 'REVIEW_REQUIRED',
        'conditions': results, 'total_answers': 50, 'unparsed_judgments': unparsed,
        'elapsed_seconds': time.monotonic() - start, 'protected_files_unchanged': True,
        'note': 'Official scores retained as-is. Unparsed judgments require review before interpretation.'})
    lines = ['V6 official evaluation: English -> Swahili; 10 questions per condition',
             'LSS = harmonic mean of LFS, OR, LQ; scores in [0,1].',
             'condition | LFS | OR | LQ | LSS | unparsed OR/LQ']
    for name, row in results.items():
        lines.append(name + ' | ' + ' | '.join(f'{row[m]:.4f}' for m in ['lfs', 'or', 'lq', 'lss'])
                     + f" | {row['n_unparsed_judge']['or']}/{row['n_unparsed_judge']['lq']}")
    (out / 'comparison_scores.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    print('PASS: all five evaluations completed.' if not unparsed else 'REVIEW_REQUIRED: unparsed judge ratings.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    stage = (args.project / 'LAPE实验/04_Steering干预/evaluation').resolve()
    out = args.out.resolve()
    if stage not in out.parents:
        p.error('Output must be strictly inside 04_Steering干预/evaluation.')
    out.mkdir(parents=False, exist_ok=False)
    try:
        run(args, out)
    except Exception as e:
        write(out / 'failure.json', {'status': 'FAILED', 'error': f'{type(e).__name__}: {e}'})
        raise


if __name__ == '__main__':
    main()
