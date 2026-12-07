#!/usr/bin/env python3
"""Collect post-SiLU FFN statistics for one complete language, without changing weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from importlib.metadata import version

LANGUAGES = 'ar de en es fr ja zh ru hi ko cs el fa vi uk mt no sw th tr'.split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, path)


def prepare_input(project, manifest_path, language):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'PASS':
        raise ValueError('Manifest status must be PASS.')
    rows = [r for r in manifest['files']
            if r['language'] == language and r['split'] == 'train']
    if len(rows) != 1:
        raise ValueError('Missing or ambiguous training file entry.')
    source = Path(rows[0]['path']).resolve()
    if source != (project / 'data/train' / (language + '.txt')).resolve():
        raise ValueError('Training path is not the expected original data file.')
    if digest(source) != rows[0]['sha256']:
        raise ValueError('Training file hash changed after data validation.')
    sys.path.insert(0, str(project))
    from clas.io_utils import read_lines
    texts = read_lines(source)
    if len(texts) != 2009 or len(texts) != rows[0]['n_nonempty']:
        raise ValueError('Expected the complete 2009 training texts.')
    return source, texts


def check_signature(saved, expected):
    if saved != expected:
        raise ValueError('Checkpoint/configuration mismatch: use a new run directory.')


def collect(args, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; submit the Slurm job.')
    torch.manual_seed(0)
    torch.set_num_threads(4)
    project = args.project.resolve()
    source, texts = prepare_input(project, args.manifest, args.language)
    snapshot = args.snapshot.resolve()
    signature = {
        'language': args.language, 'snapshot': str(snapshot),
        'snapshot_config_sha256': digest(snapshot / 'config.json'),
        'data_sha256': digest(source), 'manifest_sha256': digest(args.manifest),
        'script_sha256': digest(Path(__file__)),
        'versions': {k: version(k) for k in ('torch', 'transformers')},
        'max_sequence_tokens': 2048, 'truncation': False, 'batch_size': 1,
        'dtype': 'bfloat16', 'attention': 'eager', 'use_cache': False,
        'activation': 'SiLU(gate_proj(x)) before multiplication with up_proj(x)',
        'token_policy': 'exclude special tokens; raw text, no chat template',
        'mean_policy': 'all eligible tokens, including non-positive activations',
    }
    if (out / 'summary.json').exists():
        summary = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
        check_signature(summary['signature'], signature)
        if summary['status'] != 'PASS' or not (out / 'activation_stats.pt').is_file():
            raise ValueError('Inconsistent completed output.')
        if digest(out / 'activation_stats.pt') != summary['stats_sha256']:
            raise ValueError('Completed statistics file hash mismatch.')
        print(f'{args.language}: already completed and validated; skipping.', flush=True)
        return

    print(f'Language: {args.language}; texts: {len(texts)}; snapshot: {snapshot.name}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True,
                                             trust_remote_code=False)
    encoded = tokenizer(texts, truncation=False, padding=False,
                        return_special_tokens_mask=True, return_attention_mask=True)
    lengths = [len(row) for row in encoded['input_ids']]
    if max(lengths) > 2048:
        raise ValueError(f'Text exceeds 2048 tokens (max={max(lengths)}). No truncation performed.')
    eligible_per_text = [sum(not s and bool(a) for s, a in zip(special, attention))
                         for special, attention in zip(encoded['special_tokens_mask'],
                                                       encoded['attention_mask'])]
    if min(eligible_per_text) < 1:
        raise ValueError('An input has no eligible tokens; nothing will be silently skipped.')
    inventory = {
        'signature': signature, 'source_path': str(source), 'n_texts': len(texts),
        'sequence_lengths': lengths, 'eligible_tokens_per_text': eligible_per_text,
        'expected_eligible_tokens': sum(eligible_per_text),
        'text_index_policy': 'zero-based original nonempty line order',
    }
    atomic_json(out / 'input_inventory.json', inventory)

    saved = None
    checkpoint = out / 'checkpoint.pt'
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        check_signature(saved['signature'], signature)
        start = saved['next_index']
        if not 0 <= start <= len(texts):
            raise ValueError('Invalid checkpoint position.')
        if saved['eligible_token_count'] != sum(eligible_per_text[:start]):
            raise ValueError('Checkpoint token count does not match completed texts.')
        print(f'Resuming at text {start + 1}; completed texts: {start}', flush=True)
    else:
        start = 0

    # Same successful load strategy as the smoke test, with the newer dtype spelling.
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map=None, low_cpu_mem_usage=False,
        attn_implementation='eager')
    model.eval().requires_grad_(False)
    model.to('cuda')
    cfg = model.config
    if (cfg.model_type, cfg.num_hidden_layers, cfg.intermediate_size,
        cfg.hidden_size, cfg.hidden_act) != ('cohere2', 36, 11008, 2048, 'silu'):
        raise ValueError('Unexpected model architecture.')
    layers = model.model.layers
    if len(layers) != 36 or any(layer.mlp.gate_proj.out_features != 11008 for layer in layers):
        raise ValueError('Unexpected layer/gate shape.')

    counts = torch.zeros((36, 11008), dtype=torch.int64, device='cuda')
    sums = torch.zeros((36, 11008), dtype=torch.float64, device='cuda')
    finite = torch.ones(36, dtype=torch.bool, device='cuda')
    token_count = 0
    hook_check = None
    if saved is not None:
        if saved['positive_counts'].shape != counts.shape or saved['activation_sums'].shape != sums.shape:
            raise ValueError('Checkpoint shape mismatch.')
        counts.copy_(saved['positive_counts'])
        sums.copy_(saved['activation_sums'])
        token_count = saved['eligible_token_count']
        hook_check = saved['hook_output_check']
        del saved
    state = {}

    def make_hook(layer_index):
        def hook(module, inputs, output):
            activation = layers[layer_index].mlp.act_fn(output)
            selected = activation[state['mask']]
            counts[layer_index].add_((selected > 0).sum(0))
            sums[layer_index].add_(selected.double().sum(0))
            finite[layer_index].logical_and_(torch.isfinite(selected).all())
            state['calls'][layer_index] += 1
            # None means the original model forward output remains unchanged.
        return hook

    def save_checkpoint(next_index):
        if not finite.all().item() or not torch.isfinite(sums).all().item():
            raise ValueError('Non-finite activation found; refusing to save invalid statistics.')
        if (counts < 0).any().item() or (counts > token_count).any().item():
            raise ValueError('Invalid activation count.')
        payload = {'signature': signature, 'next_index': next_index,
                   'eligible_token_count': token_count,
                   'positive_counts': counts.cpu(), 'activation_sums': sums.cpu(),
                   'hook_output_check': hook_check}
        temp = checkpoint.with_suffix('.pt.tmp')
        torch.save(payload, temp)
        os.replace(temp, checkpoint)
        atomic_json(out / 'progress.json', {
            'status': 'RUNNING', 'language': args.language,
            'completed_texts': next_index, 'total_texts': len(texts),
            'eligible_tokens': token_count, 'elapsed_seconds_this_attempt': time.monotonic() - started,
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        })

    with torch.inference_mode():
        for i in range(start, len(texts)):
            batch = {
                key: torch.tensor([encoded[key][i]], dtype=torch.long, device='cuda')
                for key in ('input_ids', 'attention_mask')
            }
            special = torch.tensor([encoded['special_tokens_mask'][i]],
                                   dtype=torch.bool, device='cuda')
            mask = batch['attention_mask'].bool() & ~special
            baseline = None
            # Repeat the invariance check at the first processed text on each attempt.
            if i == start:
                baseline = model.model(**batch, use_cache=False,
                                       return_dict=True).last_hidden_state.cpu()
            state.update(mask=mask, calls=[0] * 36)
            handles = []
            try:
                for layer_index, layer in enumerate(layers):
                    handles.append(layer.mlp.gate_proj.register_forward_hook(make_hook(layer_index)))
                result = model.model(**batch, use_cache=False, return_dict=True).last_hidden_state
            finally:
                for handle in handles:
                    handle.remove()
            if state['calls'] != [1] * 36:
                raise ValueError(f'Unexpected hook calls: {state["calls"]}')
            if baseline is not None:
                observed = result.cpu()
                torch.testing.assert_close(observed, baseline, rtol=0, atol=0)
                hook_check = {'sample_index': i, 'max_abs_difference': 0.0,
                              'comparison': 'last_hidden_state, exact equality'}
            token_count += eligible_per_text[i]
            del result, baseline
            if (i + 1) % 100 == 0 or i + 1 == len(texts):
                save_checkpoint(i + 1)
                print(f'{args.language}: {i + 1}/{len(texts)} texts; {token_count} tokens', flush=True)

    if token_count != sum(eligible_per_text) or hook_check is None:
        raise ValueError('Incomplete coverage or missing hook validation.')
    counts_cpu, sums_cpu = counts.cpu(), sums.cpu()
    stats = {
        'language': args.language, 'signature': signature,
        'positive_counts': counts_cpu, 'activation_sums': sums_cpu,
        'eligible_token_count': token_count,
        'activation_probabilities': counts_cpu.double() / token_count,
        'mean_activations': sums_cpu / token_count,
    }
    stats_path = out / 'activation_stats.pt'
    temp = stats_path.with_suffix('.pt.tmp')
    torch.save(stats, temp)
    os.replace(temp, stats_path)
    restored = torch.load(stats_path, map_location='cpu', weights_only=True)
    for key in ('positive_counts', 'activation_sums', 'activation_probabilities', 'mean_activations'):
        torch.testing.assert_close(restored[key], stats[key], rtol=0, atol=0)
    if not ((restored['activation_probabilities'] >= 0) &
            (restored['activation_probabilities'] <= 1)).all().item():
        raise ValueError('Probabilities outside [0, 1].')
    summary = {
        'status': 'PASS', 'signature': signature, 'language': args.language,
        'n_texts': len(texts), 'eligible_token_count': token_count,
        'min_sequence_length': min(lengths), 'max_sequence_length': max(lengths),
        'n_truncated_texts': 0, 'statistics_shape': [36, 11008],
        'hook_output_check': hook_check, 'saved_tensor_roundtrip': 'PASS',
        'stats_sha256': digest(stats_path), 'baseline_revision_verified': False,
        'gpu': torch.cuda.get_device_name(0),
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
        'elapsed_seconds_this_attempt': time.monotonic() - started,
        'scope': 'FLORES Plus dev+devtest activation statistics; no LAPE entropy/steering yet',
    }
    atomic_json(out / 'summary.json', summary)
    atomic_json(out / 'progress.json', {'status': 'PASS', 'completed_texts': len(texts),
                                      'total_texts': len(texts), 'eligible_tokens': token_count})
    print(f'PASS {args.language}: {len(texts)} texts, {token_count} tokens; {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--language', choices=LANGUAGES, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    allowed = (args.project / 'LAPE实验/02_激活提取').resolve()
    root = args.run_dir.resolve()
    if allowed not in root.parents or not root.is_dir():
        parser.error('Run directory must already exist strictly within LAPE实验/02_激活提取.')
    out = root / args.language
    if out.is_symlink():
        parser.error('Language output directory must not be a symlink.')
    out.mkdir(exist_ok=args.resume)
    # A kernel-held lock is released automatically on failure/timeout; no stale lock cleanup needed.
    import fcntl
    with (out / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            collect(args, out)
        except Exception as error:
            atomic_json(out / ('failure-' + str(time.time_ns()) + '.json'),
                        {'status': 'FAILED', 'error': str(error), 'traceback': traceback.format_exc()})
            raise


if __name__ == '__main__':
    main()
