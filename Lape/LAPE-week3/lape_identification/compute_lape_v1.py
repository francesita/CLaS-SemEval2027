#!/usr/bin/env python3
"""CPU LAPE calculation from validated language activation statistics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback
import numpy as np

LANGUAGES = 'ar de en es fr ja zh ru hi ko cs el fa vi uk mt no sw th tr'.split()
LOW = 'cs el fa vi uk mt no sw th tr'.split()
REFERENCE = 'https://github.com/RUCAIBox/Language-Specific-Neurons/blob/main/identify.py'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def calculate(probabilities, top_rate=0.01, filter_rate=0.95):
    """Input shape: layers x neurons x languages. All calculations use float64."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 3 or p.shape[-1] < 2:
        raise ValueError('Expected layers x neurons x at least two languages.')
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError('Probabilities must be finite and in [0,1].')
    totals = p.sum(axis=-1, keepdims=True)
    q = np.divide(p, totals, out=np.zeros_like(p), where=totals > 0)
    logq = np.zeros_like(q)
    np.log(q, out=logq, where=q > 0)
    entropy = -(q * logq).sum(axis=-1)
    # Match reference kthvalue(round(N * .95)), not an interpolated quantile.
    flat = p.reshape(-1)
    rank = round(flat.size * filter_rate)
    if not 1 <= rank <= flat.size:
        raise ValueError('Invalid activation-threshold order statistic.')
    threshold = float(np.partition(flat, rank - 1)[rank - 1])
    eligible = (p > threshold).any(axis=-1)
    k = round(entropy.size * top_rate)
    if k < 1 or int(eligible.sum()) < k:
        raise ValueError(f'Need {k} eligible candidates, found {int(eligible.sum())}; no silent fallback.')
    ranked = np.where(eligible, entropy, np.inf).reshape(-1)
    # Deterministic tie break: smaller flattened (layer, neuron) index first.
    order = np.argsort(ranked, kind='stable')
    selected = order[:k]
    coordinates = np.column_stack(np.unravel_index(selected, entropy.shape))
    membership = p[coordinates[:, 0], coordinates[:, 1], :] > threshold
    cutoff = float(ranked[selected[-1]])
    ties = int(np.sum(ranked == cutoff))
    ties_selected = int(np.sum(ranked[selected] == cutoff))
    return {'entropy': entropy, 'normalized_probabilities': q, 'eligible': eligible,
            'threshold': threshold, 'threshold_rank_one_based': rank,
            'coordinates': coordinates, 'membership': membership,
            'cutoff_entropy': cutoff, 'cutoff_ties_total': ties,
            'cutoff_ties_selected': ties_selected}


def self_test():
    # Hand-computable cases, including a neuron assigned to multiple languages.
    p = np.array([[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                   [.9, .9, 0.], [0., 0., 0.], [.1, .1, .1]]])
    result = calculate(p, top_rate=4 / 6, filter_rate=.5)
    np.testing.assert_allclose(result['entropy'][0], [0, 0, 0, math.log(2), 0, math.log(3)], atol=1e-14)
    assert result['threshold'] == 0
    assert not result['eligible'][0, 4]
    assert result['coordinates'].tolist() == [[0, 0], [0, 1], [0, 2], [0, 3]]
    assert result['membership'][-1].tolist() == [True, True, False]
    # Compare the vectorized entropy with an independent scalar implementation.
    rng = np.random.default_rng(117)
    sample = rng.uniform(.001, .99, size=(2, 20, 3))
    observed = calculate(sample, top_rate=.1, filter_rate=.5)
    for layer in range(2):
        for neuron in range(20):
            values = sample[layer, neuron].tolist()
            z = sum(values)
            expected = -sum((x / z) * math.log(x / z) for x in values)
            assert abs(observed['entropy'][layer, neuron] - expected) < 1e-14
    # kth-value threshold and strict >, rather than >= or interpolated quantile.
    expected_threshold = sorted(sample.flatten().tolist())[round(sample.size * .5) - 1]
    assert observed['threshold'] == expected_threshold
    np.testing.assert_array_equal(observed['eligible'], (sample > expected_threshold).any(-1))
    for invalid in (np.zeros((1, 6, 3)), np.full((1, 6, 3), np.nan)):
        try:
            calculate(invalid, top_rate=.5, filter_rate=.5)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid or all-inactive input accepted.')
    return {'status': 'PASS', 'checks': ['uniform entropy', 'single-language entropy',
            'zero-activation exclusion', 'shared-language membership',
            'scalar entropy agreement', 'kth-value threshold and strict comparison',
            'deterministic tie order', 'invalid/insufficient candidates rejected']}


def run(args, out):
    import torch
    torch.set_num_threads(4)
    tests = self_test()
    write_json(out / 'self_tests.json', tests)
    tensors, inputs = [], []
    common_signature = None
    total_texts = 0
    total_tokens = 0
    for lang in LANGUAGES:
        folder = args.input / lang
        summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
        path = folder / 'activation_stats.pt'
        if summary['status'] != 'PASS' or summary['language'] != lang:
            raise ValueError(f'Invalid summary for {lang}')
        if summary['n_texts'] != 2009 or summary['n_truncated_texts'] != 0:
            raise ValueError(f'Incomplete input for {lang}')
        if summary['hook_output_check']['max_abs_difference'] != 0 or summary['saved_tensor_roundtrip'] != 'PASS':
            raise ValueError(f'Extraction checks did not pass for {lang}')
        if sha(path) != summary['stats_sha256']:
            raise ValueError(f'Statistics hash mismatch for {lang}')
        data = torch.load(path, map_location='cpu', weights_only=True)
        if data['language'] != lang or data['signature'] != summary['signature']:
            raise ValueError(f'Tensor metadata mismatch for {lang}')
        shared = dict(data['signature'])
        if shared.pop('language') != lang:
            raise ValueError('Signature language mismatch')
        shared.pop('data_sha256')
        if common_signature is None:
            common_signature = shared
        elif shared != common_signature:
            raise ValueError('Extraction configurations differ across languages.')
        n = data['eligible_token_count']
        counts = data['positive_counts'].numpy()
        sums = data['activation_sums'].numpy()
        if counts.shape != (36, 11008) or sums.shape != counts.shape:
            raise ValueError('Unexpected activation shape.')
        if not np.issubdtype(counts.dtype, np.integer) or n <= 0 or n != summary['eligible_token_count']:
            raise ValueError('Invalid counts or denominator.')
        if (counts < 0).any() or (counts > n).any() or not np.isfinite(sums).all():
            raise ValueError('Invalid activation statistics.')
        probabilities = counts.astype(np.float64) / n
        np.testing.assert_allclose(data['activation_probabilities'].numpy(), probabilities, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(data['mean_activations'].numpy(), sums / n, rtol=1e-12, atol=1e-14)
        tensors.append(probabilities)
        inputs.append({'language': lang, 'path': str(path.resolve()), 'sha256': summary['stats_sha256'],
                       'texts': summary['n_texts'], 'eligible_tokens': n})
        total_texts += summary['n_texts']
        total_tokens += n
        print(f'Validated {lang}: {n} tokens', flush=True)
    p = np.stack(tensors, axis=-1)
    result = calculate(p)
    # Verify mathematical entropy and rank selections against a reference-style Torch computation.
    tp = torch.from_numpy(p)
    norm = tp / tp.sum(-1, keepdim=True)
    norm[torch.isnan(norm)] = 0
    reference_entropy = -(norm * torch.where(norm > 0, norm.log(), 0)).sum(-1)
    np.testing.assert_allclose(reference_entropy.numpy(), result['entropy'], rtol=1e-12, atol=1e-14)
    threshold = tp.flatten().kthvalue(round(tp.numel() * .95)).values.item()
    if threshold != result['threshold']:
        raise ValueError('Activation threshold differs from reference-style calculation.')
    # Use the same entropy tensor here to isolate topk policy from floating-point log differences.
    ranked = torch.from_numpy(result['entropy'].copy())
    ranked[~torch.from_numpy(result['eligible'])] = float('inf')
    k = len(result['coordinates'])
    reference_values, reference_indices = ranked.flatten().topk(k, largest=False)
    coord = result['coordinates']
    selected_values = result['entropy'][coord[:, 0], coord[:, 1]]
    np.testing.assert_allclose(np.sort(reference_values.numpy()), np.sort(selected_values), rtol=0, atol=0)
    write_json(out / 'reference_check.json', {
        'status': 'PASS', 'source': REFERENCE,
        'checks': ['float64 entropy against Torch reference formula',
                   'kthvalue threshold', 'selected entropy multiset against Torch topk'],
        'tie_note': 'Identities at an exact cutoff tie may differ from Torch topk; stable flat-index order is used.',
    })

    sets, by_language = {}, {}
    for li, lang in enumerate(LANGUAGES):
        positions = coord[result['membership'][:, li]]
        positions = positions[np.lexsort((positions[:, 1], positions[:, 0]))]
        by_layer = [[] for _ in range(36)]
        for layer, neuron in positions.tolist():
            by_layer[layer].append(neuron)
        sets[lang] = by_layer
        by_language[lang] = {'neuron_count': len(positions), 'per_layer': [len(x) for x in by_layer]}
        print(f'{lang}: {len(positions)} language-specific neurons', flush=True)
    (out / 'neurons').mkdir()
    for lang, layers in sets.items():
        write_json(out / 'neurons' / (lang + '.json'), {
            'language': lang, 'index_base': 0, 'layers': layers,
            'count': by_language[lang]['neuron_count'],
            'activation_threshold': result['threshold'], 'comparison': 'strictly greater than',
        })
    write_json(out / 'target_neurons.json', {lang: sets[lang] for lang in LOW})
    membership = result['membership'].astype(np.int64)
    write_json(out / 'overlap.json', {'languages': LANGUAGES,
                                     'intersection_counts': (membership.T @ membership).tolist()})
    np.savez_compressed(out / 'lape_arrays.npz', languages=np.array(LANGUAGES),
                        probabilities=p, normalized_probabilities=result['normalized_probabilities'],
                        entropy=result['entropy'], eligible=result['eligible'],
                        selected_coordinates=coord, membership=result['membership'])
    with np.load(out / 'lape_arrays.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['entropy'], result['entropy'])
        np.testing.assert_array_equal(saved['selected_coordinates'], coord)
        np.testing.assert_array_equal(saved['membership'], result['membership'])
    summary = {
        'status': 'PASS', 'source_run': str(args.input.resolve()), 'languages': LANGUAGES,
        'total_texts': total_texts, 'total_eligible_tokens': total_tokens,
        'total_ffn_neurons': 36 * 11008, 'candidate_count': k,
        'eligible_count': int(result['eligible'].sum()), 'activation_threshold': result['threshold'],
        'threshold_rank_one_based': result['threshold_rank_one_based'],
        'cutoff_entropy': result['cutoff_entropy'],
        'cutoff_ties_total': result['cutoff_ties_total'],
        'cutoff_ties_selected': result['cutoff_ties_selected'],
        'by_language': by_language, 'empty_language_sets': [lang for lang in LANGUAGES if not by_language[lang]['neuron_count']],
        'reference': REFERENCE, 'reference_checked_date': '2026-12-03',
        'implementation_policy': 'global 95% kthvalue filter, then bottom round(1% total neurons), then language membership using strict > same threshold',
        'numerics': 'float64, natural log; exact ties ordered by zero-based layer then neuron',
        'zero_activation_policy': 'raw entropy stored as zero; excluded by activation filter',
        'baseline_revision_verified': False,
        'scope': '20-language FLORES Plus experiment; not a reproduction of the original paper corpus/token budget',
        'extraction_signature': common_signature, 'inputs': inputs,
        'script_sha256': sha(Path(__file__)), 'self_tests': 'PASS', 'reference_check': 'PASS',
    }
    write_json(out / 'summary.json', summary)
    print(f'PASS: {k} candidates across {36 * 11008} FFN neurons; summary: {out / "summary.json"}', flush=True)
    if summary['empty_language_sets']:
        print('Review empty language sets before steering: ' + ', '.join(summary['empty_language_sets']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    if args.input is None or args.out is None:
        parser.error('--input and --out are required')
    expected_stage = args.input.resolve().parent.parent / '03_LAPE计算'
    out = args.out.resolve()
    if expected_stage.resolve() not in out.parents:
        parser.error('Output must be inside the sibling 03_LAPE计算 directory.')
    out.mkdir(exist_ok=False, parents=False)
    try:
        run(args, out)
    except Exception as error:
        write_json(out / 'failure.json', {'error': str(error), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
