#!/usr/bin/env python3
"""Five freshly generated conditions, en to sw, three questions, alpha=1, 1024-token cap."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
from importlib.metadata import version


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)


def build_messages(question):
    # Preserve the original question exactly; inject no language instruction.
    return [{'role': 'user', 'content': question}]


def validate_selection(selection):
    if selection['language'] != 'sw' or selection['index_base'] != 0:
        raise ValueError('Expected zero-based Swahili neuron indices.')
    layers = selection['layers']
    if len(layers) != 36:
        raise ValueError('Expected 36 layer lists.')
    for indices in layers:
        if any(type(i) is not int or not 0 <= i < 11008 for i in indices):
            raise ValueError('Neuron index outside expected FFN range.')
        if indices != sorted(set(indices)):
            raise ValueError('Neuron indices must be sorted and unique within each layer.')
    if sum(map(len, layers)) != selection['count'] or selection['count'] != 448:
        raise ValueError('Expected the validated set of 448 Swahili neurons.')
    return layers


def replacement(output, indices, values, enabled):
    if not enabled:
        return output
    updated = output.clone()
    updated[..., indices] = values.to(device=output.device, dtype=output.dtype)
    return updated


def tensor_self_test(torch):
    x = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6)
    before = x.clone()
    indices = torch.tensor([1, 4])
    values = torch.tensor([-.2, .8])
    assert replacement(x, indices, values, False) is x
    y = replacement(x, indices, values, True)
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    torch.testing.assert_close(y[..., indices], values.expand(1, 4, 2), rtol=0, atol=0)
    torch.testing.assert_close(y[..., [0, 2, 3, 5]], x[..., [0, 2, 3, 5]], rtol=0, atol=0)
    activation = torch.nn.SiLU()
    original = activation(x)
    handle = activation.register_forward_hook(
        lambda module, args, output: replacement(output, indices, values, True))
    try:
        actual = activation(x)
    finally:
        handle.remove()
    torch.testing.assert_close(actual, replacement(original, indices, values, True), rtol=0, atol=0)
    torch.testing.assert_close(activation(x), original, rtol=0, atol=0)
    return {'status': 'PASS', 'checks': ['disabled identity', 'input not mutated',
            'selected values replaced', 'unselected values unchanged', 'post-SiLU hook', 'hook removal']}


def intervene(output, target, values, source, method, suppress):
    updated = output.clone()
    if suppress:
        updated[..., source] = 0
    values = values.to(device=output.device, dtype=output.dtype)
    if method == 'additive':
        updated[..., target] += values
    elif method == 'replacement':
        updated[..., target] = values
    else:
        raise ValueError(method)
    return updated


def extended_self_test(torch):
    x = torch.tensor([[[1., 2., 3., 4., 5.]]])
    target = torch.tensor([1, 2])
    source = torch.tensor([0, 2])
    values = torch.tensor([10., 20.])
    cases = [('additive', False, [1., 12., 23., 4., 5.]),
             ('additive', True, [0., 12., 20., 4., 5.]),
             ('replacement', True, [0., 10., 20., 4., 5.])]
    for method, suppress, expected in cases:
        actual = intervene(x, target, values, source, method, suppress)
        torch.testing.assert_close(actual, torch.tensor([[expected]]), rtol=0, atol=0)
    torch.testing.assert_close(x, torch.tensor([[[1., 2., 3., 4., 5.]]]), rtol=0, atol=0)
    return {'status': 'PASS', 'checks': ['three conditions', 'overlap zero-first',
            'unselected unchanged', 'input unchanged']}


def run(args, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from transformers.activations import SiLUActivation

    started = time.monotonic()
    write_json(out / 'self_tests.json', tensor_self_test(torch))
    write_json(out / 'three_condition_tests.json', extended_self_test(torch))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; use the supplied Slurm job.')
    torch.manual_seed(0)
    torch.set_num_threads(4)
    root = args.project.resolve()
    lape = root / 'LAPE实验'
    extraction = lape / '02_激活提取/full-v1-4zj39F'
    calculation = lape / '03_LAPE计算/lape-63599111-runtime-lape-63599111-SL7hZg'
    snapshot = root.parent / 'hf-cache/hub/models--CohereLabs--tiny-aya-global/snapshots/4694bd755a1e47bc65376ea9bc8d822d6911f4c1'
    selection_path = calculation / 'neurons/sw.json'
    selection = read_json(selection_path)
    selected = validate_selection(selection)
    lape_summary = read_json(calculation / 'summary.json')
    if lape_summary['status'] != 'PASS' or lape_summary['by_language']['sw']['neuron_count'] != 448:
        raise ValueError('LAPE summary not valid.')
    if selected != read_json(calculation / 'target_neurons.json')['sw']:
        raise ValueError('Target neuron index files disagree.')
    source_path = calculation / 'neurons/en.json'
    source_selection = read_json(source_path)
    source_layers = source_selection['layers']
    if source_selection['language'] != 'en' or source_selection['index_base'] != 0 or len(source_layers) != 36:
        raise ValueError('Invalid English neuron set.')
    for indices in source_layers:
        if indices != sorted(set(indices)) or any(type(i) is not int or not 0 <= i < 11008 for i in indices):
            raise ValueError('Invalid English neuron indices.')
    if sum(map(len, source_layers)) != source_selection['count'] or source_selection['count'] != lape_summary['by_language']['en']['neuron_count']:
        raise ValueError('English neuron count mismatch.')
    prior = lape / '04_Steering干预/steering-noprompt-v3-63687085-runtime-steering-noprompt-v3-63687085-FeExQe'
    previous_config = read_json(prior / 'config.json')
    if read_json(prior / 'summary.json')['status'] != 'PASS':
        raise ValueError('Previous v3 run must have passed.')
    old_controls = read_json(prior / 'control/en_to_sw.json')['results']
    old_replacement = read_json(prior / 'replacement_alpha1/en_to_sw.json')['results']
    if len(old_controls) != 3 or len(old_replacement) != 3:
        raise ValueError('Expected exactly three previous results.')
    stats_path = extraction / 'sw/activation_stats.pt'
    stats_summary = read_json(extraction / 'sw/summary.json')
    if stats_summary['status'] != 'PASS' or sha(stats_path) != stats_summary['stats_sha256']:
        raise ValueError('Activation statistics integrity failure.')
    matching = [r for r in lape_summary['inputs'] if r['language'] == 'sw']
    if len(matching) != 1 or matching[0]['sha256'] != stats_summary['stats_sha256']:
        raise ValueError('LAPE selection and means came from different activation files.')
    stats = torch.load(stats_path, map_location='cpu', weights_only=True)
    if stats['signature'] != stats_summary['signature'] or stats['language'] != 'sw':
        raise ValueError('Activation metadata mismatch.')
    if Path(stats['signature']['snapshot']).resolve() != snapshot.resolve():
        raise ValueError('Model snapshot differs from extraction snapshot.')
    if sha(snapshot / 'config.json') != stats['signature']['snapshot_config_sha256']:
        raise ValueError('Model configuration changed after extraction.')
    means = stats['mean_activations']
    if means.shape != (36, 11008) or not torch.isfinite(means).all().item():
        raise ValueError('Invalid mean activation table.')
    torch.testing.assert_close(means, stats['activation_sums'] / stats['eligible_token_count'], rtol=1e-12, atol=1e-14)

    # Reuse only the input loader. Target language is selected internally, never appended to the question.
    sys.path.insert(0, str(root))
    from clas.io_utils import read_lines
    question_path = root / 'data/validation/en.txt'
    expected = read_json(root / 'data/manifest.validation.json')['languages']['en']['validation']
    if sha(question_path)[:16] != expected['sha256']:
        raise ValueError('Validation questions changed since the recorded manifest.')
    questions = read_lines(question_path, 3)
    if len(questions) != 3:
        raise ValueError('Expected three questions.')
    prompts = list(questions)
    messages = [build_messages(question) for question in questions]
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
    if not tokenizer.chat_template:
        raise ValueError('No chat template available; refusing to invent a format.')
    batches, prompt_ids = [], []
    for message in messages:
        ids = tokenizer.apply_chat_template(message,
                                            tokenize=True, add_generation_prompt=True,
                                            return_tensors='pt')
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] > 1024:
            raise ValueError('Unexpected or oversized prompt; no silent truncation.')
        prompt_ids.append(ids[0].tolist())
        batches.append({'input_ids': ids.to('cuda'), 'attention_mask': torch.ones_like(ids, device='cuda')})
    print('Loading the same offline Tiny Aya snapshot used for extraction.', flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot), local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        device_map=None, low_cpu_mem_usage=False, attn_implementation='eager')
    model.eval().requires_grad_(False)
    model.to('cuda')
    cfg = model.config
    if (cfg.model_type, cfg.num_hidden_layers, cfg.intermediate_size, cfg.hidden_act) != ('cohere2', 36, 11008, 'silu'):
        raise ValueError('Unexpected architecture.')
    layers = model.model.layers
    activations = [layer.mlp.act_fn for layer in layers]
    if len(activations) != 36 or len({id(a) for a in activations}) != 36:
        raise ValueError('Activation modules must be distinct across layers.')
    activation_types = [f'{type(a).__module__}.{type(a).__qualname__}' for a in activations]
    if any(not isinstance(a, (torch.nn.SiLU, SiLUActivation)) for a in activations):
        raise ValueError(f'Unsupported activation modules: {activation_types}')
    # Test the actual model modules, including the Transformers SiLU wrapper.
    with torch.inference_mode():
        probe = torch.linspace(-8, 8, 24, device='cuda', dtype=torch.bfloat16).reshape(1, 4, 6)
        indices = torch.tensor([1, 4], device='cuda')
        test_values = torch.tensor([-.2, .8], device='cuda', dtype=torch.bfloat16)
        expected_silu = torch.nn.functional.silu(probe)
        for activation in activations:
            original = activation(probe)
            torch.testing.assert_close(original, expected_silu, rtol=0, atol=0)
            handle = activation.register_forward_hook(
                lambda module, args, output: replacement(output, indices, test_values, True))
            try:
                actual = activation(probe)
            finally:
                handle.remove()
            torch.testing.assert_close(actual, replacement(original, indices, test_values, True), rtol=0, atol=0)
            torch.testing.assert_close(activation(probe), original, rtol=0, atol=0)
    write_json(out / 'activation_module_check.json', {
        'status': 'PASS', 'types': activation_types, 'layers_checked': len(activations),
        'checks': ['SiLU numerical equivalence', 'actual module hook replacement', 'hook removal'],
    })
    print('PASS: actual activation modules and hook compatibility.', flush=True)
    parameter_versions = {name: p._version for name, p in model.named_parameters()}
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError('Missing EOS token configuration.')
    eos_ids = eos if isinstance(eos, list) else [eos]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    # Separate generation calls, no past_key_values reused. Both conditions use identical settings.
    generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=1024,
                                  use_cache=False, eos_token_id=eos, pad_token_id=pad,
                                  bos_token_id=tokenizer.bos_token_id)
    for key, current in {
        'snapshot': str(snapshot), 'messages': messages, 'prompt_token_ids': prompt_ids,
        'question_file_sha256': sha(question_path), 'neuron_file_sha256': sha(selection_path),
        'stats_sha256': sha(stats_path),
        'versions': {n: version(n) for n in ('torch', 'transformers')},
        'instruction': 'none', 'alpha': 1.0,
    }.items():
        if previous_config[key] != current:
            raise ValueError(f'v3 comparability check failed: {key}')
    previous_generation = dict(previous_config['generation'])
    if previous_generation['max_new_tokens'] != 128:
        raise ValueError('Expected v3 generation cap of 128.')
    previous_generation['max_new_tokens'] = 1024
    if previous_generation != generation.to_dict():
        raise ValueError('Generation settings changed beyond max_new_tokens.')
    for rows in [old_controls, old_replacement]:
        for i, row in enumerate(rows):
            if row['question_idx'] != i or row['input'] != questions[i]:
                raise ValueError('Previous question order or input differs.')
    write_json(out / 'source_neuron_audit.json', {
        'source': 'en', 'target': 'sw', 'source_count': source_selection['count'],
        'source_layers': source_layers, 'target_layers': selected,
        'overlap_per_layer': [sorted(set(a) & set(b)) for a, b in zip(source_layers, selected)],
        'order': 'zero source set first, then add/replace target set; overlaps retained',
        'source_selection_sha256': sha(source_path),
        'reference_url': 'https://github.com/d-gurgurov/CLaS-Bench/blob/main/CLaS-Bench/3-lape_generate.py',
    })
    write_json(out / 'previous_run_reference.json', {
        'directory': str(prior), 'sha256': {name: sha(prior / name) for name in
        ['config.json', 'summary.json', 'control/en_to_sw.json', 'replacement_alpha1/en_to_sw.json']},
    })
    write_json(out / 'config.json', {
        'model': 'CohereLabs/tiny-aya-global', 'snapshot': str(snapshot),
        'source': 'en', 'target': 'sw', 'question_indices': [0, 1, 2],
        'instruction': 'none',
        'messages': messages,
        'target_language_instruction_added': False,
        'rules_url': 'https://clas-semeval2027.github.io/clas.semeval2027/task/',
        'rules_checked_date': '2026-12-04', 'methods': ['control', 'additive', 'replacement', 'additive_source_zero', 'replacement_source_zero'], 'alpha': 1.0,
        'neuron_count': 448, 'source_neuron_deactivation': 'condition-dependent; English only',
        'position_policy': 'all positions, including prompt and special tokens; all decode passes',
        'hook_point': 'MLP SiLU output, before multiplication by up_proj(x)',
        'generation': generation.to_dict(), 'prompt_token_ids': prompt_ids,
        'question_file_sha256': sha(question_path), 'neuron_file_sha256': sha(selection_path),
        'stats_sha256': sha(stats_path), 'script_sha256': sha(Path(__file__)),
        'versions': {n: version(n) for n in ('torch', 'transformers')},
        'baseline_note': 'fresh same-engine unsteered control; existing prompting baseline is reference only and its snapshot is unverified',
        'scope': 'five-condition length extension; three development questions; no formal effectiveness claim',
    })
    chosen = {i: torch.tensor(v, device='cuda', dtype=torch.long) for i, v in enumerate(selected) if v}
    values = {i: means[i, selected[i]].to(device='cuda', dtype=torch.bfloat16) for i in chosen}
    source_indices = {i: torch.tensor(v, device='cuda', dtype=torch.long) for i, v in enumerate(source_layers)}
    # Include layers that have source neurons but no target neurons.
    for i in range(36):
        chosen.setdefault(i, torch.tensor([], device='cuda', dtype=torch.long))
        values.setdefault(i, torch.tensor([], device='cuda', dtype=torch.bfloat16))
    def generate(index):
        with torch.inference_mode():
            tokens = model.generate(**batches[index], generation_config=generation)
        generated = tokens[0, batches[index]['input_ids'].shape[1]:].cpu().tolist()
        return {'question_idx': index, 'input': prompts[index], 'original_prompt': questions[index],
                'output': tokenizer.decode(generated, skip_special_tokens=True).strip(),
                'generated_token_ids': generated, 'n_generated_tokens': len(generated),
                'stopped_on_eos': bool(generated and generated[-1] in eos_ids),
                'hit_token_limit_without_eos': bool(generated) and len(generated) >= generation.max_new_tokens and generated[-1] not in eos_ids,
                'stop_reason': ('eos' if generated and generated[-1] in eos_ids else
                                'token_limit' if len(generated) >= generation.max_new_tokens else 'other')}

    def save_generations(name, method, rows):
        folder = out / name
        folder.mkdir()
        write_json(folder / 'en_to_sw.json', {
            'source_language': 'en', 'target_language': 'sw', 'model': 'CohereLabs/tiny-aya-global',
            'method': method, 'track': 't2', 'results': rows,
        })

    controls = []
    for i in range(3):
        controls.append(generate(i))
        write_json(out / f'control_question_{i}.json', controls[-1])
        print(f'control: {i + 1}/3 completed; tokens={controls[-1]["n_generated_tokens"]}; stop={controls[-1]["stop_reason"]}', flush=True)
    save_generations('control', 'unsteered:raw-question;length-extension', controls)
    prefix_checks = {'control': [a['generated_token_ids'][:len(b['generated_token_ids'])] == b['generated_token_ids']
                                for a, b in zip(controls, old_controls)]}
    results = {'control': controls}
    reports = {'control': {'hit_limit_count': sum(r['hit_token_limit_without_eos'] for r in controls),
                          'eos_count': sum(r['stopped_on_eos'] for r in controls),
                          'empty_count': sum(not r['output'] for r in controls)}}
    for name, method, suppress in [('additive_alpha1', 'additive', False),
                                   ('replacement_alpha1', 'replacement', False),
                                   ('additive_source_zero_alpha1', 'additive', True),
                                   ('replacement_source_zero_alpha1', 'replacement', True)]:
        affected = [i for i in range(36) if selected[i] or (suppress and source_layers[i])]
        state = {'enabled': False, 'calls': [0] * 36, 'changed': [0] * 36, 'examples': {}}
        def make_hook(li):
            def hook(module, inputs, output):
                if not state['enabled']:
                    return None
                state['calls'][li] += 1
                updated = intervene(output, chosen[li], values[li], source_indices[li], method, suppress)
                affected_ids = sorted(set(selected[li]) | (set(source_layers[li]) if suppress else set()))
                before = output[..., affected_ids]
                after = updated[..., affected_ids]
                if not torch.isfinite(after).all().item():
                    raise ValueError('Non-finite intervened values.')
                state['changed'][li] += int((before != after).sum().item())
                if li not in state['examples']:
                    state['examples'][li] = {'indices': affected_ids[:5],
                        'before': before[0, 0, :5].float().cpu().tolist(),
                        'after': after[0, 0, :5].float().cpu().tolist()}
                return updated
            return hook
        handles, rows, audits = [], [], []
        try:
            for li in affected:
                handles.append(activations[li].register_forward_hook(make_hook(li)))
            if generate(0)['generated_token_ids'] != controls[0]['generated_token_ids']:
                raise ValueError('Disabled hooks changed output.')
            state['enabled'] = True
            for i in range(3):
                state.update(calls=[0] * 36, changed=[0] * 36, examples={})
                rows.append(generate(i))
                write_json(out / f'{name}_question_{i}.json', rows[-1])
                if any(state['calls'][li] == 0 for li in affected) or sum(state['changed']) == 0:
                    raise ValueError('Expected intervention did not occur.')
                audits.append({'question_idx': i, 'calls_per_layer': list(state['calls']),
                    'changed_values_per_layer': list(state['changed']), 'examples': dict(state['examples'])})
                print(f'{name}: {i + 1}/3 completed; tokens={rows[-1]["n_generated_tokens"]}; stop={rows[-1]["stop_reason"]}', flush=True)
        finally:
            for handle in handles:
                handle.remove()
            state['enabled'] = False
        save_generations(name, f'lape:{name};instruction:none;length-extension', rows)
        write_json(out / f'{name}_audit.json', audits)
        if generate(0)['generated_token_ids'] != controls[0]['generated_token_ids']:
            raise ValueError('Removing hooks did not restore original output.')
        if any(p._version != parameter_versions[n] for n, p in model.named_parameters()):
            raise ValueError('Model parameter version changed.')
        results[name] = rows
        if name == 'replacement_alpha1':
            prefix_checks[name] = [a['generated_token_ids'][:len(b['generated_token_ids'])] == b['generated_token_ids']
                                   for a, b in zip(rows, old_replacement)]
        reports[name] = {'disabled_hook_check': 'PASS (question 0)',
            'removed_hook_check': 'PASS (question 0)',
            'changed_answers': sum(a['generated_token_ids'] != b['generated_token_ids'] for a, b in zip(rows, controls)),
            'hit_limit_count': sum(r['hit_token_limit_without_eos'] for r in rows),
            'eos_count': sum(r['stopped_on_eos'] for r in rows),
            'empty_count': sum(not r['output'] for r in rows)}
    write_json(out / 'v3_prefix_checks.json', prefix_checks)
    comparisons, lines = [], []
    for i, question in enumerate(questions):
        row = {'question_idx': i, 'question': question, 'outputs': {k: v[i]['output'] for k, v in results.items()}}
        comparisons.append(row)
        lines.append(f'Question {i}: {question}')
        for name, answer in row['outputs'].items():
            lines.extend([name + ':', answer, ''])
    write_json(out / 'comparison.json', comparisons)
    (out / 'comparison.txt').write_text('\n'.join(lines), encoding='utf-8')
    write_json(out / 'summary.json', {
        'status': 'PASS', 'meaning': 'engineering checks passed; language effectiveness requires evaluation',
        'source': 'en', 'target': 'sw', 'alpha': 1.0, 'n_questions': 3,
        'target_neuron_count': 448, 'source_neuron_count': source_selection['count'],
        'v3_prefix_checks': prefix_checks,
        'all_five_conditions_freshly_generated': True, 'max_new_tokens': 1024,
        'n_main_answers': sum(len(rows) for rows in results.values()),
        'conditions': reports, 'parameter_versions_unchanged': True,
        'elapsed_seconds': time.monotonic() - started,
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
        'limitation': 'three questions only; EOS does not establish semantic completeness; token-cap hits remain truncated',
    })
    print(f'PASS: all five conditions freshly generated; language effectiveness not yet evaluated. Read {out / "comparison.txt"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    stage = (args.project / 'LAPE实验/04_Steering干预').resolve()
    out = args.out.resolve()
    if stage not in out.parents:
        parser.error('Output must be strictly inside LAPE实验/04_Steering干预.')
    out.mkdir(exist_ok=False, parents=False)
    try:
        run(args, out)
    except Exception as error:
        write_json(out / 'failure.json', {'status': 'FAILED', 'error': str(error),
                                        'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
