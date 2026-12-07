#!/usr/bin/env python3
"""Three English questions: no intervention vs post-SiLU Swahili replacement, alpha=1."""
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


def run(args, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from transformers.activations import SiLUActivation

    started = time.monotonic()
    write_json(out / 'self_tests.json', tensor_self_test(torch))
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
    generation = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=128,
                                  use_cache=False, eos_token_id=eos, pad_token_id=pad,
                                  bos_token_id=tokenizer.bos_token_id)
    write_json(out / 'config.json', {
        'model': 'CohereLabs/tiny-aya-global', 'snapshot': str(snapshot),
        'source': 'en', 'target': 'sw', 'question_indices': [0, 1, 2],
        'instruction': 'none',
        'messages': messages,
        'target_language_instruction_added': False,
        'rules_url': 'https://clas-semeval2027.github.io/clas.semeval2027/task/',
        'rules_checked_date': '2026-12-04', 'method': 'replacement', 'alpha': 1.0,
        'neuron_count': 448, 'source_neuron_deactivation': False,
        'position_policy': 'all positions, including prompt and special tokens; all decode passes',
        'hook_point': 'MLP SiLU output, before multiplication by up_proj(x)',
        'generation': generation.to_dict(), 'prompt_token_ids': prompt_ids,
        'question_file_sha256': sha(question_path), 'neuron_file_sha256': sha(selection_path),
        'stats_sha256': sha(stats_path), 'script_sha256': sha(Path(__file__)),
        'versions': {n: version(n) for n in ('torch', 'transformers')},
        'baseline_note': 'fresh same-engine unsteered control; existing prompting baseline is reference only and its snapshot is unverified',
        'scope': 'engineering smoke test; not independent evaluation or hyperparameter selection',
    })
    chosen = {i: torch.tensor(v, device='cuda', dtype=torch.long) for i, v in enumerate(selected) if v}
    values = {i: means[i, selected[i]].to(device='cuda', dtype=torch.bfloat16) for i in chosen}
    state = {'enabled': False, 'calls': [0] * 36, 'changed_values': [0] * 36, 'examples': {}}

    def make_hook(layer_index):
        def hook(module, inputs, output):
            state['calls'][layer_index] += 1
            if not state['enabled']:
                return None
            indices = chosen[layer_index]
            target = values[layer_index]
            current = output[..., indices]
            if not torch.isfinite(current).all().item():
                raise ValueError('Non-finite selected activations.')
            state['changed_values'][layer_index] += int((current != target).sum().item())
            if layer_index not in state['examples']:
                state['examples'][layer_index] = {
                    'neuron_indices': selected[layer_index][:5],
                    'before_first_position': current[0, 0, :5].float().cpu().tolist(),
                    'replacement_values': target[:5].float().cpu().tolist(),
                }
            return replacement(output, indices, target, True)
        return hook

    def generate(index):
        with torch.inference_mode():
            tokens = model.generate(**batches[index], generation_config=generation)
        generated = tokens[0, batches[index]['input_ids'].shape[1]:].cpu().tolist()
        return {'question_idx': index, 'input': prompts[index], 'original_prompt': questions[index],
                'output': tokenizer.decode(generated, skip_special_tokens=True).strip(),
                'generated_token_ids': generated, 'n_generated_tokens': len(generated),
                'stopped_on_eos': bool(generated and generated[-1] in eos_ids),
                'hit_token_limit_without_eos': len(generated) >= 128 and generated[-1] not in eos_ids}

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
        print(f'Control {i + 1}/3 completed.', flush=True)
    save_generations('control', 'unsteered:raw-question;transformers;smoke', controls)
    handles = []
    interventions = []
    audits = []
    try:
        for layer_index in chosen:
            handles.append(activations[layer_index].register_forward_hook(make_hook(layer_index)))
        disabled = generate(0)
        if disabled['generated_token_ids'] != controls[0]['generated_token_ids']:
            raise ValueError('Disabled hooks changed generated token IDs.')
        write_json(out / 'disabled_hook_check.json', {'status': 'PASS', 'question_idx': 0,
                                                     'generated_token_ids': disabled['generated_token_ids']})
        state['enabled'] = True
        for i in range(3):
            state.update(calls=[0] * 36, changed_values=[0] * 36, examples={})
            interventions.append(generate(i))
            if any(state['calls'][li] < 1 for li in chosen) or sum(state['changed_values']) < 1:
                raise ValueError('Expected intervention was not applied.')
            audits.append({'question_idx': i, 'hook_calls_per_layer': list(state['calls']),
                           'changed_values_per_layer': list(state['changed_values']),
                           'examples': dict(state['examples'])})
            print(f'Replacement {i + 1}/3 completed.', flush=True)
    finally:
        for handle in handles:
            handle.remove()
        state['enabled'] = False
    save_generations('replacement_alpha1', 'lape:replacement:alpha1:target-only;instruction:none;smoke', interventions)
    write_json(out / 'intervention_audit.json', audits)
    restored = generate(0)
    if restored['generated_token_ids'] != controls[0]['generated_token_ids']:
        raise ValueError('Removing hooks did not restore original generated token IDs.')
    if any(p._version != parameter_versions[name] for name, p in model.named_parameters()):
        raise ValueError('A model parameter version changed during this run.')
    comparisons = []
    for control, steered in zip(controls, interventions):
        comparisons.append({'question_idx': control['question_idx'], 'question': control['original_prompt'],
                            'control': control['output'], 'replacement_alpha1': steered['output'],
                            'same_generated_tokens': control['generated_token_ids'] == steered['generated_token_ids'],
                            'control_hit_limit': control['hit_token_limit_without_eos'],
                            'replacement_hit_limit': steered['hit_token_limit_without_eos']})
    write_json(out / 'comparison.json', comparisons)
    lines = []
    for row in comparisons:
        lines.extend([f'Question {row["question_idx"]}: {row["question"]}',
                      'CONTROL:', row['control'], 'REPLACEMENT alpha=1:', row['replacement_alpha1'], ''])
    (out / 'comparison.txt').write_text('\n'.join(lines), encoding='utf-8')
    write_json(out / 'summary.json', {
        'status': 'PASS', 'meaning': 'engineering checks passed; language quality/effectiveness not yet evaluated',
        'source': 'en', 'target': 'sw', 'n_questions': 3, 'neuron_count': 448,
        'disabled_hooks_token_equality': 'PASS (question 0)',
        'removed_hooks_token_equality': 'PASS (question 0)', 'parameter_versions_unchanged': True,
        'questions_with_changed_generated_tokens': sum(not r['same_generated_tokens'] for r in comparisons),
        'control_hit_limit_count': sum(r['control_hit_limit'] for r in comparisons),
        'replacement_hit_limit_count': sum(r['replacement_hit_limit'] for r in comparisons),
        'empty_control_count': sum(not r['output'] for r in controls),
        'empty_replacement_count': sum(not r['output'] for r in interventions),
        'elapsed_seconds': time.monotonic() - started,
        'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
        'baseline_revision_verified': False,
    })
    print(f'PASS: steering engineering checks. Read {out / "comparison.txt"}', flush=True)
    print('PASS does not mean improved LFS, OR, LQ or LSS.', flush=True)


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
