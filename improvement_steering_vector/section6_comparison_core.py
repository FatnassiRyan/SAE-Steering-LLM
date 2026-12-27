import os
import json
import shutil
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import matplotlib.pyplot as plt

from utils import load_sae

torch.set_grad_enabled(False)

LAN_ORDER = ['en', 'es', 'fr', 'ja', 'ko', 'pt', 'th', 'vi', 'zh', 'ar']
LAN_NAME = {
    'en': 'English',
    'es': 'Spanish',
    'fr': 'French',
    'ja': 'Japanese',
    'ko': 'Korean',
    'pt': 'Portuguese',
    'th': 'Thai',
    'vi': 'Vietnamese',
    'zh': 'Chinese',
    'ar': 'Arabic',
}


@dataclass
class SimpleArgs:
    model: str
    model_path: str


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='gemma-2-2b', type=str)
    parser.add_argument('--model_path', required=True, type=str)
    parser.add_argument('--data_path', default='./data/multilingual_data.jsonl', type=str)

    parser.add_argument('--source_lan', required=True, type=str, choices=LAN_ORDER)
    parser.add_argument('--target_lan', required=True, type=str, choices=LAN_ORDER)

    parser.add_argument('--layer', default=20, type=int, help='start layer')
    parser.add_argument('--num_prompts', default=50, type=int)
    parser.add_argument('--eval_size', default=30, type=int)
    parser.add_argument('--topk_feature_num', default=2, type=int)

    parser.add_argument('--soft_tau', default=0.0, type=float)
    parser.add_argument('--soft_alpha', default=5.0, type=float)
    parser.add_argument('--include_soft_2layers', action='store_true')

    parser.add_argument(
        '--sv_pooling',
        default='both',
        choices=['mean', 'last', 'both'],
        help='How to build steering vectors.',
    )
    parser.add_argument(
        '--save_dir',
        default='./results/section6_full_reproduction_comparison',
        type=str,
    )
    return parser.parse_args()


def load_model_and_tokenizer(model_path: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map='auto',
        torch_dtype='auto',
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    return model, tokenizer


def read_data(data_path: str) -> pd.DataFrame:
    return pd.read_json(data_path, lines=True)


def get_language_subset(df: pd.DataFrame, lan: str, n: int) -> List[str]:
    return df[df['lan'] == lan]['text'].head(n).tolist()


def build_identification_prompt(text: str) -> str:
    return (
        'Identify the language of the following text in one word.\n'
        f'Text: {text}\n'
        'Language:'
    )


def _collect_layer_hidden(model, tokenizer, texts: List[str], layer: int, desc: str):
    device = model.device
    collected = []

    def hook_fn(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hook_fn.hidden = hidden.detach()

    hook_fn.hidden = None
    handle = model.model.layers[layer].register_forward_hook(hook_fn)

    for text in tqdm(texts, desc=desc):
        prompt = build_identification_prompt(text)
        enc = tokenizer(
            prompt,
            return_tensors='pt',
            padding=True,
            truncation=True,
        ).to(device)

        hook_fn.hidden = None
        _ = model(**enc)
        hidden = hook_fn.hidden
        collected.append((hidden.cpu(), enc['attention_mask'].cpu()))

    handle.remove()
    return collected


def extract_last_token_hidden(model, tokenizer, texts: List[str], layer: int) -> torch.Tensor:
    states_and_masks = _collect_layer_hidden(
        model, tokenizer, texts, layer, f'Collect last-token states L{layer}'
    )
    vectors = []
    for hidden, attention_mask in states_and_masks:
        last_idx = int(attention_mask.sum(dim=1).item()) - 1
        vectors.append(hidden[:, last_idx, :])
    return torch.cat(vectors, dim=0)


def extract_mean_prompt_hidden(model, tokenizer, texts: List[str], layer: int) -> torch.Tensor:
    states_and_masks = _collect_layer_hidden(
        model, tokenizer, texts, layer, f'Collect mean prompt states L{layer}'
    )
    vectors = []
    for hidden, attention_mask in states_and_masks:
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        masked_hidden = hidden * mask
        token_count = mask.sum(dim=1).clamp(min=1.0)
        mean_hidden = masked_hidden.sum(dim=1) / token_count
        vectors.append(mean_hidden)
    return torch.cat(vectors, dim=0)


def compute_steering_vector(
    model,
    tokenizer,
    df,
    source_lan: str,
    target_lan: str,
    layer: int,
    num_prompts: int,
    pooling: str,
) -> torch.Tensor:
    print(f'[1/6] Building {pooling} steering vector at layer {layer}: {source_lan} -> {target_lan}')
    source_texts = get_language_subset(df, source_lan, num_prompts)
    target_texts = get_language_subset(df, target_lan, num_prompts)

    if pooling == 'mean':
        source_h = extract_mean_prompt_hidden(model, tokenizer, source_texts, layer)
        target_h = extract_mean_prompt_hidden(model, tokenizer, target_texts, layer)
    elif pooling == 'last':
        source_h = extract_last_token_hidden(model, tokenizer, source_texts, layer)
        target_h = extract_last_token_hidden(model, tokenizer, target_texts, layer)
    else:
        raise ValueError(f'Unsupported pooling mode: {pooling}')

    v = target_h.mean(dim=0) - source_h.mean(dim=0)
    return v.to(model.device)


class SteeringRunner:
    def __init__(self, model, tokenizer, model_name: str, model_path: str):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.model_path = model_path
        self.hooks = []

    def clear_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def add_sv_hook(self, layer: int, steering_vector: torch.Tensor):
        def hook_fn(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            new_hidden = hidden + steering_vector.view(1, 1, -1).to(hidden.dtype)
            if isinstance(output, tuple):
                return (new_hidden,) + output[1:]
            return new_hidden

        h = self.model.model.layers[layer].register_forward_hook(hook_fn)
        self.hooks.append(h)

    def add_sae_binary_hook(self, layer: int, steering_vector: torch.Tensor, source_lan: str, topk_feature_num: int):
        args_like = SimpleArgs(model=self.model_name, model_path=self.model_path)
        sae = load_sae(layer, args_like)

        top_idx_path = f'./sae_acts/{self.model_name}/layer_{layer}/top_index_per_lan_magnitude.pth'
        top_index_per_lan = torch.load(top_idx_path, weights_only=True)

        lan_id = LAN_ORDER.index(source_lan)
        feat_idx = top_index_per_lan[lan_id, :topk_feature_num]

        def hook_fn(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output

            if 'Llama' in self.model_name:
                sae_acts = sae.encode(hidden.to(torch.bfloat16))
            else:
                sae_acts = sae.encode(hidden.to(torch.float32))

            selected = sae_acts[..., feat_idx]
            gate = (selected > 0).any(dim=-1, keepdim=True).to(hidden.dtype)

            new_hidden = hidden + gate * steering_vector.view(1, 1, -1).to(hidden.dtype)
            if isinstance(output, tuple):
                return (new_hidden,) + output[1:]
            return new_hidden

        h = self.model.model.layers[layer].register_forward_hook(hook_fn)
        self.hooks.append(h)

    def add_sae_soft_hook(
        self,
        layer: int,
        steering_vector: torch.Tensor,
        source_lan: str,
        topk_feature_num: int,
        tau: float,
        alpha: float,
    ):
        args_like = SimpleArgs(model=self.model_name, model_path=self.model_path)
        sae = load_sae(layer, args_like)

        top_idx_path = f'./sae_acts/{self.model_name}/layer_{layer}/top_index_per_lan_magnitude.pth'
        top_index_per_lan = torch.load(top_idx_path, weights_only=True)

        lan_id = LAN_ORDER.index(source_lan)
        feat_idx = top_index_per_lan[lan_id, :topk_feature_num]

        def hook_fn(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output

            if 'Llama' in self.model_name:
                sae_acts = sae.encode(hidden.to(torch.bfloat16))
            else:
                sae_acts = sae.encode(hidden.to(torch.float32))

            selected = sae_acts[..., feat_idx]
            score = selected.mean(dim=-1, keepdim=True)
            gate = torch.sigmoid(alpha * (score - tau)).to(hidden.dtype)

            new_hidden = hidden + gate * steering_vector.view(1, 1, -1).to(hidden.dtype)
            if isinstance(output, tuple):
                return (new_hidden,) + output[1:]
            return new_hidden

        h = self.model.model.layers[layer].register_forward_hook(hook_fn)
        self.hooks.append(h)

    def ce_loss_for_target_label(self, text: str, forced_label: str) -> float:
        device = self.model.device
        prompt = build_identification_prompt(text)
        full = prompt + ' ' + forced_label

        enc_full = self.tokenizer(full, return_tensors='pt').to(device)
        enc_prompt = self.tokenizer(prompt, return_tensors='pt').to(device)

        labels = enc_full.input_ids.clone()
        prompt_len = enc_prompt.input_ids.shape[1]
        labels[:, :prompt_len] = -100

        outputs = self.model(
            input_ids=enc_full.input_ids,
            attention_mask=enc_full.attention_mask,
            labels=labels,
        )
        return float(outputs.loss.item())


def evaluate_adversarial_language_identification(
    runner: SteeringRunner,
    df: pd.DataFrame,
    source_lan: str,
    target_lan: str,
    eval_size: int,
) -> Dict[str, float]:
    source_texts = get_language_subset(df, source_lan, eval_size)

    adv_losses = []
    for text in tqdm(source_texts, desc=f'Adv eval {source_lan}->{target_lan}'):
        adv_losses.append(runner.ce_loss_for_target_label(text, LAN_NAME[target_lan]))

    other_losses = []
    other_langs = [lan for lan in LAN_ORDER if lan != source_lan]

    for lan in tqdm(other_langs, desc='Other-language CE'):
        texts = get_language_subset(df, lan, min(10, eval_size))
        for text in texts:
            other_losses.append(runner.ce_loss_for_target_label(text, LAN_NAME[lan]))

    return {
        'x': float(sum(other_losses) / max(len(other_losses), 1)),
        'y': float(sum(adv_losses) / max(len(adv_losses), 1)),
    }


def make_run_name(args) -> str:
    layer1 = args.layer
    layer2 = args.layer + 1
    layer3 = args.layer + 2
    return (
        f'{args.model}_{args.source_lan}_to_{args.target_lan}_'
        f'L{layer1}_{layer2}_{layer3}_np{args.num_prompts}_ev{args.eval_size}_'
        f'topk{args.topk_feature_num}_pool-{args.sv_pooling}'
    )


def init_payload(args) -> Dict:
    return {
        'meta': {
            'model': args.model,
            'source_lan': args.source_lan,
            'target_lan': args.target_lan,
            'original_language': LAN_NAME[args.source_lan],
            'target_language': LAN_NAME[args.target_lan],
            'layers': [args.layer, args.layer + 1, args.layer + 2],
            'sv_pooling': args.sv_pooling,
        },
        'points': {
            'no_steering': None,
            'mean': {},
            'last': {},
        },
    }


def save_payload(payload: Dict, out_dir: str):
    out_path = os.path.join(out_dir, 'results.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def plot_comparison(payload: Dict, out_dir: str):
    points = payload['points']
    original_language = payload['meta']['original_language']

    plt.figure(figsize=(8.6, 6.8))

    no_sv = points['no_steering']
    if no_sv is not None:
        plt.scatter(no_sv['x'], no_sv['y'], marker='D', s=180, label='No SV')
        plt.annotate('No SV', (no_sv['x'], no_sv['y']), xytext=(8, 8), textcoords='offset points', fontsize=11)

    def plot_family(family_key: str, pretty_name: str, sv_style: str, sae_style: str):
        family = points[family_key]
        sv_keys = ['sv_1layers', 'sv_2layers', 'sv_3layers']
        sae_keys = ['sae_1layers', 'sae_2layers', 'sae_3layers']

        sv_pts = [(family[k]['x'], family[k]['y']) for k in sv_keys if k in family]
        sae_pts = [(family[k]['x'], family[k]['y']) for k in sae_keys if k in family]

        if sv_pts:
            xs, ys = zip(*sv_pts)
            plt.plot(xs, ys, sv_style, linewidth=2.6, markersize=10, label=f'SV ({pretty_name})')
            for idx, k in enumerate(sv_keys):
                if k in family:
                    p = family[k]
                    plt.annotate(f'SV {idx+1}L ({pretty_name})', (p['x'], p['y']), xytext=(8, 8), textcoords='offset points', fontsize=10)

        if sae_pts:
            xs, ys = zip(*sae_pts)
            plt.plot(xs, ys, sae_style, linewidth=2.6, markersize=10, label=f'SAE ({pretty_name})')
            for idx, k in enumerate(sae_keys):
                if k in family:
                    p = family[k]
                    plt.annotate(f'SAE {idx+1}L ({pretty_name})', (p['x'], p['y']), xytext=(8, 8), textcoords='offset points', fontsize=10)

    if points['mean']:
        plot_family('mean', 'mean', '^-', 'o-')
    if points['last']:
        plot_family('last', 'last', '^--', 'o--')

    plt.title(f'Original Language: {original_language}')
    plt.xlabel(f'CE Loss On Flores-10 Without {original_language}.')
    plt.ylabel('CE Loss For Target Token')
    plt.grid(True, alpha=0.35)
    plt.legend()
    plt.annotate('better\n←   ↓', xy=(0.88, 0.15), xycoords='axes fraction', ha='center', va='center', fontsize=16)
    plt.tight_layout()

    plt.savefig(os.path.join(out_dir, 'tradeoff_plot.png'), dpi=220, bbox_inches='tight')
    plt.savefig(os.path.join(out_dir, 'tradeoff_plot.pdf'), bbox_inches='tight')
    plt.close()


def run_method_set(
    runner: SteeringRunner,
    df: pd.DataFrame,
    args,
    pooling_label: str,
    steering_vectors: Dict[int, torch.Tensor],
    out_dir: str,
    payload: Dict,
):
    layer1 = args.layer
    layer2 = args.layer + 1
    layer3 = args.layer + 2

    print(f'[3/6] Evaluating {pooling_label} SV 1L / SAE 1L')
    runner.clear_hooks()
    runner.add_sv_hook(layer1, steering_vectors[layer1])
    payload['points'][pooling_label]['sv_1layers'] = evaluate_adversarial_language_identification(
        runner, df, args.source_lan, args.target_lan, args.eval_size
    )
    save_payload(payload, out_dir)

    runner.clear_hooks()
    runner.add_sae_binary_hook(layer1, steering_vectors[layer1], args.source_lan, args.topk_feature_num)
    payload['points'][pooling_label]['sae_1layers'] = evaluate_adversarial_language_identification(
        runner, df, args.source_lan, args.target_lan, args.eval_size
    )
    save_payload(payload, out_dir)

    print(f'[4/6] Evaluating {pooling_label} SV 2L / SAE 2L')
    runner.clear_hooks()
    runner.add_sv_hook(layer1, steering_vectors[layer1])
    runner.add_sv_hook(layer2, steering_vectors[layer2])
    payload['points'][pooling_label]['sv_2layers'] = evaluate_adversarial_language_identification(
        runner, df, args.source_lan, args.target_lan, args.eval_size
    )
    save_payload(payload, out_dir)

    runner.clear_hooks()
    runner.add_sae_binary_hook(layer1, steering_vectors[layer1], args.source_lan, args.topk_feature_num)
    runner.add_sae_binary_hook(layer2, steering_vectors[layer2], args.source_lan, args.topk_feature_num)
    payload['points'][pooling_label]['sae_2layers'] = evaluate_adversarial_language_identification(
        runner, df, args.source_lan, args.target_lan, args.eval_size
    )
    save_payload(payload, out_dir)

    if args.include_soft_2layers:
        runner.clear_hooks()
        runner.add_sae_soft_hook(layer1, steering_vectors[layer1], args.source_lan, args.topk_feature_num, args.soft_tau, args.soft_alpha)
        runner.add_sae_soft_hook(layer2, steering_vectors[layer2], args.source_lan, args.topk_feature_num, args.soft_tau, args.soft_alpha)
        payload['points'][pooling_label]['sae_soft_2layers'] = evaluate_adversarial_language_identification(
            runner, df, args.source_lan, args.target_lan, args.eval_size
        )
        save_payload(payload, out_dir)

    print(f'[5/6] Evaluating {pooling_label} SV 3L / SAE 3L')
    runner.clear_hooks()
    runner.add_sv_hook(layer1, steering_vectors[layer1])
    runner.add_sv_hook(layer2, steering_vectors[layer2])
    runner.add_sv_hook(layer3, steering_vectors[layer3])
    payload['points'][pooling_label]['sv_3layers'] = evaluate_adversarial_language_identification(
        runner, df, args.source_lan, args.target_lan, args.eval_size
    )
    save_payload(payload, out_dir)

    runner.clear_hooks()
    runner.add_sae_binary_hook(layer1, steering_vectors[layer1], args.source_lan, args.topk_feature_num)
    runner.add_sae_binary_hook(layer2, steering_vectors[layer2], args.source_lan, args.topk_feature_num)
    runner.add_sae_binary_hook(layer3, steering_vectors[layer3], args.source_lan, args.topk_feature_num)
    payload['points'][pooling_label]['sae_3layers'] = evaluate_adversarial_language_identification(
        runner, df, args.source_lan, args.target_lan, args.eval_size
    )
    save_payload(payload, out_dir)

    runner.clear_hooks()


def main():
    args = parse_args()
    if args.source_lan == args.target_lan:
        raise ValueError('source_lan and target_lan must be different.')

    os.makedirs(args.save_dir, exist_ok=True)
    run_name = make_run_name(args)
    out_dir = os.path.join(args.save_dir, run_name)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    payload = init_payload(args)
    save_payload(payload, out_dir)

    print(f'[0/6] Loading model: {args.model_path}')
    df = read_data(args.data_path)
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    runner = SteeringRunner(model, tokenizer, args.model, args.model_path)

    layer1 = args.layer
    layer2 = args.layer + 1
    layer3 = args.layer + 2

    pooling_modes = ['mean', 'last'] if args.sv_pooling == 'both' else [args.sv_pooling]
    steering_vectors_by_pooling: Dict[str, Dict[int, torch.Tensor]] = {}

    for pooling in pooling_modes:
        steering_vectors_by_pooling[pooling] = {
            layer1: compute_steering_vector(model, tokenizer, df, args.source_lan, args.target_lan, layer1, args.num_prompts, pooling),
            layer2: compute_steering_vector(model, tokenizer, df, args.source_lan, args.target_lan, layer2, args.num_prompts, pooling),
            layer3: compute_steering_vector(model, tokenizer, df, args.source_lan, args.target_lan, layer3, args.num_prompts, pooling),
        }

    print('[2/6] Evaluating no_steering')
    runner.clear_hooks()
    payload['points']['no_steering'] = evaluate_adversarial_language_identification(
        runner, df, args.source_lan, args.target_lan, args.eval_size
    )
    save_payload(payload, out_dir)

    for pooling in pooling_modes:
        run_method_set(
            runner=runner,
            df=df,
            args=args,
            pooling_label=pooling,
            steering_vectors=steering_vectors_by_pooling[pooling],
            out_dir=out_dir,
            payload=payload,
        )

    plot_comparison(payload, out_dir)
    save_payload(payload, out_dir)

    print(f'\nSaved results to: {os.path.join(out_dir, "results.json")}')
    print(f'Saved plots to: {out_dir}')


if __name__ == '__main__':
    main()
