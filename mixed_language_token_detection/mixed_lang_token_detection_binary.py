#!/usr/bin/env python3
"""
Binary token-level language detection on mixed-language CSV/XLSX data.

This version compares only the two dataset languages on each row:
- lang_a (host language)
- lang_b (inserted language)

For each token:
- take the top-k SAE features for lang_a
- take the top-k SAE features for lang_b
- sum activations within each group
- predict whichever language has the larger score

Outputs:
- results.json
- variant_metrics.csv
- optional token_predictions.csv
- optional plot PNG/PDF
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import load_sae

torch.set_grad_enabled(False)

LAN_ORDER = ['en', 'es', 'fr', 'ja', 'ko', 'pt', 'th', 'vi', 'zh', 'ar']
LAN_TO_ID = {lan: i for i, lan in enumerate(LAN_ORDER)}


class SimpleArgs:
    def __init__(self, model: str, model_path: str):
        self.model = model
        self.model_path = model_path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='gemma-2-2b', type=str)
    ap.add_argument('--model_path', required=True, type=str)
    ap.add_argument('--input', required=True, type=str, help='Filled mixed CSV/XLSX with TK GT columns.')
    ap.add_argument('--layer', default=20, type=int)
    ap.add_argument('--topk_features', default=1, type=int, help='How many top SAE features per language to sum.')
    ap.add_argument('--output_dir', default='./results/mixed_lang_token_detection_binary', type=str)
    ap.add_argument('--batch_size', default=4, type=int)
    ap.add_argument('--max_rows', default=None, type=int)
    ap.add_argument('--save_predictions', action='store_true')
    ap.add_argument('--plot', action='store_true')
    return ap.parse_args()


def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == '.csv':
        return pd.read_csv(p)
    if p.suffix.lower() in {'.xlsx', '.xls'}:
        return pd.read_excel(p)
    raise ValueError(f'Unsupported file type: {p.suffix}')


def detect_variant_prefixes(columns: List[str]) -> List[str]:
    prefixes = []
    for col in columns:
        if col.startswith('mix_') and col.endswith('_text'):
            prefix = col[:-5]
            if f'{prefix}_gt' in columns:
                prefixes.append(prefix)
    return sorted(prefixes)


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


def get_layer_module(model, layer: int):
    return model.model.layers[layer]


def load_topk_feature_indices(model_name: str, layer: int, topk: int) -> torch.Tensor:
    top_idx_path = f'./sae_acts/{model_name}/layer_{layer}/top_index_per_lan_magnitude.pth'
    top_index_per_lan = torch.load(top_idx_path, weights_only=True)
    if top_index_per_lan.ndim != 2 or top_index_per_lan.shape[0] != len(LAN_ORDER):
        raise ValueError(
            f'Unexpected top-index tensor shape {tuple(top_index_per_lan.shape)} at {top_idx_path}'
        )
    if topk < 1:
        raise ValueError('--topk_features must be >= 1')
    if top_index_per_lan.shape[1] < topk:
        raise ValueError(
            f'Need at least {topk} ranked features per language, got shape {tuple(top_index_per_lan.shape)}'
        )
    return top_index_per_lan[:, :topk].long()


def collect_hidden_states(model, tokenizer, texts: List[str], layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
    device = model.device
    holder = {'hidden': None}

    def hook_fn(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        holder['hidden'] = hidden.detach()

    handle = get_layer_module(model, layer).register_forward_hook(hook_fn)
    try:
        enc = tokenizer(
            texts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            add_special_tokens=False,
        ).to(device)
        holder['hidden'] = None
        _ = model(**enc)
        if holder['hidden'] is None:
            raise RuntimeError(f'Failed to capture hidden states for layer {layer}.')
        hidden = holder['hidden']
        attention_mask = enc['attention_mask']
        return hidden, attention_mask
    finally:
        handle.remove()


def encode_sae_acts(sae, hidden: torch.Tensor, model_name: str) -> torch.Tensor:
    if 'Llama' in model_name:
        return sae.encode(hidden.to(torch.bfloat16))
    return sae.encode(hidden.to(torch.float32))


def predict_token_languages_binary(
    model,
    tokenizer,
    sae,
    model_name: str,
    layer: int,
    texts: List[str],
    lang_a_list: List[str],
    lang_b_list: List[str],
    topk_indices: torch.Tensor,
    batch_size: int,
    variant_name: str,
) -> List[List[str]]:
    all_preds: List[List[str]] = []
    topk_indices = topk_indices.to(model.device)

    batch_iter = range(0, len(texts), batch_size)
    pbar = tqdm(batch_iter, desc=f'{variant_name}: batches', leave=False)
    for start in pbar:
        batch_texts = texts[start:start + batch_size]
        batch_lang_a = lang_a_list[start:start + batch_size]
        batch_lang_b = lang_b_list[start:start + batch_size]

        hidden, attention_mask = collect_hidden_states(model, tokenizer, batch_texts, layer)
        sae_acts = encode_sae_acts(sae, hidden, model_name)

        batch_preds = []
        for b in range(len(batch_texts)):
            la = batch_lang_a[b]
            lb = batch_lang_b[b]
            if la not in LAN_TO_ID or lb not in LAN_TO_ID:
                raise ValueError(f'Unsupported language pair in row: {la}, {lb}. Supported: {LAN_ORDER}')

            la_idx = LAN_TO_ID[la]
            lb_idx = LAN_TO_ID[lb]
            la_features = topk_indices[la_idx]
            lb_features = topk_indices[lb_idx]

            la_score = sae_acts[b].index_select(dim=-1, index=la_features).sum(dim=-1)
            lb_score = sae_acts[b].index_select(dim=-1, index=lb_features).sum(dim=-1)

            pred_is_lb = (lb_score > la_score).long()  # ties -> lang_a
            valid_len = int(attention_mask[b].sum().item())
            row_preds = [lb if int(x) == 1 else la for x in pred_is_lb[:valid_len].cpu()]
            batch_preds.append(row_preds)

        all_preds.extend(batch_preds)
        valid_tokens_in_batch = int(attention_mask.sum().item())
        pbar.set_postfix(rows=min(start + batch_size, len(texts)), tokens=valid_tokens_in_batch)

    return all_preds


def split_gt(gt_text: str) -> List[str]:
    return str(gt_text).strip().split()


def compute_metrics(y_true: List[str], y_pred: List[str], host_lang: str, switch_lang: str) -> Dict[str, float]:
    if len(y_true) != len(y_pred):
        raise ValueError(f'Length mismatch: gt={len(y_true)} pred={len(y_pred)}')

    n = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    host_mask = [t == host_lang for t in y_true]
    switch_mask = [t == switch_lang for t in y_true]

    host_total = sum(host_mask)
    switch_total = sum(switch_mask)

    host_correct = sum((t == p) for t, p, m in zip(y_true, y_pred, host_mask) if m)
    switch_correct = sum((t == p) for t, p, m in zip(y_true, y_pred, switch_mask) if m)

    pred_switch_total = sum(p == switch_lang for p in y_pred)
    true_positive_switch = sum((t == switch_lang and p == switch_lang) for t, p in zip(y_true, y_pred))

    precision_switch = true_positive_switch / pred_switch_total if pred_switch_total else 0.0
    recall_switch = true_positive_switch / switch_total if switch_total else 0.0
    f1_switch = (
        2 * precision_switch * recall_switch / (precision_switch + recall_switch)
        if (precision_switch + recall_switch) > 0 else 0.0
    )
    balanced_accuracy = (
        ((host_correct / host_total) if host_total else 0.0) +
        ((switch_correct / switch_total) if switch_total else 0.0)
    ) / 2.0

    return {
        'token_accuracy': correct / n if n else 0.0,
        'host_accuracy': host_correct / host_total if host_total else 0.0,
        'switch_accuracy': switch_correct / switch_total if switch_total else 0.0,
        'balanced_accuracy': balanced_accuracy,
        'switch_precision': precision_switch,
        'switch_recall': recall_switch,
        'switch_f1': f1_switch,
        'num_tokens': n,
        'num_host_tokens': host_total,
        'num_switch_tokens': switch_total,
    }


def summarize_variant(df: pd.DataFrame, prefix: str, preds: List[List[str]]) -> Tuple[Dict, List[Dict]]:
    token_metrics = []
    sentence_exact = []
    sentence_switch_exact = []
    prediction_rows = []

    row_pbar = tqdm(list(df.iterrows()), desc=f'{prefix}: scoring rows', leave=False)
    for i, (_, row) in enumerate(row_pbar):
        y_true = split_gt(row[f'{prefix}_gt'])
        y_pred = preds[i]
        host_lang = str(row['lang_a'])
        switch_lang = str(row['lang_b'])

        m = compute_metrics(y_true, y_pred, host_lang, switch_lang)
        token_metrics.append(m)

        sentence_exact.append(int(y_true == y_pred))
        true_switch_positions = [idx for idx, lab in enumerate(y_true) if lab == switch_lang]
        pred_switch_positions = [idx for idx, lab in enumerate(y_pred) if lab == switch_lang]
        sentence_switch_exact.append(int(true_switch_positions == pred_switch_positions))

        prediction_rows.append({
            'row_index': int(i),
            'variant': prefix,
            'lang_a': host_lang,
            'lang_b': switch_lang,
            'text': row[f'{prefix}_text'],
            'gt': ' '.join(y_true),
            'pred': ' '.join(y_pred),
            'token_accuracy': m['token_accuracy'],
            'balanced_accuracy': m['balanced_accuracy'],
            'switch_accuracy': m['switch_accuracy'],
            'sentence_exact_match': int(y_true == y_pred),
            'sentence_switch_span_exact': int(true_switch_positions == pred_switch_positions),
        })

        row_pbar.set_postfix(tok_acc=f"{m['token_accuracy']:.3f}", bal_acc=f"{m['balanced_accuracy']:.3f}")

    agg = {
        'variant': prefix,
        'rows': len(token_metrics),
        'token_accuracy': float(sum(m['token_accuracy'] for m in token_metrics) / len(token_metrics)),
        'host_accuracy': float(sum(m['host_accuracy'] for m in token_metrics) / len(token_metrics)),
        'switch_accuracy': float(sum(m['switch_accuracy'] for m in token_metrics) / len(token_metrics)),
        'balanced_accuracy': float(sum(m['balanced_accuracy'] for m in token_metrics) / len(token_metrics)),
        'switch_precision': float(sum(m['switch_precision'] for m in token_metrics) / len(token_metrics)),
        'switch_recall': float(sum(m['switch_recall'] for m in token_metrics) / len(token_metrics)),
        'switch_f1': float(sum(m['switch_f1'] for m in token_metrics) / len(token_metrics)),
        'sentence_exact_match': float(sum(sentence_exact) / len(sentence_exact)),
        'sentence_switch_span_exact': float(sum(sentence_switch_exact) / len(sentence_switch_exact)),
        'total_tokens': int(sum(m['num_tokens'] for m in token_metrics)),
        'total_switch_tokens': int(sum(m['num_switch_tokens'] for m in token_metrics)),
    }
    return agg, prediction_rows


def make_plot(metrics_df: pd.DataFrame, out_dir: str):
    order = [
        'mix_1_early', 'mix_1_middle', 'mix_1_late',
        'mix_3_early', 'mix_3_middle', 'mix_3_late',
        'mix_5_early', 'mix_5_middle', 'mix_5_late',
    ]
    df = metrics_df.copy()
    df['variant'] = pd.Categorical(df['variant'], categories=order, ordered=True)
    df = df.sort_values('variant')

    plt.figure(figsize=(10, 5.5))
    plt.plot(df['variant'].astype(str), df['balanced_accuracy'], marker='o', label='Balanced accuracy')
    plt.plot(df['variant'].astype(str), df['token_accuracy'], marker='o', label='Token accuracy')
    plt.plot(df['variant'].astype(str), df['switch_accuracy'], marker='o', label='Switch-token accuracy')
    plt.xticks(rotation=30, ha='right')
    plt.ylim(0.0, 1.0)
    plt.ylabel('Score')
    plt.title('Binary A-vs-B SAE language detection')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'variant_scores.png'), dpi=220, bbox_inches='tight')
    plt.savefig(os.path.join(out_dir, 'variant_scores.pdf'), bbox_inches='tight')
    plt.close()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()

    print(f'[0/6] Reading dataset: {args.input}')
    df = read_table(args.input)
    if args.max_rows is not None:
        df = df.head(args.max_rows).copy()
    print(f'      Rows loaded: {len(df)}')

    prefixes = detect_variant_prefixes(list(df.columns))
    if not prefixes:
        raise ValueError('No variant columns found. Expected mix_*_text and mix_*_gt pairs.')

    required_base_cols = {'lang_a', 'lang_b'}
    missing = required_base_cols - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')

    print(f'[1/6] Loading model/tokenizer: {args.model_path}')
    model, tokenizer = load_model_and_tokenizer(args.model_path)

    print(f'[2/6] Loading SAE + top-{args.topk_features} feature indices for layer {args.layer}')
    sae = load_sae(args.layer, SimpleArgs(args.model, args.model_path))
    topk_indices = load_topk_feature_indices(args.model, args.layer, args.topk_features)
    print('      Selected feature indices by language:')
    print({lan: [int(x) for x in row] for lan, row in zip(LAN_ORDER, topk_indices.tolist())})

    results = {
        'meta': {
            'model': args.model,
            'model_path': args.model_path,
            'layer': args.layer,
            'topk_features': args.topk_features,
            'input': args.input,
            'languages_order': LAN_ORDER,
            'selected_feature_indices': {lan: [int(x) for x in row] for lan, row in zip(LAN_ORDER, topk_indices.tolist())},
            'task': 'binary_lang_a_vs_lang_b',
        },
        'variants': {},
    }

    metrics_rows = []
    prediction_rows = []

    print(f'[3/6] Evaluating {len(prefixes)} variants')
    variant_pbar = tqdm(prefixes, desc='Variants', position=0)
    for prefix in variant_pbar:
        variant_pbar.set_postfix(current=prefix)
        texts = df[f'{prefix}_text'].astype(str).tolist()
        lang_a_list = df['lang_a'].astype(str).tolist()
        lang_b_list = df['lang_b'].astype(str).tolist()

        preds = predict_token_languages_binary(
            model=model,
            tokenizer=tokenizer,
            sae=sae,
            model_name=args.model,
            layer=args.layer,
            texts=texts,
            lang_a_list=lang_a_list,
            lang_b_list=lang_b_list,
            topk_indices=topk_indices,
            batch_size=args.batch_size,
            variant_name=prefix,
        )
        agg, rows = summarize_variant(df, prefix, preds)
        results['variants'][prefix] = agg
        metrics_rows.append(agg)
        if args.save_predictions:
            prediction_rows.extend(rows)

    print('[4/6] Saving outputs')
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(os.path.join(args.output_dir, 'variant_metrics.csv'), index=False)
    with open(os.path.join(args.output_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    if args.save_predictions:
        pd.DataFrame(prediction_rows).to_csv(
            os.path.join(args.output_dir, 'token_predictions.csv'),
            index=False
        )

    print('[5/6] Plotting' if args.plot else '[5/6] Skipping plot')
    if args.plot:
        make_plot(metrics_df, args.output_dir)

    elapsed = time.time() - t0
    print('[6/6] Summary')
    display_cols = ['variant', 'balanced_accuracy', 'token_accuracy', 'host_accuracy', 'switch_accuracy', 'switch_f1']
    print(metrics_df[display_cols].to_string(index=False))
    print(f'\nSaved results to: {args.output_dir}')
    print(f'Total runtime: {elapsed / 60:.2f} minutes')


if __name__ == '__main__':
    main()