import os
import json
from typing import Iterable

from matplotlib.ticker import MultipleLocator
import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

from utils import load_args, load_sae


LAN_DICT = {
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
    'it': 'Italian',
    'sw': 'Swahili',
}


LEGACY_LANGUAGE_LIST = ['en', 'es', 'fr', 'ja', 'ko', 'pt', 'th', 'vi', 'zh', 'ar']
LEGACY_INPUT_TEST_PATH = './data/multilingual_data_test.jsonl'


# -----------------------------
# Generic helpers
# -----------------------------
def read_json_records(path: str) -> pd.DataFrame:
    if path.endswith('.jsonl'):
        return pd.read_json(path, lines=True)
    return pd.read_json(path)



def infer_language_list_from_json(path: str, lan_col: str = 'lan') -> list[str]:
    df = read_json_records(path)
    if lan_col not in df.columns:
        raise ValueError(f"Column '{lan_col}' not found in {path}. Available columns: {list(df.columns)}")

    langs = []
    seen = set()
    for value in df[lan_col].tolist():
        if pd.isna(value):
            continue
        value = str(value)
        if value not in seen:
            seen.add(value)
            langs.append(value)
    return langs



def pretty_language_name(code: str, lan_dict:str) -> str:
    if code.endswith('_noisy'):
        base = code[:-6]
        return f"Noisy {lan_dict.get(base, base.upper())}"
    return LAN_DICT.get(code, code.upper())



def get_target_language(args, lan_list: list[str]) -> str:
    if not lan_list:
        raise ValueError('Empty language list.')
    if args.target_lan < 0 or args.target_lan >= len(lan_list):
        raise IndexError(f'args.target_lan={args.target_lan} out of range for {len(lan_list)} languages: {lan_list}')
    return lan_list[args.target_lan]



def set_plot_style():
    plt.rcParams.update({
        'font.size': 20,
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
    })



def compute_avg_act_per_lan_from_list(acts_list, num_langs, num_per_lang):
    avg_act_per_lan = []
    for i in range(num_langs):
        chunk = acts_list[i * num_per_lang:(i + 1) * num_per_lang]
        all_tokens = [x[0, 1:, :].float() for x in chunk]
        cat = torch.cat(all_tokens, dim=0)
        avg_act = cat.mean(dim=0)
        avg_act_per_lan.append(avg_act)
    return torch.stack(avg_act_per_lan, dim=0)



def compute_nu(avg_act_per_lan):
    num_langs, _ = avg_act_per_lan.shape
    nu = torch.empty_like(avg_act_per_lan)
    for i in range(num_langs):
        mu = avg_act_per_lan[i]
        others = torch.cat([avg_act_per_lan[:i], avg_act_per_lan[i + 1:]], dim=0)
        gamma = others.mean(dim=0)
        nu[i] = mu - gamma
    return nu



def ensure_num_per_lang(acts_list, num_langs):
    if len(acts_list) % num_langs != 0:
        raise ValueError(
            f'Number of activation entries ({len(acts_list)}) is not divisible by number of languages ({num_langs}).'
        )
    return len(acts_list) // num_langs

def get_language_list_for_ce_plots(args, default_path: str = LEGACY_INPUT_TEST_PATH) -> list[str]:
    input_test = getattr(args, 'input_test', None)
    if input_test:
        return infer_language_list_from_json(input_test)
    return LEGACY_LANGUAGE_LIST.copy()



def maybe_load_grouped_test_data(args, default_path: str = LEGACY_INPUT_TEST_PATH) -> pd.DataFrame:
    input_test = getattr(args, 'input_test', None) or default_path
    return read_json_records(input_test).groupby('lan').head(500)



# -----------------------------
# Existing CE plots, now driven by JSON language list
# -----------------------------
def change_activation_print_ce_corpus_different_same_feature_diff_lan_all(args):
    lan_list = get_language_list_for_ce_plots(args)
    target_lan = get_target_language(args, lan_list)
    _ = maybe_load_grouped_test_data(args)

    save_dir = f'./plot/line_chart_ce_loss/{args.model}/{target_lan}'
    os.makedirs(save_dir, exist_ok=True)

    ori_ce_loss = np.load(os.path.join(save_dir, 'ori_ce_loss.npy'))
    sae_ce_loss_all_layer_0_2 = np.load(os.path.join(save_dir, 'sae_ce_loss_all_layer_0_2.npy')) - ori_ce_loss
    sae_ce_loss_all_layer_0_1 = np.load(os.path.join(save_dir, 'sae_ce_loss_all_layer_0_1.npy')) - ori_ce_loss
    sae_ce_loss_all_layer_1_1 = np.load(os.path.join(save_dir, 'sae_ce_loss_all_layer_1_1.npy')) - ori_ce_loss

    set_plot_style()
    n_lang = len(lan_list)
    ncols = min(3, max(1, n_lang))
    nrows = int(np.ceil(n_lang / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), sharey=True)
    axs = np.atleast_2d(axs)

    line1 = line2 = line3 = None
    x = list(range(len(sae_ce_loss_all_layer_0_1)))

    for idx, lan in enumerate(lan_list):
        i = idx // ncols
        j = idx % ncols
        ax = axs[i, j]

        ce_loss = sae_ce_loss_all_layer_0_1[:, 500 * idx:500 * (1 + idx)]
        means = np.mean(ce_loss, axis=1)
        line1, = ax.plot(x, means, label='Rank #1 Feature', linestyle='-', linewidth=2, marker='o', color='red')

        ce_loss = sae_ce_loss_all_layer_1_1[:, 500 * idx:500 * (1 + idx)]
        means = np.mean(ce_loss, axis=1)
        line2, = ax.plot(x, means, label='Rank #2 Feature', linestyle='-', linewidth=2, marker='s', color='green')

        ce_loss = sae_ce_loss_all_layer_0_2[:, 500 * idx:500 * (1 + idx)]
        means = np.mean(ce_loss, axis=1)
        line3, = ax.plot(x, means, label='Rank #1 and #2 Features', linestyle='-', linewidth=2, marker='^', color='orange')

        ax.set_title(f'CE Loss for {pretty_language_name(lan, LAN_DICT)}')
        ax.set_xlabel('Layer')
        ax.set_ylim(-0.5, 13)
        ax.grid(True)

    for idx in range(n_lang, nrows * ncols):
        i = idx // ncols
        j = idx % ncols
        axs[i, j].axis('off')

    for i in range(nrows):
        axs[i, 0].set_ylabel('Changes in CE Loss')

    fig.legend(
        [line1, line2, line3],
        [
            f'Rank #1 {pretty_language_name(target_lan, LAN_DICT)} Feature',
            f'Rank #2 {pretty_language_name(target_lan, LAN_DICT)} Feature',
            f'Rank #1 and #2 {pretty_language_name(target_lan, LAN_DICT)} Features',
        ],
        loc='upper center',
        ncol=3,
        bbox_to_anchor=(0.5, 0.08),
        frameon=False,
        handlelength=1.5,
        handletextpad=0.5,
    )

    plt.tight_layout(rect=[0, 0.1, 1, 0.95])
    plt.savefig(os.path.join(save_dir, f'line_chart_ce_loss_{args.model}_all.pdf'), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, f'line_chart_ce_loss_{args.model}_all.png'), format='png', bbox_inches='tight')
    plt.close()



def change_activation_print_ce_corpus(args):
    lan_list = get_language_list_for_ce_plots(args)
    _ = maybe_load_grouped_test_data(args)

    for idx, lan in enumerate(lan_list):
        save_dir = f'./plot/line_chart_ce_loss/{args.model}/{lan}'
        os.makedirs(save_dir, exist_ok=True)
        ori_ce_loss = np.load(os.path.join(save_dir, 'ori_ce_loss.npy'))
        sae_ce_loss_all_layer = np.load(
            os.path.join(save_dir, f'sae_ce_loss_all_layer_{args.start_idx}_{args.topk_feature_num}.npy')
        )
        ce_difference_all_layer = sae_ce_loss_all_layer - ori_ce_loss

        x = list(range(len(ce_difference_all_layer)))
        set_plot_style()
        plt.figure(figsize=(11, 4))

        ce_loss = ce_difference_all_layer[:, 500 * idx:500 * (1 + idx)]
        means = np.mean(ce_loss, axis=1)
        plt.plot(x, means, label=pretty_language_name(lan, LAN_DICT), linestyle='-', linewidth=2)

        ce_loss = np.concatenate((ce_difference_all_layer[:, :500 * idx], ce_difference_all_layer[:, 500 * (1 + idx):]), axis=1)
        means = np.mean(ce_loss, axis=1)
        plt.plot(x, means, label='Other Languages', linestyle='-', linewidth=2)

        plt.title(f'Ablating {pretty_language_name(lan, LAN_DICT)} Features')
        plt.xlabel('Layer')
        plt.ylabel('Changes in CE Loss')
        ax = plt.gca()
        ax.yaxis.set_major_locator(MultipleLocator(3))
        plt.grid(True)
        plt.legend(ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.2), frameon=False, handlelength=1.5, handletextpad=0.5)

        plt.savefig(
            os.path.join(save_dir, f'line_chart_ce_loss_{args.model}_{lan}_{args.start_idx}_{args.topk_feature_num}.pdf'),
            format='pdf',
            bbox_inches='tight',
        )
        plt.savefig(
            os.path.join(save_dir, f'line_chart_ce_loss_{args.model}_{lan}_{args.start_idx}_{args.topk_feature_num}.png'),
            format='png',
            bbox_inches='tight',
        )
        plt.close()


# -----------------------------
# Existing tradeoff plot
# -----------------------------
def plot_section6_tradeoff(results: dict, original_language: str, save_dir: str = './results/plots', filename: str | None = None):
    os.makedirs(save_dir, exist_ok=True)

    no_sv = results['no_steering']
    sv_points = [
        ('SV 1L', results['sv_1layers']['other_lang_ce_mean'], results['sv_1layers']['adv_target_ce_mean']),
        ('SV 2L', results['sv_2layers']['other_lang_ce_mean'], results['sv_2layers']['adv_target_ce_mean']),
        ('SV 3L', results['sv_3layers']['other_lang_ce_mean'], results['sv_3layers']['adv_target_ce_mean']),
    ]
    sae_points = [
        ('SAE 1L', results['sae_1layers']['other_lang_ce_mean'], results['sae_1layers']['adv_target_ce_mean']),
        ('SAE 2L', results['sae_2layers']['other_lang_ce_mean'], results['sae_2layers']['adv_target_ce_mean']),
        ('SAE 3L', results['sae_3layers']['other_lang_ce_mean'], results['sae_3layers']['adv_target_ce_mean']),
    ]

    plt.figure(figsize=(6, 5))
    x_sae = [p[1] for p in sae_points]
    y_sae = [p[2] for p in sae_points]
    plt.plot(x_sae, y_sae, marker='o', linewidth=2, label='SAE')

    x_sv = [p[1] for p in sv_points]
    y_sv = [p[2] for p in sv_points]
    plt.plot(x_sv, y_sv, marker='^', linewidth=2, label='SV')

    plt.scatter(no_sv['other_lang_ce_mean'], no_sv['adv_target_ce_mean'], marker='D', s=80, c='r', label='No SV')

    for label, x, y in sae_points + sv_points:
        plt.annotate(label, (x, y), xytext=(5, 5), textcoords='offset points', fontsize=9)
    plt.annotate('No SV', (no_sv['other_lang_ce_mean'], no_sv['adv_target_ce_mean']), xytext=(5, 5), textcoords='offset points', fontsize=9)

    plt.xlabel(f'CE Loss On Flores-10 Without {original_language}.')
    plt.ylabel('CE Loss For Target Token')
    plt.title(f'Original Language: {original_language}')
    plt.grid(True, alpha=0.3)
    plt.legend()

    x_min, x_max = plt.xlim()
    y_min, y_max = plt.ylim()
    plt.text(x_max - 0.18 * (x_max - x_min), y_min + 0.15 * (y_max - y_min), 'better\n\u2190   \u2193', fontsize=10, ha='left', va='center')

    if filename is None:
        filename = f'section6_tradeoff_{original_language.lower()}'

    png_path = os.path.join(save_dir, f'{filename}.png')
    pdf_path = os.path.join(save_dir, f'{filename}.pdf')
    plt.tight_layout()
    plt.savefig(png_path, dpi=200, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    return png_path, pdf_path



def plot_section6_tradeoff_from_json(json_path: str, original_language: str, save_dir: str = './results/plots'):
    with open(json_path, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    return plot_section6_tradeoff(results=payload['results'], original_language=original_language, save_dir=save_dir)


# -----------------------------
# 3 notebook plots
# -----------------------------
def plot_monolinguality_top_features(
    args,
    layer: int,
    save_dir: str = './results/plots',
    random_feature: int = 2000,
):
    os.makedirs(save_dir, exist_ok=True)
    langs = infer_language_list_from_json(args.input_test)
    acts_list = torch.load(f"{args.sae_acts_path}/{args.model}/layer_{layer}/sae_acts.pth", map_location='cpu')
    top_idx = torch.load(f"{args.sae_acts_path}/{args.model}/layer_{layer}/top_index_per_lan_magnitude.pth", map_location='cpu')

    num_lang = len(langs)
    num_per_lang = ensure_num_per_lang(acts_list, num_lang)
    avg_act_per_lan = compute_avg_act_per_lan_from_list(acts_list, num_lang, num_per_lang)
    nu = compute_nu(avg_act_per_lan)

    x = np.arange(num_lang)
    width = 0.16
    plt.figure(figsize=(max(10, num_lang), 4))

    for r in range(args.topk_feature_num):
        vals = [nu[i, int(top_idx[i, r])].item() for i in range(num_lang)]
        plt.bar(x + (r - (args.topk_feature_num - 1) / 2) * width, vals, width, label=f'Rank #{r + 1}')

    rand_vals = [nu[i, random_feature].item() for i in range(num_lang)]
    plt.bar(x + (args.topk_feature_num / 2 + 0.8) * width, rand_vals, width, label=f'Random (feat {random_feature})')

    plt.xticks(x, [pretty_language_name(lang, LAN_DICT) for lang in langs], rotation=30, ha='right')
    plt.ylabel('ν (monolinguality)')
    plt.title(f'Layer {layer}: ν for top-ranked features vs random')
    plt.legend()
    plt.tight_layout()

    png_path = os.path.join(save_dir, f'monolinguality_top_features_layer_{layer}.png')
    pdf_path = os.path.join(save_dir, f'monolinguality_top_features_layer_{layer}.pdf')
    plt.savefig(png_path, dpi=200, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    return png_path, pdf_path



def plot_feature_activation_for_language(
    args,
    layer: int,
    rank: int = 0,
    save_dir: str = './results/plots',
):
    os.makedirs(save_dir, exist_ok=True)
    langs = infer_language_list_from_json(args.input_test)
    language = get_target_language(args, langs)
    if language not in langs:
        raise ValueError(f'Language {language} not found in {langs}')

    acts_list = torch.load(f"{args.sae_acts_path}/{args.model}/layer_{layer}/sae_acts.pth", map_location='cpu')
    top_idx = torch.load(f"{args.sae_acts_path}/{args.model}/layer_{layer}/top_index_per_lan_magnitude.pth", map_location='cpu')
    num_lang = len(langs)
    num_per_lang = ensure_num_per_lang(acts_list, num_lang)
    avg_act_per_lan = compute_avg_act_per_lan_from_list(acts_list, num_lang, num_per_lang)

    fid = int(top_idx[args.target_lan, rank])
    vals = avg_act_per_lan[:, fid].cpu().numpy()

    plt.figure(figsize=(max(8, len(langs) * 0.8), 4))
    plt.bar([pretty_language_name(lang, LAN_DICT) for lang in langs], vals)
    plt.ylabel('Mean activation')
    plt.title(f'Layer {layer}: mean activation of feature {fid} ({pretty_language_name(language, LAN_DICT)} rank #{rank + 1})')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()

    safe_language = language.replace('/', '_')
    png_path = os.path.join(save_dir, f'feature_activation_{safe_language}_layer_{layer}_rank_{rank + 1}.png')
    pdf_path = os.path.join(save_dir, f'feature_activation_{safe_language}_layer_{layer}_rank_{rank + 1}.pdf')
    plt.savefig(png_path, dpi=200, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    return png_path, pdf_path, fid



def plot_monolinguality_across_layers(
    args,
    layers: Iterable[int],
    focus_langs: list[str],
    save_dir: str = './results/plots',
):
    os.makedirs(save_dir, exist_ok=True)
    langs = infer_language_list_from_json(args.input_test)
    summary = {lang: [] for lang in langs}

    for layer in layers:
        acts_list = torch.load(f"{args.sae_acts_path}/{args.model}/layer_{layer}/sae_acts.pth", map_location='cpu')
        top_idx = torch.load(f"{args.sae_acts_path}/{args.model}/layer_{layer}/top_index_per_lan_magnitude.pth", map_location='cpu')
        num_lang = len(langs)
        num_per_lang = ensure_num_per_lang(acts_list, num_lang)
        avg_act_per_lan = compute_avg_act_per_lan_from_list(acts_list, num_lang, num_per_lang)
        nu = compute_nu(avg_act_per_lan)

        for i, lang in enumerate(langs):
            vals, _ = torch.topk(nu[i], k=args.topk_feature_num)
            summary[lang].append(vals.mean().item())

    plt.figure(figsize=(8, 5))
    for lang in focus_langs:
        if lang not in summary:
            raise ValueError(f'Language {lang} not found in {list(summary.keys())}')
        plt.plot(list(layers), summary[lang], marker='o', label=pretty_language_name(lang, LAN_DICT))

    plt.xlabel('Layer')
    plt.ylabel(f'Mean top-{args.topk_feature_num} ν')
    plt.title('Strength of monolingual features across layers')
    plt.legend()
    plt.tight_layout()

    tag = '_'.join(lang.replace('/', '_') for lang in focus_langs)
    png_path = os.path.join(save_dir, f'monolinguality_across_layers_{tag}.png')
    pdf_path = os.path.join(save_dir, f'monolinguality_across_layers_{tag}.pdf')
    plt.savefig(png_path, dpi=200, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    return png_path, pdf_path, summary


if __name__ == '__main__':
    args = load_args()
    plot_feature_activation_for_language(args,3)
    plot_monolinguality_across_layers(args,list(range(26)),['fr','es','en','sw'])
    plot_monolinguality_top_features(args,3)
