import argparse
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--core_script', default='section6_comparison_core.py', type=str)
    parser.add_argument('--model', default='gemma-2-2b', type=str)
    parser.add_argument('--model_path', required=True, type=str)
    parser.add_argument('--data_path', default='./data/multilingual_data.jsonl', type=str)
    parser.add_argument('--language_pairs', nargs='+', required=True, help='Explicit language pairs like fr:ar es:ja pt:ko')
    parser.add_argument('--layer', default=20, type=int)
    parser.add_argument('--num_prompts', default=50, type=int)
    parser.add_argument('--eval_size', default=30, type=int)
    parser.add_argument('--topk_feature_num', default=2, type=int)
    parser.add_argument('--soft_tau', default=0.0, type=float)
    parser.add_argument('--soft_alpha', default=5.0, type=float)
    parser.add_argument('--include_soft_2layers', action='store_true')
    parser.add_argument('--save_dir', default='./results/section6_full_reproduction_comparison', type=str)
    return parser.parse_args()


def parse_pair(pair: str):
    if ':' not in pair:
        raise ValueError(f'Invalid language pair: {pair}. Expected format source:target, for example fr:ar')
    source, target = pair.split(':', 1)
    if not source or not target:
        raise ValueError(f'Invalid language pair: {pair}.')
    if source == target:
        raise ValueError(f'Invalid language pair: {pair}. Source and target must differ.')
    return source, target


def main():
    args = parse_args()

    for pair in args.language_pairs:
        source_lan, target_lan = parse_pair(pair)
        cmd = [
            sys.executable,
            args.core_script,
            '--model', args.model,
            '--model_path', args.model_path,
            '--data_path', args.data_path,
            '--source_lan', source_lan,
            '--target_lan', target_lan,
            '--layer', str(args.layer),
            '--num_prompts', str(args.num_prompts),
            '--eval_size', str(args.eval_size),
            '--topk_feature_num', str(args.topk_feature_num),
            '--soft_tau', str(args.soft_tau),
            '--soft_alpha', str(args.soft_alpha),
            '--sv_pooling', 'both',
            '--save_dir', args.save_dir,
        ]

        if args.include_soft_2layers:
            cmd.append('--include_soft_2layers')

        print(f'\n===== Running {source_lan} -> {target_lan} =====')
        subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
