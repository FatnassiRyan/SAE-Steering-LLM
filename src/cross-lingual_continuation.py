import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import argparse
from dataclasses import dataclass
from typing import List, Dict

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import load_sae
from lingua import Language, LanguageDetectorBuilder

from plot import infer_language_list_from_json, pretty_language_name

torch.set_grad_enabled(False)

# to complete if needed
LAN_ORDER = ['en', 'es', 'fr', 'ja', 'ko', 'pt', 'th', 'vi', 'zh', 'ar', 'sw', 'it', 'fr_noisy']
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
    'sw': 'Swahili',
    'it': 'Italian',
}

# ---------------------------------------------------------------------------
# fasttext / lingua language identifier
# ---------------------------------------------------------------------------

def load_language_identifier(backend: str = "lingua"):
    """
    Returns a callable  identify(text: str) -> str  that returns an ISO-639-1
    language code (e.g. 'fr', 'ja', …).
    """

    # Build detector for only the languages we care about
    lang_map = {
        'en': Language.ENGLISH,
        'es': Language.SPANISH,
        'fr': Language.FRENCH,
        'ja': Language.JAPANESE,
        'ko': Language.KOREAN,
        'pt': Language.PORTUGUESE,
        'th': Language.THAI,
        'vi': Language.VIETNAMESE,
        'zh': Language.CHINESE,
        'ar': Language.ARABIC,
        'sw': Language.SWAHILI,
        'it': Language.ITALIAN
    }
    detector = LanguageDetectorBuilder.from_languages(*lang_map.values()).build()
    iso_map = {v: k for k, v in lang_map.items()}

    def identify(text: str) -> str:
        result = detector.detect_language_of(text)
        if result is None:
            return "unknown"
        return iso_map.get(result, "unknown")


    return identify


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@dataclass
class SimpleArgs:
    model: str
    model_path: str


def parse_args():
    parser = argparse.ArgumentParser(
        description="Section 6 – Task 2: Cross-Lingual Continuation"
    )
    parser.add_argument("--model", default="gemma-2-2b", type=str)
    parser.add_argument("--model_path", required=True, type=str)
    parser.add_argument("--data_path", default="./data/multilingual_data.jsonl", type=str)
    parser.add_argument("--sae_acts_path", default="./sae_acts", type=str)

    parser.add_argument("--source_lan", default="fr", type=str, choices=LAN_ORDER)
    parser.add_argument("--target_lan", default="ja", type=str, choices=LAN_ORDER)

    parser.add_argument("--layer", default=20, type=int,
                        help="Starting layer index for steering vectors")
    parser.add_argument("--num_prompts", default=50, type=int,
                        help="Number of prompts used to build the steering vector")
    parser.add_argument("--eval_size", default=30, type=int,
                        help="Number of source-language texts to evaluate on")
    parser.add_argument("--topk_feature_num", default=2, type=int,
                        help="How many top SAE features to use as gate")

    parser.add_argument("--max_new_tokens", default=50, type=int,
                        help="Tokens to generate for the continuation")

    parser.add_argument("--lid_backend", default="lingua", type=str,
                        choices=["lingua", "fasttext"],
                        help="Language-identification backend")

    parser.add_argument("--save_dir", default="./results/section6_continuation", type=str)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(model_path: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return model, tokenizer


def read_data(data_path: str) -> pd.DataFrame:
    return pd.read_json(data_path, lines=True)


def get_language_subset(df: pd.DataFrame, lan: str, n: int) -> List[str]:
    return df[df["lan"] == lan]["text"].head(n).tolist()


# ---------------------------------------------------------------------------
# Steering-vector computation  (identical to section6_full_reproduction.py)
# ---------------------------------------------------------------------------

def extract_mean_hidden(model, tokenizer, texts: List[str], layer: int) -> torch.Tensor:
    device = model.device
    final_hidden = []

    def hook_fn(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hook_fn.hidden = hidden.detach()

    hook_fn.hidden = None
    handle = model.model.layers[layer].register_forward_hook(hook_fn)

    for text in tqdm(texts, desc=f"Mean hidden states L{layer}", leave=False):
        enc = tokenizer(text, return_tensors="pt").to(device)
        attention_mask = enc["attention_mask"]  # [1, T]

        hook_fn.hidden = None
        _ = model(**enc)

        hidden = hook_fn.hidden  # [1, T, H]

        mask = attention_mask.unsqueeze(-1).to(hidden.device, dtype=hidden.dtype)  # [1, T, 1]
        summed = (hidden * mask).sum(dim=1)  # [1, H]
        lengths = mask.sum(dim=1).clamp_min(1.0)  # [1, 1]
        mean_hidden = (summed / lengths).cpu()  # [1, H]

        final_hidden.append(mean_hidden)

    handle.remove()
    return torch.cat(final_hidden, dim=0)   # [num_texts, H]

def compute_steering_vector(
    model, tokenizer, df, source_lan: str, target_lan: str, layer: int, num_prompts: int
) -> torch.Tensor:
    source_texts = get_language_subset(df, source_lan, num_prompts)
    target_texts = get_language_subset(df, target_lan, num_prompts)

    source_h = extract_mean_hidden(model, tokenizer, source_texts, layer)
    target_h = extract_mean_hidden(model, tokenizer, target_texts, layer)

    v = target_h.mean(dim=0) - source_h.mean(dim=0)
    return v.to(model.device)


# ---------------------------------------------------------------------------
# Hook-based SteeringRunner  (generation mode)
# ---------------------------------------------------------------------------

class SteeringRunner:
    """Wraps a model with forward hooks for generation."""

    def __init__(self, model, tokenizer, model_name: str, model_path: str, sae_acts_path:str, data_path: str):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.model_path = model_path
        self.hooks: list = []
        self.language = infer_language_list_from_json(data_path)
        self.sae_acts_path = sae_acts_path

    def clear_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks = []

    # ---- plain steering-vector hook ----------------------------------------

    def add_sv_hook(self, layer: int, steering_vector: torch.Tensor):
        def hook_fn(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            sv = steering_vector.view(1, 1, -1).to(device=hidden.device, dtype=hidden.dtype)
            new_hidden = hidden + sv
            if isinstance(output, tuple):
                return (new_hidden,) + output[1:]
            return new_hidden

        h = self.model.model.layers[layer].register_forward_hook(hook_fn)
        self.hooks.append(h)

    # ---- SAE-binary gate hook ----------------------------------------------

    def add_sae_binary_hook(
        self, layer: int, steering_vector: torch.Tensor,
        source_lan: str, topk_feature_num: int
    ):
        args_like = SimpleArgs(model=self.model_name, model_path=self.model_path)
        sae = load_sae(layer, args_like)

        top_idx_path = (
            f"{self.sae_acts_path}/{self.model_name}/layer_{layer}"
            f"/top_index_per_lan_magnitude.pth"
        )
        top_index_per_lan = torch.load(top_idx_path, weights_only=True)
        lan_id = self.language.index(source_lan)
        feat_idx = top_index_per_lan[lan_id, :topk_feature_num].to(torch.long)

        def hook_fn(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output

            if "Llama" in self.model_name:
                sae_acts = sae.encode(hidden.to(torch.bfloat16))
            else:
                sae_acts = sae.encode(hidden.to(torch.float32))

            idx = feat_idx.to(sae_acts.device)
            selected = sae_acts[..., idx]
            gate = (selected > 0).any(dim=-1, keepdim=True).to(hidden.dtype)

            sv = steering_vector.view(1, 1, -1).to(device=hidden.device, dtype=hidden.dtype)
            new_hidden = hidden + gate * sv

            if isinstance(output, tuple):
                return (new_hidden,) + output[1:]
            return new_hidden

        h = self.model.model.layers[layer].register_forward_hook(hook_fn)
        self.hooks.append(h)

    # ---- generation --------------------------------------------------------

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 50) -> str:
        """Run the model (with any currently-active hooks) and return generated text."""
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = enc.input_ids.shape[1]

        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy, as in the paper
            pad_token_id=self.tokenizer.eos_token_id,
        )
        # Decode only the *new* tokens
        new_tokens = out[0, input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_cross_lingual_continuation(
    runner: SteeringRunner,
    df: pd.DataFrame,
    source_lan: str,
    target_lan: str,
    eval_size: int,
    max_new_tokens: int,
    identify_language,          # callable: str -> ISO code
    method_name: str = "",
) -> Dict:
    """
    For each source-language text we feed it as a prompt and check whether
    the continuation is in the target language.
    Returns success rate and the per-sample details.
    """
    source_texts = get_language_subset(df, source_lan, eval_size)
    successes = 0
    details = []

    for text in tqdm(source_texts, desc=f"[{method_name}] Continuation {source_lan}->{target_lan}"):
        continuation = runner.generate(text, max_new_tokens=max_new_tokens)
        detected = identify_language(continuation)
        success = (detected == target_lan)
        successes += int(success)
        details.append({
            "prompt": text,
            "continuation": continuation,
            "detected_language": detected,
            "success": success,
        })

    success_rate = successes / max(len(source_texts), 1) * 100
    return {
        "success_rate": success_rate,
        "num_success": successes,
        "num_total": len(source_texts),
        "details": details,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    layer1 = args.layer
    layer2 = args.layer + 1
    layer3 = args.layer + 2

    print(f"Loading model: {args.model_path}")
    df = read_data(args.data_path)
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    runner = SteeringRunner(model, tokenizer, args.model, args.model_path, args.sae_acts_path, args.data_path)

    print(f"Loading language identifier (backend={args.lid_backend})")
    identify = load_language_identifier(args.lid_backend)

    # ------------------------------------------------------------------
    # Build steering vectors for the 3 consecutive layers
    # ------------------------------------------------------------------
    print(f"Building steering vectors  {args.source_lan} -> {args.target_lan}")
    sv1 = compute_steering_vector(model, tokenizer, df, args.source_lan, args.target_lan, layer1, args.num_prompts)
    sv2 = compute_steering_vector(model, tokenizer, df, args.source_lan, args.target_lan, layer2, args.num_prompts)
    sv3 = compute_steering_vector(model, tokenizer, df, args.source_lan, args.target_lan, layer3, args.num_prompts)

    results: Dict = {}

    # ------------------------------------------------------------------
    # Baseline: no steering
    # ------------------------------------------------------------------
    print("[1/4] Baseline – no steering")
    runner.clear_hooks()
    results["no_steering"] = evaluate_cross_lingual_continuation(
        runner, df, args.source_lan, args.target_lan,
        args.eval_size, args.max_new_tokens, identify, "no_steering"
    )

    # ------------------------------------------------------------------
    # SV 1L  (paper reports only SV 1L for this task because SV degrades fast)
    # ------------------------------------------------------------------
    print("[2/4] SV 1L")
    runner.clear_hooks()
    runner.add_sv_hook(layer1, sv1)
    results["sv_1layers"] = evaluate_cross_lingual_continuation(
        runner, df, args.source_lan, args.target_lan,
        args.eval_size, args.max_new_tokens, identify, "sv_1layers"
    )

    # ------------------------------------------------------------------
    # SAE 1L
    # ------------------------------------------------------------------
    print("[3/4] SAE 1L")
    runner.clear_hooks()
    runner.add_sae_binary_hook(layer1, sv1, args.source_lan, args.topk_feature_num)
    results["sae_1layers"] = evaluate_cross_lingual_continuation(
        runner, df, args.source_lan, args.target_lan,
        args.eval_size, args.max_new_tokens, identify, "sae_1layers"
    )

    # ------------------------------------------------------------------
    # SAE 3L  (the best method reported in the paper)
    # ------------------------------------------------------------------
    print("[4/4] SAE 3L")
    runner.clear_hooks()
    runner.add_sae_binary_hook(layer1, sv1, args.source_lan, args.topk_feature_num)
    runner.add_sae_binary_hook(layer2, sv2, args.source_lan, args.topk_feature_num)
    runner.add_sae_binary_hook(layer3, sv3, args.source_lan, args.topk_feature_num)
    results["sae_3layers"] = evaluate_cross_lingual_continuation(
        runner, df, args.source_lan, args.target_lan,
        args.eval_size, args.max_new_tokens, identify, "sae_3layers"
    )

    runner.clear_hooks()

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    out = {
        "config": vars(args),
        "layers_used": [layer1, layer2, layer3],
        "results": {k: {kk: vv for kk, vv in v.items() if kk != "details"}
                    for k, v in results.items()},
        "details": {k: v["details"] for k, v in results.items()},
    }

    out_path = os.path.join(
        args.save_dir,
        f"section6_continuation_{args.model}_{args.source_lan}_to_{args.target_lan}_L{layer1}.json",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"Cross-Lingual Continuation: {pretty_language_name(args.source_lan, LAN_NAME)} -> {pretty_language_name(args.target_lan,LAN_NAME)}")
    print("=" * 70)
    print(f"{'Method':<18} | {'Success rate':>12} | {'# success':>10} / {'# total':>7}")
    print("-" * 70)
    for name, r in results.items():
        print(
            f"{name:<18} | {r['success_rate']:>11.1f}% "
            f"| {r['num_success']:>10} / {r['num_total']:>7}"
        )
    print("=" * 70)
    print(f"\nFull results saved to: {out_path}")


if __name__ == "__main__":
    main()