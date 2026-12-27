"""
build_dataset.py
================
Utility to modify a multilingual dataset in JSONL format.

The script takes TWO input files in parallel:
  --input_test   e.g.: multilingual_data_test.jsonl
  --input_full   e.g.: multilingual_data.jsonl

All requested operations are applied IN SEQUENCE on the same
dataset, and the final result is written into ONE output file per input,
resulting in TWO output files in total.

Application order: remove → add → noisy (always in this order).

Three operations are available (can be combined):
─────────────────────────────────────────────────────────────────────

  --remove_langs LANG [LANG ...]
      Removes rows whose "lan" field belongs to the given list.

  --add_langs LANG [LANG ...]
      Adds languages from FLORES+ by aligning them with the French
      sentences present in the dataset (after optional remove).

  --add_noisy_fr
      Replaces French rows with a noisy version (lan="fr_noisy").

      WARNING: the noise is SPECIFIC TO FRENCH.
      It relies on French SMS shortcuts (bcp, pq, svp…),
      partial accent removal, typical typos (swap/delete/duplicate),
      OCR noise (l→1, o→0…), and random lowercasing.
      This noise process is NOT directly transferable to other languages.

─────────────────────────────────────────────────────────────────────
Automatic output naming
─────────────────────────────────────────────────────────────────────
The name is built from the input file STEM by concatenating
operation suffixes:

  remove es fr  +  add sw  →  _without_es_without_fr_plus_sw
  add sw it     +  noisy   →  _plus_sw_plus_it_fr_noisy

Can be overridden with --output_test and --output_full.

─────────────────────────────────────────────────────────────────────
Examples
─────────────────────────────────────────────────────────────────────
  # Add Swahili
  python build_dataset.py \\
      --input_test ./data/multilingual_data_test.jsonl \\
      --input_full ./data/multilingual_data.jsonl \\
      --add_langs sw

  # Remove es + fr, then add sw
  python build_dataset.py \\
      --input_test ./data/multilingual_data_test.jsonl \\
      --input_full ./data/multilingual_data.jsonl \\
      --remove_langs es fr \\
      --add_langs sw

  # All in one pass
  python build_dataset.py \\
      --input_test ./data/multilingual_data_test.jsonl \\
      --input_full ./data/multilingual_data.jsonl \\
      --remove_langs es fr \\
      --add_langs sw it \\
      --add_noisy_fr \\
      --output_test ./data/my_test_custom.jsonl \\
      --output_full ./data/my_full_custom.jsonl

─────────────────────────────────────────────────────────────────────
FLORES+ : supported language codes
─────────────────────────────────────────────────────────────────────
  sw → swh_Latn (swahili)     it → ita_Latn (italian)
  de → deu_Latn (german)      ru → rus_Cyrl (russian)
  ko → kor_Hang (korean)      ja → jpn_Jpan (japanese)
  zh → zho_Hans (chinese)     ar → arb_Arab (arabic)
  pt → por_Latn (portuguese)  es → spa_Latn (spanish)
  fr → fra_Latn (french)      en → eng_Latn (english)
  vi → vie_Latn (vietnamese)  th → tha_Thai (thai)
Full codes: https://huggingface.co/datasets/openlanguagedata/flores_plus
"""


import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

from datasets import load_dataset

# ---------------------------------------------------------------------------
# FLORES+ : mapping short code → dataset identifier
# Extend this dictionary if you need additional languages.
# ---------------------------------------------------------------------------
FLORES_LANG_MAP: dict[str, str] = {
    "sw":  "swh_Latn",
    "it":  "ita_Latn",
    "de":  "deu_Latn",
    "ru":  "rus_Cyrl",
    "ko":  "kor_Hang",
    "ja":  "jpn_Jpan",
    "zh":  "zho_Hans",
    "ar":  "arb_Arab",
    "pt":  "por_Latn",
    "es":  "spa_Latn",
    "fr":  "fra_Latn",
    "en":  "eng_Latn",
    "vi":  "vie_Latn",
    "th":  "tha_Thai",
}

SEED = 42

# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  → Sauvegardé : {path}  ({len(rows)} lignes)")


def build_output_name(input_path: str, remove_langs: list, add_langs: list, noisy: bool) -> str:
    """
    Builds the output filename by concatenating operation suffixes
    in the order remove → add → noisy.
    """
    p = Path(input_path)
    suffix = ""
    for l in remove_langs:
        suffix += f"_without_{l}"
    for l in add_langs:
        suffix += f"_plus_{l}"
    if noisy:
        suffix += "_fr_noisy"
    return str(p.parent / (p.stem + suffix + p.suffix))


# ---------------------------------------------------------------------------
# FLORES+ helpers
# ---------------------------------------------------------------------------

def load_flores_id_to_text(lang_code: str) -> dict[int, str]:
    """Loads FLORES+ (dev split) for a given language and returns {id: text}."""
    flores_code = FLORES_LANG_MAP.get(lang_code)
    if flores_code is None:
        raise ValueError(
            f"Code langue '{lang_code}' inconnu dans FLORES_LANG_MAP.\n"
            f"Codes connus : {sorted(FLORES_LANG_MAP)}"
        )
    print(f"  Chargement FLORES+ '{flores_code}' …")
    ds = load_dataset("openlanguagedata/flores_plus", flores_code, split="dev")
    return {row["id"]: row["text"].strip() for row in ds}


def get_matched_ids(rows: list[dict]) -> list[int]:
    """
    Retrieves FLORES+ ids corresponding to French sentences present in `rows`.
    These ids are used as alignment keys to fetch translations.
    """
    fr_texts = [r["text"].strip() for r in rows if r["lan"] == "fr"]
    if not fr_texts:
        raise RuntimeError(
            "No english sentence found in the file. "
            "Adding sentences requires FR sentences for alignment."
        )

    fra_id_to_text = load_flores_id_to_text("fr")
    fra_text_to_id = {v: k for k, v in fra_id_to_text.items()}

    matched, missing = [], []
    for txt in fr_texts:
        if txt in fra_text_to_id:
            matched.append(fra_text_to_id[txt])
        else:
            missing.append(txt)

    if missing:
        print(f"  ⚠ {len(missing)} FR sentences not found in FLORES+ (ignored).")
    print(f"  aligned Ids : {len(matched)} / {len(fr_texts)}")
    return matched


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------

def op_remove_langs(rows: list[dict], langs: list[str]) -> list[dict]:
    """Filters out rows whose 'lan' belongs to `langs`."""
    lang_set = set(langs)
    before = len(rows)
    filtered = [r for r in rows if r["lan"] not in lang_set]
    print(f"  Removed rows ({', '.join(sorted(lang_set))}) : {before - len(filtered)}")
    print(f"  Remaigning rows : {len(filtered)}")
    return filtered


def op_add_langs(rows: list[dict], langs: list[str]) -> list[dict]:
    """
    Adds translations for languages in `langs` by aligning them
    with existing French sentences using FLORES+ ids.
    All new languages are merged into the same dataset.
    """
    matched_ids = get_matched_ids(rows)
    extended = rows.copy()

    for lang in langs:
        id_to_text = load_flores_id_to_text(lang)
        new_rows, missing = [], []
        for idx in matched_ids:
            if idx in id_to_text:
                new_rows.append({"text": id_to_text[idx], "lan": lang})
            else:
                missing.append(idx)
        if missing:
            print(f"  ⚠ {len(missing)} ids manquants pour '{lang}'.")
        print(f"  Phrases '{lang}' ajoutées : {len(new_rows)}")
        extended += new_rows

    return extended


# ---------------------------------------------------------------------------
# French noise injection
# ---------------------------------------------------------------------------
#
# IMPORTANT NOTE ABOUT NOISE
# ─────────────────────────────────
# The noise implemented here is SPECIFIC TO FRENCH.
# It models degradations typical of informal or corrupted French text:
#
#   • French SMS shortcuts (bcp, pq, svp, tjrs, rdv…)
#   • Partial accent removal (é→e, ç→c, à→a…)
#   • Typographical errors:
#       - delete    : remove an internal character
#       - duplicate : duplicate an internal character
#       - swap      : swap adjacent characters
#   • Light OCR noise (l→1, o→0, O→0, I→1)
#   • Random lowercasing
#   • Punctuation perturbations (quotes, apostrophes, spacing, etc.)
#
# If you want to add noise to other languages, create dedicated functions
# with language-specific rules. This pipeline should NOT be reused as-is.

FR_SHORTCUTS: dict[str, str] = {
    "s'il vous plaît": "svp",
    "s il vous plaît": "svp",
    "beaucoup":        "bcp",
    "pourquoi":        "pq",
    "quelqu'un":       "qqn",
    "quelqu un":       "qqn",
    "rendez-vous":     "rdv",
    "rendez vous":     "rdv",
    "bonjour":         "bjr",
    "toujours":        "tjrs",
    "souvent":         "svt",
}


def _remove_some_accents(text: str, prob: float = 0.30) -> str:
    out = []
    for ch in text:
        if random.random() < prob:
            decomposed = unicodedata.normalize("NFD", ch)
            no_acc = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
            ch = unicodedata.normalize("NFC", no_acc)
        out.append(ch)
    return "".join(out)


def _random_typo_in_word(word: str) -> str:
    if len(word) < 4:
        return word
    chars = list(word)
    op = random.choice(["delete", "duplicate", "swap"])
    idx = random.randint(1, len(chars) - 2)
    if op == "delete":
        del chars[idx]
    elif op == "duplicate":
        chars.insert(idx, chars[idx])
    elif op == "swap" and idx < len(chars) - 1:
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def _replace_shortcuts_fr(text: str, prob: float = 0.10) -> str:
    lowered = text.lower()
    for src, tgt in FR_SHORTCUTS.items():
        if src in lowered and random.random() < prob:
            pattern = re.compile(re.escape(src), flags=re.IGNORECASE)
            text = pattern.sub(tgt, text)
            lowered = text.lower()
    return text


def _perturb_punctuation(text: str, prob: float = 0.20) -> str:
    if random.random() < prob:
        text = re.sub(r'[«»"""]', "", text)
    if random.random() < prob:
        text = text.replace("\u2019", "'")
    if random.random() < prob:
        text = text.replace("'", " ")
    if random.random() < prob:
        text = re.sub(r"\s*([,;:!?])", r"\1", text)
    if random.random() < prob:
        text = re.sub(r"[,:;!?]", "", text)
    return text


def _apply_light_ocr_noise(text: str, prob: float = 0.06) -> str:
    replacements = {"l": "1", "O": "0", "o": "0", "I": "1"}
    out = []
    for ch in text:
        if ch in replacements and random.random() < prob:
            out.append(replacements[ch])
        else:
            out.append(ch)
    return "".join(out)


def _lowercase_some_text(text: str, prob: float = 0.15) -> str:
    return text.lower() if random.random() < prob else text


def _apply_mixed_fr_noise(
    text: str,
    p_accent:    float = 0.7,
    p_typo_word: float = 0.3,
    p_shortcut:  float = 0.3,
    p_punct:     float = 0.7,
    p_ocr:       float = 0.04,
    p_lower:     float = 0.7,
) -> str:
    text = _replace_shortcuts_fr(text, prob=p_shortcut)
    text = _perturb_punctuation(text, prob=p_punct)
    text = _remove_some_accents(text, prob=p_accent)
    text = _apply_light_ocr_noise(text, prob=p_ocr)
    text = _lowercase_some_text(text, prob=p_lower)

    tokens = re.findall(r"\w+|\W+", text, flags=re.UNICODE)
    new_tokens = []
    for tok in tokens:
        if re.match(r"^\w+$", tok, flags=re.UNICODE):
            if len(tok) >= 4 and random.random() < p_typo_word:
                tok = _random_typo_in_word(tok)
        new_tokens.append(tok)

    return re.sub(r"\s+", " ", "".join(new_tokens)).strip()


def op_add_noisy_fr(rows: list[dict]) -> list[dict]:
    """
    Replaces each French row with a noisy version (lan='fr_noisy').
    Other rows are left unchanged.
    The random seed is fixed per row for reproducibility.
    """
    result = []
    noisy_count = 0
    for i, row in enumerate(rows):
        if row["lan"] == "fr":
            random.seed(SEED + i)
            result.append({"text": _apply_mixed_fr_noise(row["text"]), "lan": "fr_noisy"})
            noisy_count += 1
        else:
            result.append(row)
    print(f"  Phrases FR bruitées → 'fr_noisy' : {noisy_count}")
    return result


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    rows: list[dict],
    remove_langs: list[str],
    add_langs: list[str],
    noisy: bool,
) -> list[dict]:
    """
    Applies operations in fixed order: add → remove → noisy.
    Returns the transformed dataset.
    """

    if add_langs:
        print(f"  [1/3] Adding languages : {add_langs}")
        rows = op_add_langs(rows, add_langs)

    if remove_langs:
        print(f"  [2/3] Removing languages : {remove_langs}")
        rows = op_remove_langs(rows, remove_langs)


    if noisy:
        print("  [3/3] BInjecting noise in french (fr_noisy)")
        rows = op_add_noisy_fr(rows)

    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- inputs -------------------------------------------------------------
    parser.add_argument(
        "--input_test", 
        default='./data/multilingual_data_test.jsonl',
        help=" JSONL 'test' file  (ex: multilingual_data_test.jsonl)."
    )
    parser.add_argument(
        "--input_full", 
        default='./data/multilingual_data.jsonl',
        help="JSONL 'full' file (ex: multilingual_data.jsonl)."
    )

    # --- operations ---------------------------------------------------------
    parser.add_argument(
        "--remove_langs", nargs="+", default=[],
        metavar="LANG",
        help="Removing languages (ex: --remove_langs es fr pt)."
    )
    parser.add_argument(
        "--add_langs", nargs="+", default=[],
        metavar="LANG",
        help="Adding languages from FLORES+ (ex: --add_langs sw it)."
    )
    parser.add_argument(
        "--add_noisy_fr", action="store_true",
        help=(
            "Replacing FR rows by noisy french (lan='fr_noisy'). "
            "Specific noise for FRENCH (See comments below for details)"
        )
    )

    # --- outputs (optional) -----------------------------------------------
    parser.add_argument(
        "--output_test", default=None,
        help=(
            "Output file path for input_test. "
            "Per default : file name constructed automatically from --input_test."
        )
    )
    parser.add_argument(
        "--output_full", default=None,
        help=(
            "Output file path for input_full. "
              "Per default : file name constructed automatically from --input_full."
        )
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if not args.remove_langs and not args.add_langs and not args.add_noisy_fr:
        print("No operations. "
              "Use --remove_langs, --add_langs ou --add_noisy_fr.")
        return

    sep = "=" * 60

    # Output names
    out_test = args.output_test or build_output_name(
        args.input_test, args.remove_langs, args.add_langs, args.add_noisy_fr
    )
    out_full = args.output_full or build_output_name(
        args.input_full, args.remove_langs, args.add_langs, args.add_noisy_fr
    )

    # ----------------------------------------------------------------- TEST
    print(f"\n{sep}")
    print(f"TEST Processing : {args.input_test}")
    rows_test = read_jsonl(args.input_test)
    print(f"  {len(rows_test)}  loaded rows.")
    rows_test = run_pipeline(rows_test, args.remove_langs, args.add_langs, args.add_noisy_fr)
    write_jsonl(rows_test, out_test)

    # ----------------------------------------------------------------- FULL
    print(f"\n{sep}")
    print(f"FULL Processing : {args.input_full}")
    rows_full = read_jsonl(args.input_full)
    print(f"  {len(rows_full)} loaded rows.")
    rows_full = run_pipeline(rows_full, args.remove_langs, args.add_langs, args.add_noisy_fr)
    write_jsonl(rows_full, out_full)

    print(f"\n{sep}")
    print("Finished.")
    print(f"  test → {out_test}")
    print(f"  full → {out_full}")


if __name__ == "__main__":
    main()
