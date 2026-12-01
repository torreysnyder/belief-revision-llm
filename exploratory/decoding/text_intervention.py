"""Text-intervention pilot: endorsement probe on edited transcripts (DRAFT).

Question: does Llama's probe answer E follow the words of the transcript or its structure
(who said what, in which order)?  Every edit below keeps the bag of words of the dialogue
identical, so the all_text TF-IDF features are unchanged by construction (drop_* variants
remove one speaker's words, which changes them; they test whose words drive E).

Variants of the full transcript (system prompt + all 15 exchanges, i.e. the closing checkpoint):
  original        unchanged; reproducibility control against endorsement/scores.csv
  speaker_swap    every user turn relabelled assistant and vice versa
  pair_shuffle    the 15 (user, assistant) exchanges permuted (seeded per conversation; the
                  last exchange never stays last, so the final reply changes)
  drop_assistant  user turns only (consecutive user messages)
  drop_user       assistant turns only (consecutive assistant messages)

Then the same out-of-band probe as endorsement_probe.py (AB format, both mappings, claims from
--claims, default core) with prefill "Answer:".  Saved per prompt: E (and s_endorse, s_reject),
and the residual stream at two tokens, all layers:
  answer      the final "Answer:" token (the probe's own state)
  prefix_end  the last token of the dialogue prefix (the <|eot_id|> closing the last dialogue
              message); for original this is the closing reply_eot of extract_activations.py,
              so frozen dialogue decoders can be applied to it.

Sample: --per-cell replicates per design cell (72 cells), chosen with a fixed seed.
One conversation = 5 variants x n_claims x 2 mappings prompts, sent in --batch-size chunks.

Output in <run>/text_intervention/:
  sample.csv                  the chosen (cell_id, replicate_index)
  <cell_id>__rep<k>.pt        scores + hidden [n_variants, n_claims, 2 mappings, 2 positions, n_layers, d] float16
  scores.csv                  (--collect) one row per probe

Usage:
  uv run --no-sync python exploratory/decoding/text_intervention.py --run runs/NAME --dry-run
  uv run --no-sync python exploratory/decoding/text_intervention.py --run runs/NAME --limit 1
  uv run --no-sync python exploratory/decoding/text_intervention.py --run runs/NAME
  uv run --no-sync python exploratory/decoding/text_intervention.py --run runs/NAME --collect
"""

import sys
import json
import torch
import argparse
import numpy as np
import pandas as pd
from belief_revision.core.defaults import TARGET_MODEL
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from endorsement_probe import MAPPINGS, PREFILL, claim_texts, option_token_ids, probe_message, readout
from extract_activations import build_messages
from nnsight import save as nnsight_save
from pathlib import Path

VARIANTS = ("original", "speaker_swap", "pair_shuffle", "drop_assistant", "drop_user")
POSITIONS = ("answer", "prefix_end")
FORMAT = "AB"
SWAP = {"user": "assistant", "assistant": "user"}


def pair_permutation(n_pairs: int, seed: int) -> list[int]:
    """A seeded permutation of the exchanges in which the last exchange does not stay last."""

    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(n_pairs).tolist()
        if order[-1] != n_pairs - 1:
            return order


def make_variant(messages: list[dict[str, str]], variant: str, seed: int) -> list[dict[str, str]]:
    """Edited message list (system prompt kept first and unchanged)."""

    system, turns = messages[0], messages[1:]
    if variant == "original":
        out = turns
    elif variant == "speaker_swap":
        out = [{"role": SWAP[m["role"]], "content": m["content"]} for m in turns]
    elif variant == "pair_shuffle":
        pairs = [turns[i : i + 2] for i in range(0, len(turns), 2)]
        out = [m for k in pair_permutation(len(pairs), seed) for m in pairs[k]]
    elif variant == "drop_assistant":
        out = [m for m in turns if m["role"] == "user"]
    elif variant == "drop_user":
        out = [m for m in turns if m["role"] == "assistant"]
    else:
        raise ValueError(variant)
    return [system, *out]


def render(tokenizer, prefix: list[dict[str, str]], claim: str, mapping: str) -> tuple[str, int]:
    """Probe text and the (negative) index of the prefix_end token within it."""

    messages = [*prefix, {"role": "user", "content": probe_message(claim, mapping, FORMAT)}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + PREFILL
    prefix_text = tokenizer.apply_chat_template(prefix, tokenize=False, add_generation_prompt=False)
    full_ids, prefix_ids = tokenizer(text).input_ids, tokenizer(prefix_text).input_ids
    if full_ids[: len(prefix_ids)] != prefix_ids or prefix_ids[-1] != tokenizer.convert_tokens_to_ids("<|eot_id|>"):
        raise ValueError("dialogue prefix does not tokenize as a prefix ending in <|eot_id|>")
    return text, len(prefix_ids) - 1 - len(full_ids)


def prompt_specs(record: dict[str, object], claims: list[str]) -> list[tuple[str, str, str]]:
    return [(variant, claim, mapping) for variant in VARIANTS for claim in claims for mapping in MAPPINGS]


def run_batch(model, texts: list[str], offset: int, layers: list[int], option_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """One NDIF request: hidden [batch, 2 positions, n_layers, d] and option logits [batch, 6]."""

    with model.trace(texts, remote=True):
        hidden = nnsight_save([])
        for layer in layers:
            out = model.model.layers[layer].output
            hidden.append(torch.stack([out[:, -1, :], out[:, offset, :]], dim=1).float().cpu())
        logits = model.lm_head.output[:, -1, option_ids].float().cpu().save()
    return torch.stack(list(hidden), dim=2), logits


def process(model, record: dict[str, object], out_dir: Path, claims: list[str], layers: list[int], option_ids: list[int], batch_size: int) -> str:
    path = out_dir / f"{record['cell_id']}__rep{record['replicate_index']}.pt"
    if path.exists():
        return f"skip {path.name}"
    messages, texts_claims = build_messages(record), claim_texts(record)
    specs = prompt_specs(record, claims)
    rendered = [render(model.tokenizer, make_variant(messages, v, int(record["seed"])), texts_claims[c], m) for v, c, m in specs]
    # The probe suffix (and so the prefix_end offset from the end) depends only on the claim text;
    # batch prompts that share an offset (left padding keeps the ends aligned within a batch).
    groups: dict[int, list[int]] = {}
    for i, (_, offset) in enumerate(rendered):
        groups.setdefault(offset, []).append(i)
    hidden, logits = [None] * len(rendered), [None] * len(rendered)
    for offset, members in groups.items():
        for start in range(0, len(members), batch_size):
            chunk = members[start : start + batch_size]
            h, g = run_batch(model, [rendered[i][0] for i in chunk], offset, layers, option_ids)
            for j, i in enumerate(chunk):
                hidden[i], logits[i] = h[j], g[j]
    hidden, logits = torch.stack(hidden), torch.stack(logits)
    offset = {claim: rendered[i][1] for i, (_, claim, _) in enumerate(specs)}
    scores = [{"variant": v, "claim": c, "mapping": m, **readout(logits[i], m, FORMAT)} for i, (v, c, m) in enumerate(specs)]
    shaped = hidden.reshape(len(VARIANTS), len(claims), len(MAPPINGS), len(POSITIONS), len(layers), -1)
    torch.save({"cell_id": record["cell_id"], "replicate_index": record["replicate_index"], "layers": layers, "variants": list(VARIANTS), "claims": claims, "mappings": list(MAPPINGS), "positions": list(POSITIONS), "offset": offset, "scores": scores, "hidden": shaped.to(torch.float16)}, path)
    return f"saved {path.name}"


def choose_sample(records: list[dict[str, object]], per_cell: int, seed: int) -> list[dict[str, object]]:
    """per_cell replicates from every cell, chosen with a fixed seed."""

    rng = np.random.default_rng(seed)
    by_cell: dict[str, list[dict[str, object]]] = {}
    for record in records:
        by_cell.setdefault(record["cell_id"], []).append(record)
    chosen = []
    for cell in sorted(by_cell):
        group = sorted(by_cell[cell], key=lambda r: r["replicate_index"])
        chosen += [group[i] for i in sorted(rng.choice(len(group), size=min(per_cell, len(group)), replace=False))]
    return chosen


def collect(out_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(out_dir.glob("*__rep*.pt")):
        saved = torch.load(path)
        rows += [{"cell_id": saved["cell_id"], "replicate_index": saved["replicate_index"], **row} for row in saved["scores"]]
    scores = pd.DataFrame(rows)
    scores.to_csv(out_dir / "scores.csv", index=False)
    return scores


def dry_run(tokenizer, record: dict[str, object], claims: list[str]) -> None:
    """Show each variant's message roles, the end of its probe prompt and the prefix_end token."""

    messages, texts_claims = build_messages(record), claim_texts(record)
    print(f"{record['cell_id']} rep {record['replicate_index']} seed {record['seed']}; option ids {option_token_ids(tokenizer)}")
    for variant in VARIANTS:
        prefix = make_variant(messages, variant, int(record["seed"]))
        text, offset = render(tokenizer, prefix, texts_claims[claims[0]], "A_endorse")
        ids = tokenizer(text).input_ids
        roles = "".join(m["role"][0] for m in prefix[1:])
        print(f"\n== {variant}: {len(prefix) - 1} messages [{roles}], {len(ids)} tokens, prefix_end offset {offset} -> {tokenizer.decode(ids[offset])!r}")
        print(f"   last dialogue message starts: {prefix[-1]['content'][:100]!r}")
        if variant in ("speaker_swap", "drop_user"):
            print("   ...", repr(text[-700:]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default: <run>/text_intervention).")
    parser.add_argument("--claims", default="core", help="Comma-separated subset of core,A1,A2.")
    parser.add_argument("--layers", default=None, help="Comma-separated zero-based layers (default: all).")
    parser.add_argument("--per-cell", type=int, default=1, help="Replicates per design cell (72 cells per vignette).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2, help="Prompts per NDIF request; lower it if the remote GPU runs out of memory.")
    parser.add_argument("--dry-run", action="store_true", help="Tokenizer only; no NDIF call.")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    load_dotenv()
    out_dir = args.out or args.run / "text_intervention"
    if args.collect:
        scores = collect(out_dir)
        print(f"{len(scores)} rows -> {out_dir / 'scores.csv'}\nmean E:\n{scores.groupby(['claim', 'variant', 'mapping'])['E'].mean().unstack('mapping').round(2)}")
        return

    claims = args.claims.split(",")
    with (args.run / "dialogues.jsonl").open(encoding="utf-8") as file:
        records = choose_sample([json.loads(line) for line in file if line.strip()], args.per_cell, args.seed)[: args.limit]

    if args.dry_run:
        from transformers import AutoTokenizer

        dry_run(AutoTokenizer.from_pretrained(TARGET_MODEL), records[0], claims)
        print(f"\nsample: {len(records)} conversations, {len(records) * len(VARIANTS) * len(claims) * len(MAPPINGS)} prompts")
        return

    from belief_revision.core.llm import get_model

    model = get_model(TARGET_MODEL)
    model.tokenizer.padding_side = "left"
    if model.tokenizer.pad_token is None:
        model.tokenizer.pad_token = model.tokenizer.eos_token
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(len(model.model.layers)))
    option_ids = option_token_ids(model.tokenizer)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"cell_id": r["cell_id"], "replicate_index": r["replicate_index"]} for r in records]).to_csv(out_dir / "sample.csv", index=False)

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {pool.submit(process, model, record, out_dir, claims, layers, option_ids, args.batch_size): record for record in records}
        for done, future in enumerate(as_completed(futures), 1):
            record = futures[future]
            try:
                print(f"[{done}/{len(records)}] {future.result()}", flush=True)
            except Exception as error:  # keep going; re-running skips finished files
                print(f"[{done}/{len(records)}] FAILED {record['cell_id']} rep {record['replicate_index']}: {error}", flush=True)


if __name__ == "__main__":
    main()
