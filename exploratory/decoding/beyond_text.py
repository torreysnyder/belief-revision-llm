"""Do activations predict probe E beyond what text predicts?  Nested, banded kernel ridge (DRAFT).

Fixes two optimistic shortcuts in decode.py / act_vs_text.py and adds a stronger text control:
  - TF-IDF vocabulary and IDF are fit on the training conversations of each outer fold only.
  - The penalty (and the block weights) are chosen by an inner cross-validation within the
    outer training fold, never on the test conversations (nested CV).
  - Sentence embeddings as a second text block (sentence-transformers/all-mpnet-base-v2 with
    mean pooling, run through transformers; one embedding per turn, cached).

Targets: probe E for core / A1 / A2 (the <claim>_dE columns; within one vignette dE is E minus
a constant, so the numbers are the same for E).  Analysis is within checkpoint: train and test
at the same checkpoint, outer folds hold out whole conversations.

Feature blocks, each turned into a kernel (centered within every training fold, scaled to unit
mean diagonal on the training rows):
  tfidf  sublinear TF-IDF of all dialogue text up to the checkpoint (as decode.tfidf, fit in fold)
  emb    [mean user-turn embedding, mean assistant-turn embedding, last-reply embedding]
  act    reply_eot residual stream at one layer, standardized with training-fold statistics
Block sets: tfidf, emb, tfidf+emb, act, tfidf+act, emb+act, tfidf+emb+act.  For a block set the
kernel is sum_b w_b K_b with w on a simplex grid (step 1/GRID_STEPS); (w, multiplier) is chosen
per target by inner-CV R2.  Unique R2 of activations = R2(tfidf+emb+act) - R2(tfidf+emb), with a
bootstrap CI over conversations (out-of-fold predictions, conversations resampled).

Output in <run>/decoding/:
  turn_embeddings.npz       cached turn embeddings
  beyond_text.csv           R2 per layer x block set x checkpoint x target (+ "mean" over checkpoints)
  beyond_text_unique.csv    unique R2 of act beyond tfidf+emb and beyond tfidf, with 95% CIs
  beyond_text_oof.npz       out-of-fold predictions

Usage:
  uv run --no-sync python exploratory/decoding/beyond_text.py --run runs/politics03-llama8b-full --embed-only
  uv run --no-sync python exploratory/decoding/beyond_text.py --run runs/politics03-llama8b-full --layers 0,8,15,24
"""

import re
import json
import argparse
import itertools
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path

import decode as D
from check_scale import load_samples
from extract_activations import checkpoint_turns

TARGETS = ["core_dE", "A1_dE", "A2_dE"]
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"
MULTIPLIERS = D.MULTIPLIERS
GRID_STEPS = 4
INNER_FOLDS = 4
BOOTSTRAPS = 1000
TEXT_SETS = [("tfidf",), ("emb",), ("tfidf", "emb")]
ACT_SETS = [("act",), ("tfidf", "act"), ("emb", "act"), ("tfidf", "emb", "act")]


# ---------- text features ----------

def tokens(document: str) -> Counter:
    words = re.findall(r"[a-z']+", document.lower())
    return Counter(words + [f"{a} {b}" for a, b in zip(words, words[1:])])


def tfidf_in_fold(counts: list[Counter], train: np.ndarray, min_df: int = 5) -> np.ndarray:
    """decode.tfidf, but vocabulary and IDF come from the training documents only."""

    df = Counter()
    for i in np.where(train)[0]:
        df.update(counts[i].keys())
    vocab = {t: j for j, t in enumerate(sorted(t for t, c in df.items() if c >= min_df))}
    matrix = np.zeros((len(counts), len(vocab)), dtype=np.float32)
    for row, count in enumerate(counts):
        for token, n in count.items():
            j = vocab.get(token)
            if j is not None:
                matrix[row, j] = 1 + np.log(n)
    idf = np.log((1 + train.sum()) / (1 + np.array([df[t] for t in vocab]))) + 1
    matrix *= idf.astype(np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)


def turn_embeddings(run: Path, batch_size: int = 32) -> dict[tuple[str, int, int, str], np.ndarray]:
    """One embedding per (cell, replicate, global turn, speaker), cached in turn_embeddings.npz."""

    cache = run / "decoding" / "turn_embeddings.npz"
    if cache.exists():
        saved = np.load(cache, allow_pickle=True)
        return {tuple(k): v for k, v in zip(saved["keys"], saved["vectors"])}
    import torch
    from transformers import AutoModel, AutoTokenizer

    keys, texts = [], []
    with (run / "dialogues.jsonl").open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            for turn in record["dialogue_history"]:
                keys.append((record["cell_id"], int(record["replicate_index"]), int(turn["global_turn_index"]), turn["speaker"]))
                texts.append(turn["text"])
    tokenizer, model = AutoTokenizer.from_pretrained(EMBED_MODEL), AutoModel.from_pretrained(EMBED_MODEL).eval()
    order = np.argsort([len(t) for t in texts])  # similar lengths per batch: less padding
    vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            idx = order[start : start + batch_size]
            batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=384, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)
            vectors[idx] = pooled.numpy()
            if start // batch_size % 50 == 0:
                print(f"embedded {start + len(idx)}/{len(texts)} turns", flush=True)
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, keys=np.array(keys, dtype=object), vectors=vectors)
    return dict(zip(keys, vectors))


def embedding_features(embeddings: dict, meta: pd.DataFrame) -> np.ndarray:
    """[mean user embedding, mean assistant embedding, last reply embedding] up to each checkpoint."""

    turn_of = {c["phase"]: c["global_turn_index"] for c in checkpoint_turns()}
    rows = []
    for cell, rep, phase in zip(meta["cell_id"], meta["replicate_index"], meta["phase"]):
        g = turn_of[phase]
        user = [embeddings[(cell, int(rep), t, "user")] for t in range(1, g + 1)]
        assistant = [embeddings[(cell, int(rep), t, "assistant")] for t in range(1, g + 1)]
        rows.append(np.concatenate([np.mean(user, 0), np.mean(assistant, 0), assistant[-1]]))
    return np.stack(rows)


# ---------- kernel ridge ----------

def center(k_tt: np.ndarray, k_st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center train and test kernels in feature space using the training mean."""

    mt, mall = k_tt.mean(0), k_tt.mean()
    return k_tt - mt[None] - mt[:, None] + mall, k_st - k_st.mean(1)[:, None] - mt[None] + mall


def ridge(k: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Kernel ridge for every multiplier; penalty = multiplier x mean eigenvalue.  [n_mult, n_test, n_targets]."""

    k_tt, k_st = center(k[np.ix_(train, train)], k[np.ix_(test, train)])
    values, vectors = np.linalg.eigh(k_tt)
    values = np.clip(values, 0, None)
    y_mean = y[train].mean(0)
    projected = vectors.T @ (y[train] - y_mean)
    cross = k_st @ vectors
    scale = values.mean()
    return np.stack([cross @ (projected / (values + m * scale)[:, None]) + y_mean for m in MULTIPLIERS])


def simplex(n_blocks: int) -> list[tuple[float, ...]]:
    if n_blocks == 1:
        return [(1.0,)]
    grid = [w for w in itertools.product(range(GRID_STEPS + 1), repeat=n_blocks) if sum(w) == GRID_STEPS]
    return [tuple(v / GRID_STEPS for v in w) for w in grid]  # zeros allowed, so a block set nests its subsets


def r2_columns(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return 1 - ((y - p) ** 2).sum(-2) / ((y - y.mean(0)) ** 2).sum(0)


def nested_fit(kernels: dict[str, np.ndarray], blocks: tuple[str, ...], y: np.ndarray, train: np.ndarray, test: np.ndarray, inner: np.ndarray) -> tuple[np.ndarray, list]:
    """Choose (weights, multiplier) per target by inner CV on train, refit on train, predict test."""

    weightings = simplex(len(blocks))
    tr = np.where(train)[0]
    scores = np.zeros((len(weightings), len(MULTIPLIERS), y.shape[1]))
    for w_i, w in enumerate(weightings):
        k = sum(wb * kernels[b] for wb, b in zip(w, blocks))
        oof = np.zeros((len(MULTIPLIERS), len(tr), y.shape[1]))
        for f in range(INNER_FOLDS):
            te_in = inner == f
            oof[:, te_in] = ridge(k, y, tr[~te_in], tr[te_in])
        scores[w_i] = r2_columns(y[tr], oof)
    pred = np.zeros((test.sum(), y.shape[1]))
    chosen = []
    for t in range(y.shape[1]):
        w_i, m_i = np.unravel_index(np.argmax(scores[:, :, t]), scores.shape[:2])
        w = weightings[w_i]
        k = sum(wb * kernels[b] for wb, b in zip(w, blocks))
        pred[:, t] = ridge(k, y[:, [t]], train, test)[m_i, :, 0]
        chosen.append((w, MULTIPLIERS[m_i]))
    return pred, chosen


def normalized_kernel(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    k = x @ x.T
    k_tt, _ = center(k[np.ix_(train, train)], k[np.ix_(train, train)])
    return k / max(np.trace(k_tt) / train.sum(), 1e-12)


# ---------- main ----------

def bootstrap_diff(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, conv: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """R2(pa) - R2(pb) averaged over checkpoints, CI by resampling conversations. Arrays are [n_ckpt, n_conv]."""

    point = float(np.mean(r2_columns(y.T, pa.T) - r2_columns(y.T, pb.T)))
    diffs = []
    for _ in range(BOOTSTRAPS):
        idx = rng.integers(0, y.shape[1], y.shape[1])
        diffs.append(np.mean(r2_columns(y[:, idx].T, pa[:, idx].T) - r2_columns(y[:, idx].T, pb[:, idx].T)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--position", default="reply_eot")
    parser.add_argument("--layers", default="0,4,8,12,15,20,24,28,31")
    parser.add_argument("--embed-only", action="store_true", help="Only compute and cache the turn embeddings.")
    args = parser.parse_args()

    out_dir = args.run / "decoding"
    embeddings = turn_embeddings(args.run)
    if args.embed_only:
        print(f"{len(embeddings)} turn embeddings cached")
        return

    labels = D.endorsement_labels(args.run)
    x_all, keys, layers = load_samples(args.run, args.position)
    merged, keep = D.align(keys, labels, TARGETS)
    x_all = x_all[keep]
    wanted = [int(v) for v in args.layers.split(",")]
    layer_index = {layer: i for i, layer in enumerate(layers) if layer in wanted}
    x_all = x_all[:, list(layer_index.values())]
    layer_index = {layer: i for i, layer in enumerate(layer_index)}  # positions in the reduced array
    counts = [tokens(doc) for doc in D.text_variants(args.run, merged)["all_text"]]
    emb_all = embedding_features(embeddings, merged)
    conv_all = (merged["cell_id"] + "__" + merged["replicate_index"].astype(str)).to_numpy()

    conversations = np.unique(conv_all)
    rows, oof = [], {}
    for phase in D.PHASES:
        idx = np.where(merged["phase"].to_numpy() == phase)[0]
        idx = idx[np.argsort(conv_all[idx])]  # same conversation order at every checkpoint
        assert (conv_all[idx] == conversations).all(), "every conversation needs every checkpoint"
        y = merged.loc[idx, TARGETS].to_numpy(float)
        outer = D.fold_ids(conv_all[idx], seed=0)
        preds = {}
        for fold in range(D.N_FOLDS):
            train, test = outer != fold, outer == fold
            inner = D.fold_ids(conv_all[idx][train], seed=1 + fold) % INNER_FOLDS
            kernels = {"tfidf": normalized_kernel(tfidf_in_fold([counts[i] for i in idx], train), train)}
            emb = emb_all[idx]
            kernels["emb"] = normalized_kernel(emb - emb[train].mean(0), train)
            sets = [(None, s) for s in TEXT_SETS]
            for layer, li in layer_index.items():
                xa = x_all[idx, li]
                xa = (xa - xa[train].mean(0)) / (xa[train].std(0) + 1e-6)
                kernels[f"act{layer}"] = normalized_kernel(xa, train)
                sets += [(layer, s) for s in ACT_SETS]
            for layer, blocks in sets:
                names = tuple(f"act{layer}" if b == "act" else b for b in blocks)
                key = (layer, "+".join(blocks))
                pred, chosen = nested_fit(kernels, names, y, train, test, inner)
                preds.setdefault(key, np.zeros_like(y))[test] = pred
                for t, target in enumerate(TARGETS):
                    rows.append({"phase": phase, "fold": fold, "layer": layer, "blocks": key[1], "target": target, "weights": chosen[t][0], "multiplier": chosen[t][1]})
            print(f"{phase} fold {fold} done", flush=True)
        for key, pred in preds.items():
            oof[(phase, *key)] = pred
        oof[(phase, "y")] = y

    # R2 tables
    choice = pd.DataFrame(rows)
    table = []
    keys_seen = sorted({k[1:] for k in oof if k[1] != "y"}, key=lambda k: (-1 if k[0] is None else k[0], k[1]))
    for layer, blocks in keys_seen:
        per = np.stack([r2_columns(oof[(p, "y")], oof[(p, layer, blocks)]) for p in D.PHASES])
        for i, phase in enumerate([*D.PHASES, "mean"]):
            values = per[i] if i < len(D.PHASES) else per.mean(0)
            for t, target in enumerate(TARGETS):
                table.append({"layer": -1 if layer is None else layer, "blocks": blocks, "phase": phase, "target": target, "r2": values[t]})
    pd.DataFrame(table).to_csv(out_dir / "beyond_text.csv", index=False)
    choice.to_csv(out_dir / "beyond_text_choices.csv", index=False)

    rng = np.random.default_rng(0)
    unique = []
    for layer in layer_index:
        for t, target in enumerate(TARGETS):
            y = np.stack([oof[(p, "y")][:, t] for p in D.PHASES])
            for full, reduced in (("tfidf+emb+act", "tfidf+emb"), ("tfidf+act", "tfidf"), ("emb+act", "emb")):
                pa = np.stack([oof[(p, layer, full)][:, t] for p in D.PHASES])
                pb = np.stack([oof[(p, None, reduced)][:, t] for p in D.PHASES])
                point, lo, hi = bootstrap_diff(y, pa, pb, conversations, rng)
                unique.append({"layer": layer, "target": target, "full": full, "reduced": reduced, "unique_r2": point, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(unique).to_csv(out_dir / "beyond_text_unique.csv", index=False)
    np.savez(out_dir / "beyond_text_oof.npz", **{"|".join(map(str, k)): v for k, v in oof.items()})

    summary = pd.DataFrame(table).query("phase == 'mean'").pivot_table(index=["layer", "blocks"], columns="target", values="r2")
    print(summary.round(3).to_string())
    print(pd.DataFrame(unique).query("reduced == 'tfidf+emb'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
