"""Do activation and text decoders of probe E use the same information, and do decoder directions rotate across checkpoints? (DRAFT)

Targets: <claim>_dE for core / A1 / A2 from endorsement/scores.csv (dE = E minus a constant
claim-only baseline, so every number here is the same for E).  Feature sets: reply_eot at
LAYERS, and TF-IDF of all_text and last_reply_text (as in decode.py).

1. Prediction overlap, within each checkpoint: out-of-fold predictions from an activation
   decoder and a text decoder (best penalty per checkpoint, as in decode.py); R2 of each, of
   their average and of a cross-validated OLS stack, plus the correlation between the two
   predictions (r_pred) and between their residuals (r_resid).
2. Decoder direction similarity: primal ridge weights (standardized space for activations)
   fit at each checkpoint, cosine between checkpoints.  cosine_half fits every pair on
   disjoint halves of the conversations (one split shared by all checkpoints), so its
   diagonal is a matched split-half ceiling; cosine_full uses all conversations.

Output: <run>/decoding/act_text_overlap.csv and <run>/decoding/decoder_cosine.csv (about 15 min).

Usage:
  uv run --no-sync python exploratory/decoding/act_vs_text.py --run runs/politics03-llama8b-full
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import decode as D

TARGETS = ["core_dE", "A1_dE", "A2_dE"]
LAYERS = [0, 8, 15, 24]


def r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def oof_within(x: np.ndarray, y: np.ndarray, phase: np.ndarray, folds: np.ndarray, standardize: bool) -> np.ndarray:
    """Out-of-fold within-checkpoint predictions [n_multipliers, n, n_targets]."""

    pred = np.zeros((len(D.MULTIPLIERS), *y.shape))
    for i in range(len(D.PHASES)):
        for fold in range(D.N_FOLDS):
            test = (folds == fold) & (phase == i)
            pred[:, test] = D.fit_predict(x, y, (folds != fold) & (phase == i), test, standardize)
    return pred


def best(pred: np.ndarray, y: np.ndarray, mask: np.ndarray, t: int) -> tuple[np.ndarray, int]:
    """Predictions at the penalty with the highest R2 on this subset, and that penalty's index."""

    scores = [r2(y[mask, t], pred[m, mask, t]) for m in range(len(pred))]
    m = int(np.argmax(scores))
    return pred[m, mask, t], m


def primal_weights(x: np.ndarray, y: np.ndarray, rows: np.ndarray, standardize: bool, multiplier: float) -> np.ndarray:
    """Ridge weights [d, n_targets] from the dual solution, with the same penalty scaling as decode.fit_predict."""

    a = x[rows]
    mean = a.mean(axis=0)
    a = (a - mean) / (a.std(axis=0) + 1e-6) if standardize else a - mean
    y_centered = y[rows] - y[rows].mean(axis=0)
    values, vectors = np.linalg.eigh(a @ a.T)
    values = np.clip(values, 0.0, None)
    alpha = vectors @ ((vectors.T @ y_centered) / (values + multiplier * values.mean())[:, None])
    return a.T @ alpha


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def prediction_overlap(preds: dict[str, np.ndarray], y: np.ndarray, phase: np.ndarray, folds: np.ndarray) -> pd.DataFrame:
    """Analysis 1: how much activation and text decoders share, within each checkpoint."""

    rows = []
    for act in [f"reply_eot/L{layer}" for layer in LAYERS]:
        for text in ("text/all_text", "text/last_reply_text"):
            for t, target in enumerate(TARGETS):
                for i, phase_name in enumerate(D.PHASES):
                    mask = phase == i
                    yy, fm = y[mask, t], folds[mask]
                    pa, _ = best(preds[act], y, mask, t)
                    pt, _ = best(preds[text], y, mask, t)
                    design = np.column_stack([np.ones(mask.sum()), pa, pt])
                    stack = np.zeros(mask.sum())
                    for fold in range(D.N_FOLDS):  # OLS stack fit on the other folds' out-of-fold predictions
                        beta = np.linalg.lstsq(design[fm != fold], yy[fm != fold], rcond=None)[0]
                        stack[fm == fold] = design[fm == fold] @ beta
                    rows.append({
                        "act": act, "text": text, "target": target, "phase": phase_name,
                        "r2_act": r2(yy, pa), "r2_text": r2(yy, pt), "r2_avg": r2(yy, (pa + pt) / 2), "r2_stack": r2(yy, stack),
                        "r_pred": float(np.corrcoef(pa, pt)[0, 1]), "r_resid": float(np.corrcoef(yy - pa, yy - pt)[0, 1]),
                    })
    return pd.DataFrame(rows)


def direction_similarity(feats: dict[str, tuple[np.ndarray, bool]], preds: dict[str, np.ndarray], y: np.ndarray, phase: np.ndarray, group: np.ndarray) -> pd.DataFrame:
    """Analysis 2: cosine between decoder weights fit at different checkpoints."""

    conversations = np.unique(group)
    np.random.default_rng(0).shuffle(conversations)
    first_half = np.isin(group, conversations[: len(conversations) // 2])
    rows = []
    for name, (x, standardize) in feats.items():
        for t, target in enumerate(TARGETS):
            full, halves = {}, {}
            for i in range(len(D.PHASES)):
                idx = np.where(phase == i)[0]
                multiplier = D.MULTIPLIERS[best(preds[name], y, phase == i, t)[1]]
                full[i] = primal_weights(x, y[:, [t]], idx, standardize, multiplier)[:, 0]
                half = first_half[idx]
                halves[i] = tuple(primal_weights(x, y[:, [t]], idx[h], standardize, multiplier)[:, 0] for h in (half, ~half))
            for i in range(len(D.PHASES)):
                for j in range(len(D.PHASES)):
                    rows.append({
                        "feature_set": name, "target": target, "train_a": D.PHASES[i], "train_b": D.PHASES[j],
                        "cosine_half": cosine(halves[i][0], halves[j][1]), "cosine_full": cosine(full[i], full[j]),
                    })
        print(f"{name} directions done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    out_dir = args.run / "decoding"
    out_dir.mkdir(exist_ok=True)

    labels = D.endorsement_labels(args.run)
    x, keys, layers = D.load_samples(args.run, "reply_eot")
    merged, keep = D.align(keys, labels, TARGETS)
    x = x[keep]
    phase = merged["phase"].map({p: i for i, p in enumerate(D.PHASES)}).to_numpy()
    group = (merged["cell_id"] + "__" + merged["replicate_index"].astype(str)).to_numpy()
    folds = D.fold_ids(group)
    y = merged[TARGETS].to_numpy(float)
    texts = D.text_variants(args.run, merged)
    feats = {f"text/{variant}": (D.tfidf(texts[variant]), False) for variant in ("all_text", "last_reply_text")}
    for layer in LAYERS:
        feats[f"reply_eot/L{layer}"] = (x[:, layers.index(layer)], True)
    print(f"loaded {x.shape}", flush=True)

    preds = {name: oof_within(features, y, phase, folds, standardize) for name, (features, standardize) in feats.items()}
    print("within fits done", flush=True)
    prediction_overlap(preds, y, phase, folds).to_csv(out_dir / "act_text_overlap.csv", index=False)
    direction_similarity(feats, preds, y, phase, group).to_csv(out_dir / "decoder_cosine.csv", index=False)
    print(f"done -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
