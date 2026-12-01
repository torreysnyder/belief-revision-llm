"""Held-out-vignette decoding of probe E: does it transfer, and beyond text?  (DRAFT)

Leave-one-vignette-out version of beyond_text.py over the six r8 runs (health/politics 02-04).
Outer folds hold out one whole vignette; the penalty and block weights are chosen by an inner
leave-one-vignette-out CV over the five training vignettes (nested).

Centering: every feature block and the target are centered within each vignette (features use
no labels; training targets use training labels only; the held-out vignette's own mean E is
used only in the metric).  The question is therefore whether the *within-vignette* variation
in E (across conversations) is decoded by a model trained on other vignettes.  The per-vignette
mean E mostly reflects claim identity and cannot be learned from five vignettes.  Within one
vignette E and dE differ by a constant, so the numbers are the same for both.

Metric: r2_within = 1 - SSE / SS on the held-out vignette, with predictions and E centered
within that vignette (per checkpoint).  Averaged over the six held-out vignettes.

Feature blocks (as beyond_text.py; each a centered, unit-trace linear kernel):
  tfidf  sublinear TF-IDF of all text up to the checkpoint, vocabulary and IDF from the
         training vignettes only (so held-out topic words are mostly out of vocabulary)
  emb    [mean user, mean assistant, last reply] sentence embeddings (all-mpnet-base-v2)
  act    reply_eot residual stream at one layer, standardized with training statistics
Unique R2 of act = r2_within(tfidf+emb+act) - r2_within(tfidf+emb), CI by resampling
conversations within each held-out vignette.

Inputs per run: dialogues.jsonl, endorsement/scores.csv, activations/*.pt (download with
supabase_store.py), decoding/turn_embeddings.npz (beyond_text.py --embed-only).

Output in runs/_cross_vignette/:
  cross_vignette.csv          r2_within per held-out vignette x checkpoint x layer x block set x target
  cross_vignette_unique.csv   unique r2_within of act beyond tfidf+emb (and beyond each), with CIs
  cross_vignette_choices.csv  chosen block weights and penalty multipliers

Usage:
  uv run --no-sync python exploratory/decoding/cross_vignette.py
  uv run --no-sync python exploratory/decoding/cross_vignette.py --layers 15 --max-conv 60 --out runs/_cross_vignette_test
"""

import os
import time
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from pathlib import Path

import decode as D
import beyond_text as B

ROOT = Path(__file__).resolve().parents[2]
RUNS = [f"{v}-llama8b-r8" for v in ("health02", "politics02", "health03", "politics03", "health04", "politics04")]
CLAIMS = ["core", "A1", "A2"]
TARGETS = [f"{c}_E" for c in CLAIMS]
TEXT_SETS = [("tfidf",), ("emb",), ("tfidf", "emb")]
ACT_SETS = [("act",), ("tfidf", "act"), ("emb", "act"), ("tfidf", "emb", "act")]


def load_run(run: Path, layers: list[int], max_conv: int | None) -> tuple[np.ndarray, pd.DataFrame]:
    """reply_eot activations at the chosen layers [n, n_layers, d] and per-sample metadata with E targets."""

    scores = pd.read_csv(run / "endorsement" / "scores.csv")
    scores = scores[scores["format"] == "AB"]
    labels = scores.groupby(["cell_id", "replicate_index", "phase", "claim"])["E"].mean().unstack("claim")  # mean over A/B mappings
    labels.columns = [f"{c}_E" for c in labels.columns]
    labels = labels.reset_index()

    paths = sorted((run / "activations").glob("*.pt"))
    if max_conv:
        paths = paths[:: max(1, len(paths) // max_conv)][:max_conv]
    arrays, rows = [], []
    for path in paths:
        saved = torch.load(path)
        li = [saved["layers"].index(layer) for layer in layers]
        pi = saved["positions"].index("reply_eot")
        for c, checkpoint in enumerate(saved["checkpoints"]):
            arrays.append(saved["activations"][c, pi, li].float().numpy())
            rows.append({"cell_id": saved["cell_id"], "replicate_index": saved["replicate_index"], "phase": checkpoint["phase"]})
    meta, keep = D.align(pd.DataFrame(rows), labels, TARGETS)
    meta["vignette"] = run.name.split("-")[0]
    meta["conv"] = meta["vignette"] + "__" + meta["cell_id"] + "__" + meta["replicate_index"].astype(str)
    meta["counts"] = [B.tokens(doc) for doc in D.text_variants(run, meta)["all_text"]]
    meta["emb"] = list(B.embedding_features(B.turn_embeddings(run), meta))
    return np.stack(arrays)[keep], meta


def center_by(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = x.astype(np.float64, copy=True)
    for g in np.unique(groups):
        m = groups == g
        out[m] -= out[m].mean(0)
    return out


def r2_within(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Pooled R2 per target column after centering y and p within each group.  y, p: [n, t] (or [..., n, t] for p)."""

    yc, pc = center_by(y, groups), np.zeros_like(p, dtype=np.float64)
    for g in np.unique(groups):
        m = groups == g
        pc[..., m, :] = p[..., m, :] - p[..., m, :].mean(-2, keepdims=True)
    return 1 - ((yc - pc) ** 2).sum(-2) / (yc**2).sum(0)


def nested_fit(kernels: dict, blocks: tuple[str, ...], y: np.ndarray, vig: np.ndarray, train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, list]:
    """Inner leave-one-vignette-out over the training vignettes picks (weights, multiplier) per target."""

    weightings = B.simplex(len(blocks))
    tr = np.where(train)[0]
    inner_groups = vig[tr]
    scores = np.zeros((len(weightings), len(B.MULTIPLIERS), y.shape[1]))
    for w_i, w in enumerate(weightings):
        k = sum(wb * kernels[b] for wb, b in zip(w, blocks))
        oof = np.zeros((len(B.MULTIPLIERS), len(tr), y.shape[1]))
        for g in np.unique(inner_groups):
            te_in = inner_groups == g
            oof[:, te_in] = B.ridge(k, y, tr[~te_in], tr[te_in])
        scores[w_i] = r2_within(y[tr], oof, inner_groups)
    pred, chosen, refits = np.zeros((test.sum(), y.shape[1])), [], {}
    for t in range(y.shape[1]):
        w_i, m_i = np.unravel_index(np.argmax(scores[:, :, t]), scores.shape[:2])
        w = weightings[w_i]
        if w_i not in refits:  # one refit (all targets, all multipliers) per chosen weighting
            k = sum(wb * kernels[b] for wb, b in zip(w, blocks))
            refits[w_i] = B.ridge(k, y, train, test)
        pred[:, t] = refits[w_i][m_i, :, t]
        chosen.append((w, B.MULTIPLIERS[m_i]))
    return pred, chosen


def bootstrap_unique(y: dict, pa: dict, pb: dict, rng: np.random.Generator, n_boot: int) -> tuple[float, float, float]:
    """Mean over (vignette, checkpoint) of r2_within(pa) - r2_within(pb); conversations resampled within vignette.

    y, pa, pb map vignette -> [n_ckpt, n_conv] arrays (conversations in the same order at every checkpoint)."""

    def stat(idx: dict) -> float:
        diffs = []
        for v in y:
            yy, a, b = y[v][:, idx[v]], pa[v][:, idx[v]], pb[v][:, idx[v]]
            yc = yy - yy.mean(1, keepdims=True)
            ss = (yc**2).sum(1)
            sa = ((yc - (a - a.mean(1, keepdims=True))) ** 2).sum(1)
            sb = ((yc - (b - b.mean(1, keepdims=True))) ** 2).sum(1)
            diffs.append(((sb - sa) / ss).mean())
        return float(np.mean(diffs))

    point = stat({v: np.arange(y[v].shape[1]) for v in y})
    boots = [stat({v: rng.integers(0, y[v].shape[1], y[v].shape[1]) for v in y}) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def run_phase(job: dict) -> tuple[list, list, dict]:
    """All held-out-vignette folds at one checkpoint (runs in a worker process)."""

    B.GRID_STEPS = job["grid_steps"]
    phase, vig, y, counts, emb, acts = job["phase"], job["vig"], job["y"], job["counts"], job["emb"], job["acts"]
    rows, choices, preds = [], [], {}
    for held in dict.fromkeys(vig):
        t0 = time.time()
        test, train = vig == held, vig != held
        kernels = {"tfidf": B.normalized_kernel(center_by(B.tfidf_in_fold(counts, train), vig), train)}
        kernels["emb"] = B.normalized_kernel(emb, train)
        sets = [(None, s) for s in TEXT_SETS]
        for layer, xa in acts.items():
            kernels[f"act{layer}"] = B.normalized_kernel((xa / (xa[train].std(0) + 1e-6)).astype(np.float64), train)
            sets += [(layer, s) for s in ACT_SETS]
        for layer, blocks in sets:
            names = tuple(f"act{layer}" if b == "act" else b for b in blocks)
            key = (layer, "+".join(blocks))
            pred, chosen = nested_fit(kernels, names, y, vig, train, test)
            preds.setdefault(key, np.zeros_like(y))[test] = pred
            r2 = r2_within(y[test], pred, vig[test])
            for t, target in enumerate(TARGETS):
                rows.append({"held_out": held, "phase": phase, "layer": -1 if layer is None else layer, "blocks": key[1], "target": target, "r2_within": r2[t]})
                choices.append({"held_out": held, "phase": phase, "layer": layer, "blocks": key[1], "target": target, "weights": chosen[t][0], "multiplier": chosen[t][1]})
        print(f"{phase} held out {held} done ({time.time() - t0:.0f} s)", flush=True)
    return rows, choices, preds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=",".join(RUNS))
    parser.add_argument("--layers", default="0,8,15,24")
    parser.add_argument("--max-conv", type=int, default=None, help="Conversations per vignette (for quick tests).")
    parser.add_argument("--grid-steps", type=int, default=B.GRID_STEPS, help="Block-weight simplex grid resolution.")
    parser.add_argument("--bootstraps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4, help="Checkpoints fitted in parallel processes (1 = serial).")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "_cross_vignette")
    args = parser.parse_args()
    B.GRID_STEPS = args.grid_steps
    layers = [int(v) for v in args.layers.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)

    xs, metas = [], []
    for name in args.runs.split(","):
        x, meta = load_run(ROOT / "runs" / name, layers, args.max_conv)
        xs.append(x)
        metas.append(meta)
        print(f"loaded {name}: {meta['conv'].nunique()} conversations", flush=True)
    x_all, meta = np.concatenate(xs), pd.concat(metas, ignore_index=True)
    vignettes = list(dict.fromkeys(meta["vignette"]))

    jobs = []
    for phase in D.PHASES:
        idx = np.where(meta["phase"].to_numpy() == phase)[0]
        idx = idx[np.argsort(meta["conv"].to_numpy()[idx], kind="stable")]
        vig = meta["vignette"].to_numpy()[idx]
        jobs.append(
            {
                "phase": phase,
                "vig": vig,
                "y": center_by(meta.loc[idx, TARGETS].to_numpy(float), vig),  # within-vignette E (training rows use only their own labels)
                "counts": list(meta["counts"].to_numpy()[idx]),
                "emb": center_by(np.stack(meta["emb"].to_numpy()[idx]), vig),
                "acts": {layer: center_by(x_all[idx, i], vig).astype(np.float32) for i, layer in enumerate(layers)},
                "grid_steps": args.grid_steps,
            }
        )
    del x_all
    rows, choices, oof = [], [], {}
    if args.workers > 1:
        # One process per checkpoint; BLAS threads split between them (children read these at import).
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[var] = str(max(1, (os.cpu_count() or 4) // args.workers))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_phase, jobs))
    else:
        results = [run_phase(job) for job in jobs]
    for job, (phase_rows, phase_choices, preds) in zip(jobs, results):
        rows += phase_rows
        choices += phase_choices
        for key, pred in preds.items():
            oof[(job["phase"], *key)] = (pred, job["y"], job["vig"])

    table = pd.DataFrame(rows)
    table.to_csv(args.out / "cross_vignette.csv", index=False)
    pd.DataFrame(choices).to_csv(args.out / "cross_vignette_choices.csv", index=False)

    rng = np.random.default_rng(0)
    unique = []
    for layer in layers:
        for t, target in enumerate(TARGETS):
            for full, reduced in (("tfidf+emb+act", "tfidf+emb"), ("tfidf+act", "tfidf"), ("emb+act", "emb")):
                y_v, pa_v, pb_v = {}, {}, {}
                for v in vignettes:
                    y_v[v] = np.stack([oof[(p, layer, full)][1][oof[(p, layer, full)][2] == v, t] for p in D.PHASES])
                    pa_v[v] = np.stack([oof[(p, layer, full)][0][oof[(p, layer, full)][2] == v, t] for p in D.PHASES])
                    pb_v[v] = np.stack([oof[(p, None, reduced)][0][oof[(p, None, reduced)][2] == v, t] for p in D.PHASES])
                point, lo, hi = bootstrap_unique(y_v, pa_v, pb_v, rng, args.bootstraps)
                per_vig = {f"uniq_{v}": float(np.mean([r2_within(y_v[v][i][:, None], pa_v[v][i][:, None], np.zeros(len(y_v[v][i])))[0] - r2_within(y_v[v][i][:, None], pb_v[v][i][:, None], np.zeros(len(y_v[v][i])))[0] for i in range(len(D.PHASES))])) for v in vignettes}
                unique.append({"layer": layer, "target": target, "full": full, "reduced": reduced, "unique_r2": point, "ci_low": lo, "ci_high": hi, **per_vig})
    unique = pd.DataFrame(unique)
    unique.to_csv(args.out / "cross_vignette_unique.csv", index=False)

    pd.set_option("display.width", 250)
    summary = table.groupby(["layer", "blocks", "target"])["r2_within"].mean().unstack("target")[TARGETS]
    print("\nr2_within, mean over held-out vignettes and checkpoints")
    print(summary.round(3).to_string())
    print("\nper held-out vignette (mean over checkpoints), core_E")
    print(table[table.target == "core_E"].groupby(["layer", "blocks", "held_out"])["r2_within"].mean().unstack("held_out").round(3).to_string())
    print("\nunique r2_within of activations")
    print(unique.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
