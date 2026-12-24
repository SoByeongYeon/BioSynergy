#!/usr/bin/env python3
"""Stage-resolved dynamic cross-modal interaction of the synergy route S.

Bashan et al. (Network Physiology, Nat. Commun. 2012) show that the network of
dynamic interactions between physiological systems RECONFIGURES across states
(e.g. denser in wake, sparse in deep sleep). BioSynergy's S route is built from
directed modality-pair relations r_{m<-n} inside the synergy key generator
(ModalityPairProductDiffSynergyKeyGenerator). This analysis tests whether those
learned pairwise relations reconfigure across sleep stages -- an operational,
learned analogue of Bashan's dynamic interaction networks.

Method (frozen checkpoint, no retraining):
  * for each test window, recompute -- from the model's OWN synergy_key_generator
    weights -- two per-pair interaction measures (the post-norm edge magnitude is a
    constant sqrt(d) by construction, since norm_edge is a non-affine LayerNorm, so
    we use magnitude-carrying quantities computed from the same inputs):
        edge_mag[i,j] = || W_E([u_i*u_j ; u_i - u_j]) ||   (PRE-norm relation strength)
        coup[i,j]     = cos(u_bar_i, u_bar_j)              (change-descriptor coupling)
    with u_bar = pooled W_p(LN(change)) -> per-window M x M matrices;
  * group windows by sleep stage and average -> per-stage interaction networks;
  * quantify reconfiguration across stages (per-pair spread, stage-network distance,
    wake-vs-deep contrast) for each measure.

Reuses common (model + dataloader). Saves a JSON + stage x pair heatmaps.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

THIS = Path(__file__).resolve()
if str(THIS.parent) not in sys.path:
    sys.path.insert(0, str(THIS.parent))

try:
    from .common import (
        DEFAULT_RESULTS_ROOT, build_pretrained_context, class_names,
        compute_components_from_batch, ensure_dir, write_json,
    )
except ImportError:  # Direct script execution.
    from common import (  # noqa: E402
        DEFAULT_RESULTS_ROOT, build_pretrained_context, class_names,
        compute_components_from_batch, ensure_dir, write_json,
    )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint-path", default=None)
    p.add_argument("--dataset", required=True)
    p.add_argument("--task", required=True)            # sleep_stage
    p.add_argument("--variant", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--specific-task", default="")
    p.add_argument("--num-class", type=int, default=5)
    p.add_argument("--class-names", default="")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--output-dir", default="")
    return p.parse_args()


@torch.no_grad()
def pair_interaction(kg, change_tokens, availability):
    """Per-window directed pairwise interaction from the key generator's own weights.

    NOTE: the module applies a non-affine LayerNorm (norm_edge) to each edge, so the
    POST-norm edge magnitude is a constant (=sqrt(d)); S uses only the edge DIRECTION.
    We therefore report magnitude-carrying measures computed from the same inputs:
      edge_mag[i,j] = || W_E([u_i*u_j ; u_i - u_j]) ||      (PRE-norm learned relation strength)
      coup[i,j]     = cos(u_bar_i, u_bar_j)                  (change-descriptor coupling, symmetric)
    where u_bar = pooled W_p(LN(change)). change_tokens:[B,M,K,d], availability:[B,M].
    Returns (edge_mag [B,M,M], coup [B,M,M])."""
    for attr in ("ln_in", "W_p", "W_E"):
        if not hasattr(kg, attr):
            raise RuntimeError(f"synergy_key_generator lacks '{attr}' -- expected "
                               f"ModalityPairProductDiffSynergyKeyGenerator, got {type(kg).__name__}")
    B, M, K, d = change_tokens.shape
    avail = availability.to(change_tokens.dtype)
    u = kg.W_p(kg.ln_in(change_tokens)) * avail.view(B, M, 1, 1)   # [B,M,K,d]
    u_bar = u.mean(dim=2)                                          # [B,M,d]
    un = torch.nn.functional.normalize(u_bar, dim=-1, eps=1e-8)
    edge_mag = torch.zeros(B, M, M, device=change_tokens.device)
    coup = torch.zeros(B, M, M, device=change_tokens.device)
    for i in range(M):
        for j in range(M):
            if i == j:
                continue
            prod = u_bar[:, i] * u_bar[:, j]
            feat = torch.cat([prod, u_bar[:, i] - u_bar[:, j]], dim=-1)
            a = (avail[:, i] * avail[:, j])
            edge_mag[:, i, j] = kg.W_E(feat).norm(dim=-1) * a     # PRE-norm relation magnitude
            coup[:, i, j] = (un[:, i] * un[:, j]).sum(-1) * a     # cosine coupling (symmetric)
    return edge_mag, coup


@torch.no_grad()
def pair_edge_directions(kg, change_tokens, availability):
    """POST-norm directed edge VECTORS r_hat_{i<-j} = norm_edge(W_E([u_i*u_j; u_i-u_j])).
    These have ~constant norm (sqrt(d)) -- S uses their DIRECTION. Returns [B,M,M,d]
    (diag = 0). Direction reconfiguration across stages is what S actually consumes."""
    B, M, K, d = change_tokens.shape
    avail = availability.to(change_tokens.dtype)
    u_bar = (kg.W_p(kg.ln_in(change_tokens)) * avail.view(B, M, 1, 1)).mean(dim=2)  # [B,M,d]
    E = torch.zeros(B, M, M, d, device=change_tokens.device)
    for i in range(M):
        for j in range(M):
            if i == j:
                continue
            prod = u_bar[:, i] * u_bar[:, j]
            feat = torch.cat([prod, u_bar[:, i] - u_bar[:, j]], dim=-1)
            a = (avail[:, i] * avail[:, j]).view(B, 1)
            E[:, i, j] = kg.norm_edge(kg.W_E(feat)) * a            # [B,d] post-norm direction
    return E


@torch.no_grad()
def synergy_keys(kg, change_tokens, availability):
    """The actual synergy keys K^S the module emits, pooled over the K token slots.
    Calls the module's own forward (exact). Returns [B,M,d]."""
    Ks = kg(change_tokens, availability)                          # [B,M,K,d]
    return Ks.mean(dim=2)                                         # pool token slots -> [B,M,d]


def stage_label(s, names):
    return names[s] if s < len(names) else str(s)


def aggregate_measure(A_all, y, stages, names, pairs, pair_names):
    """A_all:[N,M,M] directed per-window. Returns per-stage undirected pair strengths,
    totals, directed matrices, and reconfiguration metrics for this single measure."""
    per_stage, per_stage_total, per_stage_matrix = {}, {}, {}
    for s in stages:
        m = (y == s)
        if m.sum() == 0:
            continue
        mat = A_all[m].mean(0)                                     # [M,M] directed mean
        und = {pn: float((mat[i, j] + mat[j, i]) / 2.0) for (i, j), pn in zip(pairs, pair_names)}
        lbl = stage_label(s, names)
        per_stage[lbl] = und
        per_stage_total[lbl] = float(np.mean(list(und.values())))
        per_stage_matrix[lbl] = mat.tolist()
    stage_keys = list(per_stage.keys())
    pair_spread = {}
    for pn in pair_names:
        vals = np.array([per_stage[s][pn] for s in stage_keys])
        pair_spread[pn] = {"min": float(vals.min()), "max": float(vals.max()),
                           "range": float(vals.max() - vals.min()),
                           "cv": float(vals.std() / (abs(vals.mean()) + 1e-9))}

    def und_vec(s):
        return np.array([per_stage[s][pn] for pn in pair_names])
    net_dist = {f"{a}|{b}": float(np.linalg.norm(und_vec(a) - und_vec(b)))
                for a, b in itertools.combinations(stage_keys, 2)}
    wake_deep = None
    if "W" in per_stage and "N3" in per_stage:
        wake_deep = {pn: {"W": per_stage["W"][pn], "N3": per_stage["N3"][pn],
                          "W_minus_N3": per_stage["W"][pn] - per_stage["N3"][pn]} for pn in pair_names}
    return {"per_stage_pair_strength": per_stage, "per_stage_total_strength": per_stage_total,
            "per_stage_directed_matrix": per_stage_matrix, "pair_spread_across_stages": pair_spread,
            "stage_network_frobenius_dist": net_dist, "wake_vs_N3": wake_deep,
            "_stage_keys": stage_keys}


def print_table(title, agg, pair_names):
    per_stage, per_total = agg["per_stage_pair_strength"], agg["per_stage_total_strength"]
    print(f"\n--- {title} ---")
    print("stage    " + "  ".join(f"{pn:>9s}" for pn in pair_names) + "   total")
    for s in agg["_stage_keys"]:
        row = "  ".join(f"{per_stage[s][pn]:9.3f}" for pn in pair_names)
        print(f"{s:8s} {row}   {per_total[s]:.3f}")
    print("  spread(max-min):", {pn: round(agg["pair_spread_across_stages"][pn]['range'], 3) for pn in pair_names})


def save_heatmap(out_dir, fname, agg, pair_names, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        per_stage = agg["per_stage_pair_strength"]
        sk = agg["_stage_keys"]
        Z = np.array([[per_stage[s][pn] for pn in pair_names] for s in sk])
        fig, ax = plt.subplots(figsize=(1.1 * len(pair_names) + 1.5, 0.5 * len(sk) + 1.5))
        im = ax.imshow(Z, aspect="auto", cmap="magma")
        ax.set_xticks(range(len(pair_names)))
        ax.set_xticklabels(pair_names, rotation=30, ha="right")
        ax.set_yticks(range(len(sk)))
        ax.set_yticklabels(sk)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.8)
        lo, hi = float(Z.min()), float(Z.max())
        for a in range(Z.shape[0]):
            for b in range(Z.shape[1]):
                ax.text(b, a, f"{Z[a, b]:.2f}", ha="center", va="center",
                        color="white" if Z[a, b] < lo + (hi - lo) * 0.6 else "black", fontsize=7)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{fname}.{ext}", dpi=300, bbox_inches="tight")
        return True
    except Exception as e:
        print(f"[warn] figure '{fname}' skipped: {e}")
        return False


def main():
    cli = parse_args()
    ctx = build_pretrained_context(cli, split=cli.split)
    model, device = ctx.model, ctx.device
    kg = getattr(model, "synergy_key_generator", None)
    if kg is None:
        raise RuntimeError("model has no synergy_key_generator (need a PairProdDiff S variant)")
    modalities = [str(m).lower() for m in getattr(model, "modalities", [])]
    M = len(modalities)
    names = class_names(int(cli.num_class), cli.class_names)

    stages = list(range(int(cli.num_class)))
    d_model = None
    # per-stage running sums for DIRECTION-based measures (what S actually uses):
    #   edge direction vectors [M,M,d] and synergy keys K^S [M,d]
    dir_sum = {s: None for s in stages}   # [M,M,d]
    ks_sum = {s: None for s in stages}    # [M,d]
    stg_cnt = {s: 0 for s in stages}

    edge_chunks, coup_chunks, label_chunks, seen = [], [], [], 0
    for batch in ctx.loader:
        comps, labels, avail = compute_components_from_batch(model, batch, device)
        C = comps.get("C", None)
        if not C:
            raise RuntimeError("components have no change tokens 'C'")
        C_stack = torch.stack([C[m] for m in range(M)], dim=1)    # [B,M,K,d]
        edge_mag, coup = pair_interaction(kg, C_stack, avail)     # [B,M,M] x2 (scalar)
        edge_dir = pair_edge_directions(kg, C_stack, avail)       # [B,M,M,d] (post-norm dir)
        ks = synergy_keys(kg, C_stack, avail)                     # [B,M,d] (actual K^S)
        if d_model is None:
            d_model = ks.shape[-1]
        edge_chunks.append(edge_mag.detach().cpu().numpy())
        coup_chunks.append(coup.detach().cpu().numpy())
        yb = labels.detach().cpu().numpy().astype(int)
        label_chunks.append(yb)
        ed = edge_dir.detach().cpu().numpy()
        ksn = ks.detach().cpu().numpy()
        for s in np.unique(yb):
            s = int(s)
            if s not in stg_cnt:
                continue
            m = (yb == s)
            de = ed[m].sum(0)
            dk = ksn[m].sum(0)
            dir_sum[s] = de if dir_sum[s] is None else dir_sum[s] + de
            ks_sum[s] = dk if ks_sum[s] is None else ks_sum[s] + dk
            stg_cnt[s] += int(m.sum())
        seen += edge_mag.shape[0]
        if cli.max_samples and seen >= cli.max_samples:
            break
    E_all = np.concatenate(edge_chunks, 0)                        # [N,M,M]
    Cp_all = np.concatenate(coup_chunks, 0)                       # [N,M,M]
    y = np.concatenate(label_chunks, 0).astype(int)               # [N]

    pairs = list(itertools.combinations(range(M), 2))             # undirected pairs
    pair_names = [f"{modalities[i]}-{modalities[j]}" for i, j in pairs]

    edge_agg = aggregate_measure(E_all, y, stages, names, pairs, pair_names)
    coup_agg = aggregate_measure(Cp_all, y, stages, names, pairs, pair_names)

    # ---- DIRECTION-based reconfiguration (closes "S only uses direction" gap) ----
    pres = [s for s in stages if stg_cnt[s] > 0]
    dir_mean = {stage_label(s, names): (dir_sum[s] / stg_cnt[s]) for s in pres}   # [M,M,d]
    ks_mean = {stage_label(s, names): (ks_sum[s] / stg_cnt[s]) for s in pres}     # [M,d]
    sk = [stage_label(s, names) for s in pres]
    csqrt = float(np.sqrt(d_model))

    def cos(a, b):
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        return float((a * b).sum() / (na * nb + 1e-9))

    # (A) edge-DIRECTION: within-stage consistency rho = ||mean dir||/sqrt(d);
    #     cross-stage angular reconfiguration 1 - cos(mean_dir) per undirected pair.
    edge_dir_consistency = {}   # stage -> pair -> rho in [0,1]
    for s in sk:
        und = {}
        for (i, j), pn in zip(pairs, pair_names):
            v = (dir_mean[s][i, j] + dir_mean[s][j, i]) / 2.0
            und[pn] = float(np.linalg.norm(v) / csqrt)
        edge_dir_consistency[s] = und
    edge_dir_recfg = {}   # pair -> {stage|stage: 1-cos}
    for (i, j), pn in zip(pairs, pair_names):
        dd = {}
        for a, b in itertools.combinations(sk, 2):
            va = (dir_mean[a][i, j] + dir_mean[a][j, i]) / 2.0
            vb = (dir_mean[b][i, j] + dir_mean[b][j, i]) / 2.0
            dd[f"{a}|{b}"] = 1.0 - cos(va, vb)
        edge_dir_recfg[pn] = dd

    # (B) K^S keys: per-modality cross-stage angular distance; stage-network = Frobenius over modalities.
    ks_recfg_per_mod = {}     # modality -> {stage|stage: 1-cos}
    for mi, mod in enumerate(modalities):
        dd = {}
        for a, b in itertools.combinations(sk, 2):
            dd[f"{a}|{b}"] = 1.0 - cos(ks_mean[a][mi], ks_mean[b][mi])
        ks_recfg_per_mod[mod] = dd
    ks_stage_net = {}         # stage|stage -> mean over modalities of (1-cos)
    for a, b in itertools.combinations(sk, 2):
        ks_stage_net[f"{a}|{b}"] = float(np.mean([ks_recfg_per_mod[m][f"{a}|{b}"] for m in modalities]))

    out = {
        "dataset": cli.dataset, "task": cli.task, "variant": cli.variant, "split": cli.split,
        "modalities": modalities, "n_windows": int(y.size),
        "n_per_stage": {stage_label(s, names): int((y == s).sum()) for s in stages},
        "pair_names": pair_names,
        "edge_magnitude": {k: v for k, v in edge_agg.items() if not k.startswith("_")},
        "coupling_cosine": {k: v for k, v in coup_agg.items() if not k.startswith("_")},
        "edge_direction": {
            "within_stage_consistency": edge_dir_consistency,   # stage -> pair -> ||mean dir||/sqrt(d)
            "cross_stage_reconfig_1_minus_cos": edge_dir_recfg,  # pair -> stage|stage -> 1-cos
        },
        "synergy_key_KS": {
            "per_modality_reconfig_1_minus_cos": ks_recfg_per_mod,  # modality -> stage|stage -> 1-cos
            "stage_network_dist": ks_stage_net,                     # stage|stage -> mean over modalities
        },
        "note": "Measures recomputed from FROZEN synergy_key_generator weights, windows grouped "
                "by sleep stage (labels used ONLY for grouping). edge_magnitude/coupling_cosine are "
                "input-side (pre-norm); edge_direction (POST-norm unit edge that S consumes) and "
                "synergy_key_KS (the actual emitted keys K^S = kg.forward) are the direction-based "
                "measures of what S actually propagates. Tests Bashan-style state reconfiguration.",
    }
    out_dir = Path(cli.output_dir) if cli.output_dir else (
        DEFAULT_RESULTS_ROOT / "synergy_dynamic_interaction" / f"{cli.dataset}_{cli.task}" / cli.variant)
    ensure_dir(out_dir)
    write_json(out_dir / "dynamic_interaction.json", out)

    print(f"\n=== S dynamic interaction | {cli.dataset}/{cli.task} | N={y.size} ===")
    print("n_per_stage:", out["n_per_stage"])
    print_table("edge_magnitude  ||W_E([prod;diff])||  (PRE-norm relation strength)", edge_agg, pair_names)
    print_table("coupling_cosine  cos(u_bar_i, u_bar_j)", coup_agg, pair_names)

    # direction-based summaries (what S actually uses)
    print("\n--- edge_DIRECTION within-stage consistency  ||mean unit-edge||/sqrt(d)  (0..1) ---")
    print("stage    " + "  ".join(f"{pn:>9s}" for pn in pair_names))
    for s in sk:
        print(f"{s:8s} " + "  ".join(f"{edge_dir_consistency[s][pn]:9.3f}" for pn in pair_names))
    if "W" in sk and "N3" in sk:
        print("\n--- edge_DIRECTION reconfiguration  1-cos( dir@W , dir@N3 )  [higher = more rotated] ---")
        for pn in pair_names:
            print(f"   {pn:10s} {edge_dir_recfg[pn].get('W|N3', float('nan')):.4f}")
        print("--- K^S key reconfiguration  1-cos( K^S@W , K^S@N3 )  per modality ---")
        for mod in modalities:
            print(f"   {mod:10s} {ks_recfg_per_mod[mod].get('W|N3', float('nan')):.4f}")
    print("K^S stage-network dist (mean over modalities), top:",
          {k: round(v, 4) for k, v in sorted(ks_stage_net.items(), key=lambda x: -x[1])[:3]})
    h1 = save_heatmap(out_dir, "dynamic_interaction_edge_heatmap", edge_agg, pair_names,
                      f"S edge magnitude  ({cli.dataset} {cli.task})")
    h2 = save_heatmap(out_dir, "dynamic_interaction_coupling_heatmap", coup_agg, pair_names,
                      f"S coupling cos  ({cli.dataset} {cli.task})")
    print(f"[saved] {out_dir}/dynamic_interaction.json"
          + ("  + edge_heatmap" if h1 else "") + ("  + coupling_heatmap" if h2 else ""))


if __name__ == "__main__":
    main()
