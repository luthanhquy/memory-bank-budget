"""Aggregate grid_*.jsonl into the paper's tables (Markdown) and figures."""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from scipy import stats as ss

TEX = {"carpet", "grid", "leather", "tile", "wood"}
NAME = {"wrn50": "WRN-50 (224)", "mnv3": "MobileNetV3-L (224)", "dinov2_448": "DINOv2-S (448)", "dinov2_224": "DINOv2-S (224)"}
MAXD = {"wrn50": 1024, "mnv3": 152, "dinov2_448": 384, "dinov2_224": 384}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args()
    R = pd.concat([pd.read_json(f, lines=True) for f in glob.glob(os.path.join(a.out, "grid_*.jsonl"))], ignore_index=True)
    R["k"] = R["k"].astype(str)
    R = R[R.pix_auroc.notna()].drop_duplicates("key", keep="last")
    L = []; P = L.append
    for ds in sorted(R.dataset.unique()):
        D = R[R.dataset == ds]
        P(f"# {ds}\n")
        # mean over categories per (backbone,k,seed,d,r), then mean/std over seeds
        cfg = D.groupby(["backbone", "k", "seed", "d", "r"]).agg(img=("img_auroc", "mean"), pix=("pix_auroc", "mean"),
                                                                  pro=("aupro", "mean"), mb=("bank_mb_fp16", "mean"),
                                                                  ms=("ms", "mean"), vram=("vram_gb", "max"), n=("cat", "count")).reset_index()
        agg = cfg.groupby(["backbone", "k", "d", "r"]).agg(img=("img", "mean"), img_sd=("img", "std"), pix=("pix", "mean"),
                                                           pro=("pro", "mean"), mb=("mb", "mean"), ms=("ms", "mean"),
                                                           vram=("vram", "max")).reset_index()
        if ds == "mvtec":
            q = agg[(agg.backbone == "wrn50") & (agg.k == "all") & (agg.r == 0.1) & (agg.d == 1024)]
            if len(q):
                P("## Table 1 reproduction (WRN-50, all, r=10%, d=1024), %\n")
                P(f"img {100*q.img.iloc[0]:.2f} | pix {100*q.pix.iloc[0]:.2f} | AUPRO {100*q.pro.iloc[0]:.2f}  (published PatchCore-10%: 99.0 / 98.1 / 93.5)\n")
        P("## Full bank vs shots (r=100%, max d): img AUROC ± std over seeds | pix | AUPRO | MB(fp16) | ms\n")
        P("| Backbone | k | img | pix | AUPRO | MB | ms |\n|---|---|---|---|---|---|---|")
        for b in [x for x in NAME if x in D.backbone.unique()]:
            for k in sorted(D.k.unique(), key=lambda x: 999 if x == "all" else int(x)):
                q = agg[(agg.backbone == b) & (agg.k == k) & (agg.r == 1.0) & (agg.d == MAXD[b])]
                if len(q):
                    r = q.iloc[0]
                    P(f"| {NAME[b]} | {k} | {r.img:.3f} ± {0 if np.isnan(r.img_sd) else r.img_sd:.3f} | {r.pix:.3f} | {r.pro:.3f} | {r.mb:.2f} | {r.ms:.1f} |")
        P("\n## All configurations (mean over categories; ± std over seeds)\n")
        P("| Backbone | k | r | d | img | pix | AUPRO | MB fp16 | ms | VRAM GB |\n|---|---|---|---|---|---|---|---|---|---|")
        for _, r in agg.sort_values(["backbone", "k", "d", "r"]).iterrows():
            P(f"| {NAME[r.backbone]} | {r.k} | {r.r:.0%} | {r.d} | {r.img:.3f} ± {0 if np.isnan(r.img_sd) else r.img_sd:.3f} | {r.pix:.3f} | {r.pro:.3f} | {r.mb:.2f} | {r.ms:.1f} | {r.vram:.2f} |")
        # Pareto
        front = agg.sort_values("mb"); best, pts = -1, []
        for _, r in front.iterrows():
            if r.img > best + 1e-9: pts.append(r); best = r.img
        P("\n## Global Pareto front (img AUROC vs MB)\n")
        for r in pts:
            P(f"- {NAME[r.backbone]} k={r.k} r={r.r:.0%} d={r.d}: {r.img:.3f} @ {r.mb:.2f} MB, {r.ms:.1f} ms")
        # reductions: per category/k/seed differences vs full bank, max d
        P("\n## Reduction cost (percentage points; img / AUPRO); mean over categories, shot levels, seeds\n")
        P("| Reduction | " + " | ".join(NAME[b] for b in NAME if b in D.backbone.unique()) + " |\n|---|" + "---|" * len([b for b in NAME if b in D.backbone.unique()]))
        rows = {}
        for b in [x for x in NAME if x in D.backbone.unique()]:
            B = D[D.backbone == b]; mx = MAXD[b]; low = min(B.d.unique())
            full = B[(B.r == 1.0) & (B.d == mx)].set_index(["cat", "k", "seed"])[["img_auroc", "aupro"]]
            # full bank with all shots exists only for seed 0 -> broadcast
            fa = full.reset_index(); fa = fa[fa.k == "all"]
            for s in B.seed.unique():
                if s != 0 and len(fa):
                    full = pd.concat([full, fa.assign(seed=s).set_index(["cat", "k", "seed"])])
            full = full[~full.index.duplicated()]

            def delta(sel, cats=None):
                x = sel.set_index(["cat", "k", "seed"])[["img_auroc", "aupro"]].join(full, rsuffix="_f", how="inner")
                if cats is not None:
                    x = x[x.index.get_level_values(0).isin(cats)]
                return 100 * (x.img_auroc - x.img_auroc_f).mean(), 100 * (x.aupro - x.aupro_f).mean()
            for lbl, sel in [("r 100%→10%", B[(B.r == 0.1) & (B.d == mx)]), ("r 100%→1%", B[(B.r == 0.01) & (B.d == mx)]),
                             (f"d max→low", B[(B.r == 1.0) & (B.d == low)]), ("r 1% and low d", B[(B.r == 0.01) & (B.d == low)])]:
                rows.setdefault(lbl, []).append("%+.2f / %+.2f" % delta(sel))
            if ds == "mvtec":
                cats = B.cat.unique()
                rows.setdefault("r→1% textures (img)", []).append("%+.2f" % delta(B[(B.r == 0.01) & (B.d == mx)], [c for c in cats if c in TEX])[0])
                rows.setdefault("r→1% objects (img)", []).append("%+.2f" % delta(B[(B.r == 0.01) & (B.d == mx)], [c for c in cats if c not in TEX])[0])
        for k, v in rows.items():
            P(f"| {k} | " + " | ".join(v) + " |")
        # per-category worst cases for WRN r=1%
        if "wrn50" in D.backbone.unique():
            B = D[(D.backbone == "wrn50") & (D.d == 1024)]
            f = B[B.r == 1.0].groupby("cat").img_auroc.mean(); o = B[B.r == 0.01].groupby("cat").img_auroc.mean()
            P("\nWRN-50 r=1% per category (img pp): " + ", ".join(f"{c} {100*(o[c]-f[c]):+.1f}" for c in (o - f).sort_values().index))
        # coverage radius
        P("\n## Coverage radius R_cov(1%) vs smallest sufficient ratio (within 0.5 pp of full bank), max d\n")
        for b in [x for x in NAME if x in D.backbone.unique()]:
            B = D[(D.backbone == b) & (D.d == MAXD[b])]
            ratios = sorted(B.r.unique())
            recs = []
            for (c, k, s), g in B.groupby(["cat", "k", "seed"]):
                fb = B[(B.cat == c) & (B.k == k) & (B.r == 1.0)].img_auroc
                if g[g.r == 0.01].empty or fb.empty: continue
                ok = [r for r in ratios if (g[g.r == r].img_auroc.mean() >= fb.mean() - 0.005)]
                recs.append(dict(k=k, rcov=g[g.r == 0.01].rcov.iloc[0], need=min(ok) if ok else 1.0))
            X = pd.DataFrame(recs)
            if len(X) > 3:
                rho = ss.spearmanr(X.rcov, X.need)
                per = ", ".join(f"k={k}: {ss.spearmanr(g.rcov, g.need).statistic:.2f}" for k, g in X.groupby("k") if len(g) > 3 and g.need.nunique() > 1)
                P(f"- {NAME[b]}: rho={rho.statistic:.2f} (p={rho.pvalue:.2g}, n={len(X)}); per shot level: {per}")
        lat = agg[agg.r <= 0.1].ms
        P(f"\nLatency r<=10%: {lat.min():.1f}–{lat.max():.1f} ms; CPU decode {D.cpu_decode_ms.mean():.1f} ms; peak VRAM {D.vram_gb.max():.2f} GB\n")
        make_figs(agg, ds, a.out)
    open(os.path.join(a.out, "tables.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def make_figs(agg, ds, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"wrn50": "#1f77b4", "mnv3": "#2ca02c", "dinov2_448": "#ff7f0e", "dinov2_224": "#9467bd"}
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for b in [x for x in NAME if x in agg.backbone.unique()]:
        q = agg[agg.backbone == b].sort_values("mb")
        ax.scatter(q.mb, q.img, s=4, alpha=0.25, color=col[b])
        best, xs, ys = -1, [], []
        for _, r in q.iterrows():
            if r.img > best: xs.append(r.mb); ys.append(r.img); best = r.img
        ax.step(xs, ys, where="post", color=col[b], label=NAME[b], lw=1.5)
    ax.set_xscale("log"); ax.set_xlabel("Memory bank size (MB, log scale)"); ax.set_ylabel("Image AUROC (" + {"mvtec": "MVTec AD", "visa": "VisA"}.get(ds, ds) + " mean)")
    ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_pareto_{ds}.png"), dpi=600); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for b in [x for x in NAME if x in agg.backbone.unique()]:
        q = agg[(agg.backbone == b) & (agg.r == 1.0) & (agg.d == MAXD[b])]
        ks = sorted(q.k.unique(), key=lambda x: 999 if x == "all" else int(x))
        ax.plot(range(len(ks)), [q[q.k == k].img.iloc[0] for k in ks], marker="o", color=col[b], label=NAME[b])
        ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks)
    ax.set_xlabel("Normal shots"); ax.set_ylabel("Image AUROC (full bank)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"fig_shots_{ds}.png"), dpi=600); plt.close(fig)


if __name__ == "__main__":
    main()
