"""Reduction-cost table (Table 4) with std across categories. Run from the code folder: python reduction_std.py"""
import glob, numpy as np, pandas as pd
TEX = {"carpet", "grid", "leather", "tile", "wood"}
MAXD = {"wrn50": 1024, "mnv3": 152, "dinov2_448": 384, "dinov2_224": 384}
R = pd.concat([pd.read_json(f, lines=True) for f in glob.glob("results/grid_*.jsonl")], ignore_index=True)
R["k"] = R["k"].astype(str)
R = R[R.pix_auroc.notna()].drop_duplicates("key", keep="last")
for ds in ["mvtec", "visa"]:
    D = R[R.dataset == ds]; print("#", ds)
    for b in ["wrn50", "mnv3", "dinov2_448", "dinov2_224"]:
        B = D[D.backbone == b]
        if B.empty: continue
        mx = MAXD[b]; low = min(B.d.unique())
        full = B[(B.r == 1.0) & (B.d == mx)].set_index(["cat", "k", "seed"])[["img_auroc", "aupro"]]
        fa = full.reset_index(); fa = fa[fa.k == "all"]
        for s in B.seed.unique():
            if s != 0 and len(fa): full = pd.concat([full, fa.assign(seed=s).set_index(["cat", "k", "seed"])])
        full = full[~full.index.duplicated()]
        def delta(sel, cats=None):
            x = sel.set_index(["cat", "k", "seed"])[["img_auroc", "aupro"]].join(full, rsuffix="_f", how="inner")
            if cats is not None: x = x[x.index.get_level_values(0).isin(cats)]
            x = x.assign(di=100*(x.img_auroc-x.img_auroc_f), dp=100*(x.aupro-x.aupro_f))
            pc = x.groupby(level=0)[["di", "dp"]].mean()
            return x.di.mean(), pc.di.std(), x.dp.mean(), pc.dp.std()
        out = []
        for lbl, sel in [("r10", B[(B.r == 0.1) & (B.d == mx)]), ("r1", B[(B.r == 0.01) & (B.d == mx)]),
                         ("dlow", B[(B.r == 1.0) & (B.d == low)]), ("both", B[(B.r == 0.01) & (B.d == low)])]:
            out.append((lbl,) + delta(sel))
        if ds == "mvtec":
            cats = B.cat.unique(); sel = B[(B.r == 0.01) & (B.d == mx)]
            out.append(("tex",) + delta(sel, [c for c in cats if c in TEX]))
            out.append(("obj",) + delta(sel, [c for c in cats if c not in TEX]))
        print(b, " | ".join(f"{l}: {a:+.2f}±{s1:.1f} / {c:+.2f}±{s2:.1f}" for l, a, s1, c, s2 in out))
