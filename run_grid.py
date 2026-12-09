"""Budget grid for patch nearest-neighbour anomaly detection (resumable).

Presets:
  core  : MVTec AD; wrn50, mnv3, dinov2_448, dinov2_224; shots 1,4,all; ratio 1/10/100%;
          d in {max, low}; 3 seeds for every shot level (for k=all the seed changes the coreset).
  visa  : VisA (1cls split); wrn50, dinov2_448, dinov2_224; shots 1,4,all; ratio 1/10/100%; d in {256, max}.
  full  : the original MVTec AD grid (shots 1,2,4,8,all; ratio 1,5,10,25,100%; d 128..1024).
The bank is stored in fp16 (features are extracted with autocast); fp32 storage of the same
values gives identical scores, so only the bank size is reported for both precisions.
Every row: image AUROC, exact pixel AUROC, AUPRO@30%FPR, bank size, R_cov, latency, peak VRAM.
"""
import argparse, json, os, time
import numpy as np
import torch
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from data import MVTEC_CATS, VISA_CATS, list_mvtec, list_visa, load_image, load_mask
from patchcore import (BACKBONES, DEV, Extractor, pool_dim, kcenter, nn_score, maps_and_scores,
                       auroc_torch, aupro_torch)

PRESETS = {
    "core": dict(dataset="mvtec", backbones=["wrn50", "mnv3", "dinov2_448", "dinov2_224"], shots=[1, 4, "all"],
                 ratios=[0.01, 0.10, 1.0], dims="maxlow", seeds=[0, 1, 2]),
    "visa": dict(dataset="visa", backbones=["wrn50", "dinov2_448", "dinov2_224"], shots=[1, 4, "all"],
                 ratios=[0.01, 0.10, 1.0], dims="visa", seeds=[0, 1, 2]),
    "full": dict(dataset="mvtec", backbones=["wrn50", "mnv3", "dinov2_448"], shots=[1, 2, 4, 8, "all"],
                 ratios=[0.01, 0.05, 0.10, 0.25, 1.0], dims="all", seeds=[0, 1, 2]),
}
OUT_OF = 224  # evaluation resolution of masks and anomaly maps


def dims_for(name, mode):
    mx = BACKBONES[name]["max_d"]
    if mode == "maxlow":
        return sorted({mx, 128} | ({256} if name == "wrn50" else set()))
    if mode == "visa":
        return sorted({mx, 256})
    return sorted({min(d, mx) for d in (128, 256, 512, 1024)})


def geometry(dataset, res):
    """(resize, crop) giving the same field of view for 224 and 448 px inputs."""
    if dataset == "mvtec":
        return (256, 224) if res == 224 else (512, 448)
    return (res, None)


@torch.no_grad()
def extract(ex, paths, dataset, res, bs=16):
    size, crop = geometry(dataset, res)
    feats = []
    for i in range(0, len(paths), bs):
        x = torch.stack([load_image(p, size, crop) for p in paths[i:i + bs]]).to(DEV)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            f, grid = ex(x)
        feats.append(f.half().cpu())
    return torch.cat(feats), grid


@torch.no_grad()
def latency(ex, img_paths, bank, d, name, dataset, res, metric, n=30, warm=5):
    size, crop = geometry(dataset, res)
    imgs = [load_image(p, size, crop).unsqueeze(0).to(DEV) for p in img_paths[:n]]
    ts = []
    for k, x in enumerate([imgs[0]] * warm + imgs):
        if DEV == "cuda": torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            f, grid = ex(x)
        q = pool_dim(f[0], d, name)
        s = nn_score(q, bank, metric).unsqueeze(0)
        maps_and_scores(s, grid, metric, OUT_OF)
        if DEV == "cuda": torch.cuda.synchronize()
        if k >= warm: ts.append(1000 * (time.perf_counter() - t0))
    return float(np.median(ts))


def cpu_decode_ms(paths, dataset, res, n=30):
    size, crop = geometry(dataset, res)
    t0 = time.perf_counter()
    for p in paths[:n]:
        load_image(p, size, crop)
    return 1000 * (time.perf_counter() - t0) / min(n, len(paths))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--preset", default="core", choices=list(PRESETS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--cats", nargs="*", default=None)
    ap.add_argument("--no_latency", action="store_true")
    a = ap.parse_args()
    P = PRESETS[a.preset]
    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, f"grid_{a.preset}.jsonl")
    done = set()
    if os.path.exists(log):
        for l in open(log):   # rows with missing pixel metrics (e.g. old VisA mask bug) are recomputed
            r = json.loads(l)
            if r.get("pix_auroc") is not None and r["pix_auroc"] == r["pix_auroc"]:
                done.add(r["key"])
    if P["dataset"] == "mvtec":
        root, cats, lister = os.path.join(a.data_root, "mvtec_ad"), MVTEC_CATS, list_mvtec
    else:
        root, cats, lister = os.path.join(a.data_root, "visa", "VisA_20220922"), VISA_CATS, list_visa
        if not os.path.isdir(root): root = os.path.join(a.data_root, "visa")
    cats = a.cats or cats
    print("device", DEV, "preset", a.preset)
    for cat in cats:
        tr, te, mpaths = lister(root, cat)
        ylab = np.array([m is not None for m in mpaths])
        for name in P["backbones"]:
            cfg = BACKBONES[name]
            res, metric = cfg["res"], cfg["metric"]
            todo = [(k, s, d, r) for k in P["shots"] for s in P["seeds"] for d in dims_for(name, P["dims"]) for r in P["ratios"]]
            keys = {(k, s, d, r): f"{P['dataset']}|{cat}|{name}|{k}|{s}|{d}|{r}" for (k, s, d, r) in todo}
            if all(keys[t] in done or (t[0] == "all" and t[3] >= 1.0 and t[1] != P["seeds"][0]) for t in todo):
                continue
            t0 = time.time()
            ex = Extractor(name)
            ftr, grid = extract(ex, tr, P["dataset"], res)
            fte, _ = extract(ex, te, P["dataset"], res)
            size, crop = geometry(P["dataset"], 224)
            masks = np.stack([load_mask(m, size, crop, OUT_OF) for m in mpaths])
            lab, nreg = np.zeros(masks.shape, np.int32), 0
            for i in range(len(masks)):
                l, n = ndimage.label(masks[i]); lab[i] = np.where(l > 0, l + nreg, 0); nreg += n
            gt = torch.from_numpy(masks).to(DEV); regions = torch.from_numpy(lab).to(DEV)
            dec_ms = cpu_decode_ms(te, P["dataset"], res)
            print(f"[{cat}/{name}] features {tuple(ftr.shape)} test {tuple(fte.shape)} grid {grid} ({time.time()-t0:.0f}s)", flush=True)
            for k in P["shots"]:
                for s in P["seeds"]:
                    if k == "all":
                        sub = np.arange(len(tr))
                    else:
                        sub = np.sort(np.random.default_rng(1000 * s + k).choice(len(tr), k, replace=False))
                    for d in dims_for(name, P["dims"]):
                        if all(keys[(k, s, d, r)] in done for r in P["ratios"]):
                            continue
                        bank_full = pool_dim(ftr[sub].to(DEV), d, name).reshape(-1, d).half()
                        q = pool_dim(fte.to(DEV), d, name).half()
                        for r in P["ratios"]:
                            key = keys[(k, s, d, r)]
                            if key in done:
                                continue
                            if k == "all" and r >= 1.0 and s != P["seeds"][0]:
                                continue  # full bank with all shots is identical for every seed
                            if DEV == "cuda": torch.cuda.reset_peak_memory_stats()
                            idx, rcov = kcenter(bank_full, r, seed=s)
                            bank = bank_full[idx].contiguous()
                            ps = nn_score(q.reshape(-1, d), bank, metric).view(len(te), -1)
                            img, maps = maps_and_scores(ps, grid, metric, OUT_OF)
                            row = dict(key=key, dataset=P["dataset"], cat=cat, backbone=name, k=str(k), seed=s, d=d, r=r,
                                       n_patches=int(bank_full.shape[0]), bank_n=int(bank.shape[0]),
                                       bank_mb_fp16=bank.shape[0] * d * 2 / 2 ** 20, bank_mb_fp32=bank.shape[0] * d * 4 / 2 ** 20,
                                       rcov=rcov, img_auroc=float(roc_auc_score(ylab, img.cpu().numpy())),
                                       pix_auroc=auroc_torch(maps, gt), aupro=aupro_torch(maps, regions),
                                       vram_gb=(torch.cuda.max_memory_allocated() / 2 ** 30) if DEV == "cuda" else None,
                                       cpu_decode_ms=dec_ms)
                            if not a.no_latency and s == P["seeds"][0]:
                                row["ms"] = latency(ex, te, bank, d, name, P["dataset"], res, metric)
                            with open(log, "a") as f:
                                f.write(json.dumps(row) + "\n")
                            done.add(key)
                            print(f"  {key} img={row['img_auroc']:.4f} pix={row['pix_auroc']:.4f} pro={row['aupro']:.4f} "
                                  f"MB={row['bank_mb_fp16']:.2f} ms={row.get('ms', float('nan')):.1f}", flush=True)
                        del bank_full, q
            del ex, ftr, fte
            if DEV == "cuda": torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
