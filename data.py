"""MVTec AD and VisA loaders (images + masks, resized/cropped consistently)."""
import csv, glob, os
import numpy as np
from PIL import Image
import torch

MVTEC_CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill",
              "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
MVTEC_TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}
VISA_CATS = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2",
             "pcb3", "pcb4", "pipe_fryum"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def list_mvtec(root, cat):
    tr = sorted(glob.glob(os.path.join(root, cat, "train", "good", "*.png")))
    te, ms = [], []
    for d in sorted(os.listdir(os.path.join(root, cat, "test"))):
        for f in sorted(glob.glob(os.path.join(root, cat, "test", d, "*.png"))):
            te.append(f)
            ms.append(None if d == "good" else os.path.join(root, cat, "ground_truth", d,
                                                            os.path.basename(f)[:-4] + "_mask.png"))
    return tr, te, ms


def list_visa(root, cat):
    """VisA_20220922 layout with split_csv/1cls.csv (object,split,label,image,mask)."""
    csvp = os.path.join(root, "split_csv", "1cls.csv")
    tr, te, ms = [], [], []
    for r in csv.DictReader(open(csvp)):
        if r["object"] != cat:
            continue
        img = os.path.join(root, r["image"])
        if r["split"] == "train":
            tr.append(img)
        else:
            te.append(img); ms.append(os.path.join(root, r["mask"]) if r["label"] == "anomaly" and r["mask"] else None)
    return tr, te, ms


def _resize_crop(im, size, crop, resample):
    """MVTec: resize short side to `size`, centre-crop `crop`. VisA: crop=None -> resize to crop x crop."""
    if crop is None:
        return im.resize((size, size), resample)
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((round(w * s), round(h * s)), resample)
    w, h = im.size
    l, t = (w - crop) // 2, (h - crop) // 2
    return im.crop((l, t, l + crop, t + crop))


def load_image(path, size, crop):
    im = Image.open(path).convert("RGB")
    im = _resize_crop(im, size, crop, Image.BILINEAR)
    x = (np.asarray(im, np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))


def load_mask(path, size, crop, out):
    if path is None:
        return np.zeros((out, out), bool)
    im = Image.open(path).convert("L")
    im = _resize_crop(im, size, crop, Image.NEAREST)
    if im.size != (out, out):
        im = im.resize((out, out), Image.NEAREST)
    return np.asarray(im) > 0   # MVTec masks are 0/255, VisA masks are 0/1
