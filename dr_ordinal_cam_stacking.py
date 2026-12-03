# %% [markdown]
# # Threshold-wise Grad-CAM Guided Ordinal Stacking for Diabetic Retinopathy Grading
#
# Special Project - Harun Baskan, Istanbul Arel University
#
# This notebook runs every experiment reported in the paper. When it finishes it writes a
# `results/` folder (figures, csv tables, LaTeX macros) and zips it as `results.zip`.
#
# **How to run (recommended: Kaggle Notebook)**
# 1. kaggle.com -> Create -> New Notebook -> File -> Import Notebook -> choose this .ipynb
# 2. Right panel: *Add Input* -> Competitions -> `APTOS 2019 Blindness Detection` (accept the rules once)
# 3. Settings: Accelerator = **GPU T4 x2** or **P100**, Internet = **On** (needed for ImageNet weights)
# 4. Run All. When it is done, download `/kaggle/working/results.zip` from the Output panel.
#
# **Google Colab alternative**: Runtime -> Change runtime type -> T4 GPU. Run the Colab cell below,
# upload your `kaggle.json` when asked (Kaggle -> Settings -> API -> Create New Token) and accept the
# competition rules on the Kaggle website first.
#
# Expected run time on a T4: about 60-80 minutes in total.

# %%
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = os.path.exists("/kaggle/input")
if IN_COLAB or IN_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=False)

# %% [markdown]
# ## Colab only: download APTOS 2019 with the Kaggle API (skipped automatically on Kaggle)

# %%
if IN_COLAB and not os.path.exists("/content/aptos/train.csv"):
    from google.colab import files
    print("Upload kaggle.json")
    files.upload()
    os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
    os.replace("kaggle.json", os.path.expanduser("~/.kaggle/kaggle.json"))
    os.chmod(os.path.expanduser("~/.kaggle/kaggle.json"), 0o600)
    subprocess.run(["kaggle", "competitions", "download", "-c", "aptos2019-blindness-detection",
                    "-p", "/content/aptos"], check=True)
    subprocess.run(["unzip", "-q", "-o", "/content/aptos/aptos2019-blindness-detection.zip",
                    "train.csv", "train_images/*", "-d", "/content/aptos"], check=True)

# %% [markdown]
# ## 1. Configuration

# %%
import json, math, time, random, glob, warnings
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV, cross_val_predict, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error,
                             confusion_matrix, roc_auc_score, roc_curve, precision_recall_fscore_support,
                             make_scorer)
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

TEST_MODE = os.environ.get("DR_TEST_MODE", "0") == "1"   # tiny synthetic smoke test, not used for the paper


@dataclass
class Config:
    data_dir: str = ""
    work_dir: str = ""
    backbone: str = "efficientnet_b0"
    pretrained: bool = True
    img_size: int = 288
    epochs: int = 12
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    n_folds: int = 5
    test_size: float = 0.15
    num_classes: int = 5
    seed: int = 42
    num_workers: int = 2
    cam_thr: float = 0.5          # level used for the "activated area" statistic
    deletion_frac: float = 0.2    # share of pixels removed in the deletion (faithfulness) test
    n_boot: int = 1000
    run_learning_curve: bool = True


cfg = Config()
if TEST_MODE:
    cfg.pretrained, cfg.img_size, cfg.epochs, cfg.batch_size = False, 64, 1, 8
    cfg.n_folds, cfg.num_workers, cfg.n_boot = 3, 0, 50

if IN_KAGGLE:
    # Kaggle mounts competition data in different places depending on the notebook version,
    # so search for train.csv instead of assuming one path.
    hits = sorted(glob.glob("/kaggle/input/**/train.csv", recursive=True), key=len)
    hits = [h for h in hits if os.path.isdir(os.path.join(os.path.dirname(h), "train_images"))]
    if not hits:
        raise FileNotFoundError("APTOS train.csv not found under /kaggle/input. Add the competition "
                                "'APTOS 2019 Blindness Detection' with Add Input and accept its rules.")
    cfg.data_dir = os.path.dirname(hits[0])
    cfg.work_dir = "/kaggle/working"
    print("data found at:", cfg.data_dir)
elif IN_COLAB:
    cfg.data_dir, cfg.work_dir = "/content/aptos", "/content"
else:
    cfg.data_dir = os.environ.get("DR_DATA_DIR", "./aptos")
    cfg.work_dir = os.environ.get("DR_WORK_DIR", ".")

OUT = os.path.join(cfg.work_dir, "results")
FIG, TAB = os.path.join(OUT, "figs"), os.path.join(OUT, "tables")
CACHE = os.path.join(cfg.work_dir, "cache_%d" % cfg.img_size)
for d in (OUT, FIG, TAB, CACHE):
    os.makedirs(d, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
K = cfg.num_classes


def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    os.environ["PYTHONHASHSEED"] = str(s)


seed_everything(cfg.seed)
import platform, sklearn
print("device:", DEVICE, "| GPU:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "-")
print("Python", platform.python_version(), "| PyTorch", torch.__version__, "| timm", timm.__version__,
      "| scikit-learn", sklearn.__version__, "| OpenCV", cv2.__version__, "| NumPy", np.__version__, "| pandas", pd.__version__)
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.bbox": "tight", "savefig.dpi": 200})


def savefig(name):
    plt.savefig(os.path.join(FIG, name + ".pdf"))
    plt.savefig(os.path.join(FIG, name + ".png"))
    plt.close()

# %% [markdown]
# ## 2. Data loading and preprocessing
# Border cropping (removes the black area around the retina), circular mask, CLAHE on the L
# channel of the LAB colour space, resize. Preprocessed images are cached as PNG once.

# %%
df = pd.read_csv(os.path.join(cfg.data_dir, "train.csv"))
df["path"] = df["id_code"].apply(lambda s: os.path.join(cfg.data_dir, "train_images", s + ".png"))
print(df.shape); print(df["diagnosis"].value_counts().sort_index())
# data integrity checks (exact duplicates only; near-duplicate images would need an image-similarity analysis)
print("Missing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate image IDs:", df["id_code"].duplicated().sum())
print("Missing image files:", (~df["path"].apply(os.path.isfile)).sum())


def crop_black_border(img, tol=7):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.sum() < 100:
        return img
    rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def preprocess(path, size):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = crop_black_border(img)
    h, w = img.shape[:2]
    s = max(h, w)                                   # pad to square so the retina is not stretched
    canvas = np.zeros((s, s, 3), np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    img = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    circle = np.zeros((size, size), np.uint8)
    cv2.circle(circle, (size // 2, size // 2), int(size * 0.49), 1, -1)
    return img * circle[..., None]


def cache_one(row):
    out = os.path.join(CACHE, row.id_code + ".png")
    if not os.path.exists(out):
        cv2.imwrite(out, cv2.cvtColor(preprocess(row.path, cfg.img_size), cv2.COLOR_RGB2BGR))
    return out


t0 = time.time()
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(8) as ex:
    df["cpath"] = list(ex.map(cache_one, df.itertuples()))
print("preprocessing done in %.1fs" % (time.time() - t0))

# %% [markdown]
# ## 3. Hold-out test split + stratified K folds

# %%
idx_trval, idx_test = train_test_split(np.arange(len(df)), test_size=cfg.test_size,
                                       stratify=df["diagnosis"], random_state=cfg.seed)
dtr = df.iloc[idx_trval].reset_index(drop=True)
dte = df.iloc[idx_test].reset_index(drop=True)
skf = StratifiedKFold(cfg.n_folds, shuffle=True, random_state=cfg.seed)
dtr["fold"] = -1
for f, (_, vi) in enumerate(skf.split(dtr, dtr["diagnosis"])):
    dtr.loc[vi, "fold"] = f
y_tr, y_te = dtr["diagnosis"].values, dte["diagnosis"].values

dist = pd.DataFrame({"Grade": range(K), "Name": GRADE_NAMES,
                     "All": np.bincount(df["diagnosis"], minlength=K),
                     "Train+CV": np.bincount(y_tr, minlength=K),
                     "Test": np.bincount(y_te, minlength=K)})
dist["Share(%)"] = (100 * dist["All"] / dist["All"].sum()).round(2)
dist.to_csv(os.path.join(TAB, "class_distribution.csv"), index=False)
print(dist)

fig, ax = plt.subplots(figsize=(6, 3.2))
bars = ax.bar(GRADE_NAMES, dist["All"], color="#4C72B0")
for b, v in zip(bars, dist["All"]):
    ax.text(b.get_x() + b.get_width() / 2, v + 15, f"{v}\n({100*v/dist['All'].sum():.1f}%)", ha="center", fontsize=8)
ax.set_ylabel("Number of images"); ax.set_title("APTOS 2019 class distribution"); ax.set_ylim(0, dist["All"].max() * 1.2)
savefig("class_distribution")

# raw vs preprocessed samples, one per grade
fig, axes = plt.subplots(2, K, figsize=(12, 5))
for g in range(K):
    r = df[df["diagnosis"] == g].iloc[0]
    raw = cv2.cvtColor(cv2.imread(r.path), cv2.COLOR_BGR2RGB)
    axes[0, g].imshow(cv2.resize(raw, (cfg.img_size, int(cfg.img_size * raw.shape[0] / raw.shape[1]))))
    axes[1, g].imshow(cv2.cvtColor(cv2.imread(r.cpath), cv2.COLOR_BGR2RGB))
    axes[0, g].set_title(f"Grade {g}: {GRADE_NAMES[g]}", fontsize=9)
    for a in axes[:, g]:
        a.axis("off")
axes[0, 0].text(-0.15, 0.5, "Raw", transform=axes[0, 0].transAxes, rotation=90, va="center")
axes[1, 0].text(-0.15, 0.5, "Preprocessed", transform=axes[1, 0].transAxes, rotation=90, va="center")
savefig("samples_preprocessing")

# %% [markdown]
# ## 4. Dataset, augmentation, model, ordinal (CORN) loss

# %%
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class FundusDS(Dataset):
    def __init__(self, paths, labels, train):
        self.p, self.y, self.train = list(paths), np.asarray(labels), train

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.p[i]), cv2.COLOR_BGR2RGB)
        if self.train:
            if random.random() < 0.5: img = img[:, ::-1]
            if random.random() < 0.5: img = img[::-1]
            ang = random.uniform(-25, 25)
            M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), ang, random.uniform(0.95, 1.08))
            img = cv2.warpAffine(np.ascontiguousarray(img), M, img.shape[1::-1])
            img = np.clip(img.astype(np.float32) * random.uniform(0.9, 1.1) + random.uniform(-10, 10), 0, 255)
        img = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), int(self.y[i])


def make_loader(paths, labels, train):
    return DataLoader(FundusDS(paths, labels, train), batch_size=cfg.batch_size, shuffle=train,
                      num_workers=cfg.num_workers, pin_memory=(DEVICE == "cuda"), drop_last=False)


class DRNet(nn.Module):
    """EfficientNet backbone that returns both the head logits and the last feature map."""

    def __init__(self, n_out):
        super().__init__()
        self.backbone = timm.create_model(cfg.backbone, pretrained=cfg.pretrained, num_classes=0, global_pool="")
        self.n_feat = self.backbone.num_features
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(self.n_feat, n_out)

    def forward(self, x):
        A = self.backbone(x)                     # B x C x h x w
        g = A.mean((2, 3))
        return self.head(self.drop(g)), A


def corn_loss(logits, y):
    """CORN loss (Shi, Cao & Raschka, 2023): task k is trained only on samples with y >= k."""
    total, n = 0.0, 0
    for k in range(K - 1):
        m = y >= k
        if m.sum() == 0:
            continue
        total = total + F.binary_cross_entropy_with_logits(logits[m, k], (y[m] > k).float(), reduction="sum")
        n += int(m.sum())
    return total / max(n, 1)


def corn_cum(logits):
    """P(y > k) for k = 0..K-2, rank consistent by construction (cumulative product)."""
    return torch.cumprod(torch.sigmoid(logits), dim=1)


def cum_to_class(c):
    c = np.asarray(c)
    p = np.zeros((len(c), K))
    p[:, 0] = 1 - c[:, 0]
    for k in range(1, K - 1):
        p[:, k] = c[:, k - 1] - c[:, k]
    p[:, K - 1] = c[:, K - 2]
    return np.clip(p, 0, 1)


def cum_to_grade(c):
    return (np.asarray(c) > 0.5).sum(1)

# %% [markdown]
# ## 5. Metrics

# %%
def metrics(y, pred, score_ref=None):
    out = {"Accuracy": accuracy_score(y, pred),
           "QWK": cohen_kappa_score(y, pred, weights="quadratic"),
           "Macro-F1": f1_score(y, pred, average="macro"),
           "MAE": mean_absolute_error(y, pred)}
    if score_ref is not None:          # score for referable DR (grade >= 2)
        out["AUC(ref)"] = roc_auc_score((np.asarray(y) >= 2).astype(int), score_ref)
    return out


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic")


def boot_ci(y, pred, fn=qwk, n=None, seed=0):
    n = n or cfg.n_boot
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    vals = [fn(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(vals, [2.5, 97.5])

# %% [markdown]
# ## 6. CNN training with K-fold cross-fitting
# The same loop trains the nominal baseline (cross-entropy, 5 outputs) and the ordinal model
# (CORN, 4 outputs). The number of epochs is fixed (no early stopping) so the held-out fold is
# never used for model selection; its predictions are therefore honest out-of-fold (OOF) values.

# %%
def train_one(mode, tr_paths, tr_y, va_paths, va_y, fold):
    n_out = K if mode == "ce" else K - 1
    seed_everything(cfg.seed + fold)
    model = DRNet(n_out).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    tl, vl = make_loader(tr_paths, tr_y, True), make_loader(va_paths, va_y, False)
    steps = cfg.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.15)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))
    loss_fn = (lambda o, y: F.cross_entropy(o, y)) if mode == "ce" else corn_loss
    hist = []
    for ep in range(cfg.epochs):
        model.train(); tr_loss, n, tr_pred, tr_true = 0.0, 0, [], []
        for x, y in tl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
                out, _ = model(x)
                loss = loss_fn(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tr_loss += loss.item() * len(y); n += len(y)
            tr_pred.append(decode(mode, out.detach().float())); tr_true.append(y.cpu().numpy())
        va_loss, va_out = evaluate(model, vl, mode, loss_fn)
        va_pred = decode(mode, torch.from_numpy(va_out))
        tp, tt = np.concatenate(tr_pred), np.concatenate(tr_true)
        hist.append({"fold": fold, "epoch": ep + 1, "train_loss": tr_loss / n, "val_loss": va_loss,
                     "train_qwk": qwk(tt, tp), "val_qwk": qwk(va_y, va_pred),
                     "train_acc": accuracy_score(tt, tp), "val_acc": accuracy_score(va_y, va_pred)})
        print(f"[{mode}] fold {fold} ep {ep+1:02d} tr_loss {hist[-1]['train_loss']:.4f} "
              f"val_loss {va_loss:.4f} val_qwk {hist[-1]['val_qwk']:.4f}")
    return model, hist


def decode(mode, out):
    if mode == "ce":
        return out.argmax(1).cpu().numpy()
    return cum_to_grade(corn_cum(out).cpu().numpy())


@torch.no_grad()
def evaluate(model, loader, mode, loss_fn=None):
    model.eval(); outs, tot, n = [], 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=(DEVICE == "cuda")):
            o, _ = model(x)
        o = o.float()
        if loss_fn is not None:
            tot += loss_fn(o, y).item() * len(y); n += len(y)
        outs.append(o.cpu().numpy())
    return (tot / max(n, 1)), np.concatenate(outs)

# %% [markdown]
# ## 7. Threshold-wise Grad-CAM and CAM-guided descriptors
# For the ordinal model, the target of threshold k is the cumulative log-probability
# s_k = sum_{j<=k} log sigmoid(l_j) = log P(y > k). One Grad-CAM map is produced per threshold.
# Each map is then used *as an input*: the feature map is pooled with the CAM as weights
# (lesion region) and with 1-CAM (background); both pooled vectors are passed through the model's
# own ordinal head, which gives fold-independent ordinal logits. Four shape statistics of every map
# are added. For the CE baseline a standard Grad-CAM of the predicted class is stored for comparison.

# %%
def gradcam_maps(A, targets):
    """A: B x C x h x w (requires grad); targets: list of B-vectors. Returns list of B x h x w (raw)."""
    maps = []
    for t in targets:
        g = torch.autograd.grad(t.sum(), A, retain_graph=True)[0]
        w = g.mean((2, 3), keepdim=True)
        maps.append(F.relu((w * A).sum(1)))
    return maps


def cam_stats(cam):
    """cam: B x h x w raw >= 0. Returns B x 4 [area, entropy, peak, radial centroid distance]."""
    B, h, w = cam.shape
    mx = cam.flatten(1).max(1)[0].clamp_min(1e-8)
    cn = cam / mx[:, None, None]
    area = (cn > cfg.cam_thr).float().flatten(1).mean(1)
    p = cam.flatten(1) / cam.flatten(1).sum(1, keepdim=True).clamp_min(1e-8)
    ent = -(p * (p + 1e-12).log()).sum(1) / math.log(h * w)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=cam.device), torch.linspace(-1, 1, w, device=cam.device), indexing="ij")
    cy, cx = (p.view(B, h, w) * yy).sum((1, 2)), (p.view(B, h, w) * xx).sum((1, 2))
    rad = (cy ** 2 + cx ** 2).sqrt()
    zero = cam.flatten(1).sum(1) < 1e-8
    ent[zero], rad[zero] = 1.0, 0.0
    return torch.stack([area, ent, torch.log1p(mx), rad], 1)


FEAT_GROUPS = {"P": [f"glob_logit_t{k}" for k in range(K - 1)],
               "R": [f"reg{t}_logit_t{k}" for t in range(K - 1) for k in range(K - 1)],
               "B": [f"bg{t}_logit_t{k}" for t in range(K - 1) for k in range(K - 1)],
               "S": [f"cam{t}_{s}" for t in range(K - 1) for s in ("area", "entropy", "peak", "radius")]}
FEAT_NAMES = sum(FEAT_GROUPS.values(), [])


def extract_ordinal(model, paths, labels, keep_maps=False):
    """Returns descriptor matrix (N x 52), CORN cumulative probabilities, optional CAM maps."""
    model.eval()
    feats, cums, maps = [], [], []
    for x, _ in make_loader(paths, labels, False):
        x = x.to(DEVICE)
        with torch.no_grad():
            A = model.backbone(x).float()
        A.requires_grad_(True)
        with torch.enable_grad():
            logits = model.head(A.mean((2, 3)))       # dropout is inactive in eval mode
            s = torch.cumsum(F.logsigmoid(logits), 1)  # s_k = log P(y > k)
            cams = gradcam_maps(A, [s[:, k] for k in range(K - 1)])
        with torch.no_grad():
            A, logits = A.detach(), logits.detach()
            reg, bg, st, norm = [], [], [], []
            for cam in cams:
                cn = cam / cam.flatten(1).max(1)[0].clamp_min(1e-8)[:, None, None]
                fr = (A * cn[:, None]).sum((2, 3)) / cn.sum((1, 2)).clamp_min(1e-6)[:, None]
                fb = (A * (1 - cn)[:, None]).sum((2, 3)) / (1 - cn).sum((1, 2)).clamp_min(1e-6)[:, None]
                reg.append(model.head(fr)); bg.append(model.head(fb)); st.append(cam_stats(cam)); norm.append(cn)
            feats.append(torch.cat([logits] + reg + bg + st, 1).cpu().numpy())
            cums.append(corn_cum(logits).cpu().numpy())
            if keep_maps:
                maps.append(torch.stack(norm, 1).cpu().numpy())
    return np.concatenate(feats), np.concatenate(cums), (np.concatenate(maps) if keep_maps else None)


def extract_ce(model, paths, labels):
    """Softmax probabilities and Grad-CAM of the predicted class for the CE baseline."""
    model.eval(); probs, maps = [], []
    for x, _ in make_loader(paths, labels, False):
        x = x.to(DEVICE)
        with torch.no_grad():
            A = model.backbone(x).float()
        A.requires_grad_(True)
        with torch.enable_grad():
            logits = model.head(A.mean((2, 3)))
            pc = logits.argmax(1)
            cam = gradcam_maps(A, [logits.gather(1, pc[:, None]).squeeze(1)])[0]
        probs.append(torch.softmax(logits.detach(), 1).cpu().numpy())
        maps.append((cam / cam.flatten(1).max(1)[0].clamp_min(1e-8)[:, None, None]).detach().cpu().numpy())
    return np.concatenate(probs), np.concatenate(maps)

# %% [markdown]
# ## 8. Faithfulness (deletion) test
# Remove (blur) the top-20% most relevant pixels of a map and measure how much the target score
# drops, compared with removing the same number of random pixels. A larger drop for the CAM
# than for random removal means the explanation points at regions the model really uses.

# %%
@torch.no_grad()
def deletion_test(model, paths, labels, maps, mode, max_n=400):
    model.eval(); rng = np.random.default_rng(cfg.seed)
    n = min(len(paths), max_n)
    ds = FundusDS(paths[:n], labels[:n], False)
    res = []
    for i in range(n):
        x = ds[i][0][None].to(DEVICE)
        blur = torch.from_numpy(cv2.GaussianBlur(ds[i][0].numpy().transpose(1, 2, 0), (0, 0), 8).transpose(2, 0, 1))[None].to(DEVICE)
        o, _ = model(x); o = o.float()
        n_t = 1 if mode == "ce" else K - 1
        for t in range(n_t):
            m = cv2.resize(maps[i, t] if maps.ndim == 4 else maps[i], (cfg.img_size, cfg.img_size), interpolation=cv2.INTER_LINEAR)
            kpx = int(cfg.deletion_frac * m.size)
            top = np.zeros(m.size, bool); top[np.argsort(m.ravel())[-kpx:]] = True
            rnd = np.zeros(m.size, bool); rnd[rng.choice(m.size, kpx, replace=False)] = True
            outs = []
            for mask in (top, rnd):
                mk = torch.from_numpy(mask.reshape(m.shape)).to(DEVICE)[None, None].float()
                o2, _ = model(x * (1 - mk) + blur * mk); outs.append(o2.float())
            if mode == "ce":
                c = int(o.argmax(1)); f = lambda z: torch.softmax(z, 1)[0, c].item()
            else:
                f = lambda z, t=t: corn_cum(z)[0, t].item()
            res.append({"img": i, "target": t, "base": f(o), "cam": f(outs[0]), "random": f(outs[1])})
    return pd.DataFrame(res)

# %% [markdown]
# ## 9. Run the K-fold cross-fitting for both CNNs

# %%
paths_te = dte["cpath"].values
oof = {"ce": np.zeros((len(dtr), K)), "corn": np.zeros((len(dtr), K - 1))}
te_prob = {"ce": [], "corn": []}
X_oof = np.zeros((len(dtr), len(FEAT_NAMES)))
X_te_folds, te_maps_corn, te_maps_ce = [], [], []
histories = []
deletion = []
t_all = time.time()

for fold in range(cfg.n_folds):
    tr_m, va_m = dtr["fold"] != fold, dtr["fold"] == fold
    trp, trY = dtr.loc[tr_m, "cpath"].values, dtr.loc[tr_m, "diagnosis"].values
    vap, vaY = dtr.loc[va_m, "cpath"].values, dtr.loc[va_m, "diagnosis"].values

    # nominal baseline
    m_ce, h = train_one("ce", trp, trY, vap, vaY, fold); histories += [dict(r, model="CE-CNN") for r in h]
    p_va, _ = extract_ce(m_ce, vap, vaY); oof["ce"][va_m.values] = p_va
    p_te, cam_te = extract_ce(m_ce, paths_te, y_te); te_prob["ce"].append(p_te); te_maps_ce.append(cam_te)
    if fold == 0:
        d = deletion_test(m_ce, paths_te, y_te, cam_te, "ce"); d["model"] = "CE Grad-CAM"; deletion.append(d)
    del m_ce; torch.cuda.empty_cache()

    # ordinal model + threshold-wise Grad-CAM descriptors
    m_or, h = train_one("corn", trp, trY, vap, vaY, fold); histories += [dict(r, model="CORN-CNN") for r in h]
    Xv, cv_, _ = extract_ordinal(m_or, vap, vaY); X_oof[va_m.values] = Xv; oof["corn"][va_m.values] = cv_
    Xt, ct, mt = extract_ordinal(m_or, paths_te, y_te, keep_maps=True)
    X_te_folds.append(Xt); te_prob["corn"].append(ct); te_maps_corn.append(mt)
    if fold == 0:
        d = deletion_test(m_or, paths_te, y_te, mt, "corn"); d["model"] = "Threshold-wise Grad-CAM"; deletion.append(d)
    del m_or; torch.cuda.empty_cache()
    print(f"fold {fold} finished, elapsed {(time.time()-t_all)/60:.1f} min")

hist = pd.DataFrame(histories); hist.to_csv(os.path.join(TAB, "cnn_training_history.csv"), index=False)
deletion = pd.concat(deletion); deletion.to_csv(os.path.join(TAB, "deletion_test_raw.csv"), index=False)
np.savez_compressed(os.path.join(OUT, "features.npz"), X_oof=X_oof, X_te=np.stack(X_te_folds), y_tr=y_tr, y_te=y_te,
                    oof_ce=oof["ce"], oof_corn=oof["corn"], te_ce=np.stack(te_prob["ce"]), te_corn=np.stack(te_prob["corn"]))
print("CNN stage finished in %.1f min" % ((time.time() - t_all) / 60))

# %% [markdown]
# ## 10. Stage 2: ordinal stacking ensemble on the CAM-guided descriptors
# Frank-Hall style cumulative decomposition: one binary model per threshold P(y > k).
# Three base learners (Logistic Regression, Random Forest = bagging, Gradient Boosting = boosting)
# are tuned with GridSearchCV (stratified 5-fold, QWK). Their out-of-fold threshold probabilities
# are combined by one logistic meta-learner per threshold. A cumulative minimum keeps the
# outputs rank-consistent: P(y>0) >= P(y>1) >= ... .

# %%
class OrdinalBinary(BaseEstimator, ClassifierMixin):
    """Cumulative (Frank & Hall) decomposition of a K-class ordinal problem."""

    def __init__(self, estimator=None, n_classes=5):
        self.estimator, self.n_classes = estimator, n_classes

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.arange(self.n_classes)
        self.models_ = [clone(self.estimator).fit(X, (y > k).astype(int)) for k in range(self.n_classes - 1)]
        return self

    def predict_cum(self, X):
        c = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        return np.minimum.accumulate(c, axis=1)

    def predict_proba(self, X):
        return cum_to_class(self.predict_cum(X))

    def predict(self, X):
        return cum_to_grade(self.predict_cum(X))


class OrdinalStacking(BaseEstimator, ClassifierMixin):
    """Stacks several OrdinalBinary base models with one logistic meta-learner per threshold."""

    def __init__(self, bases=None, n_classes=5, cv=5, random_state=42):
        self.bases, self.n_classes, self.cv, self.random_state = bases, n_classes, cv, random_state

    def _cum_oof(self, X, y):
        skf = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        Z = np.zeros((len(y), len(self.bases), self.n_classes - 1))
        for tr, va in skf.split(X, y):
            for b, (_, est) in enumerate(self.bases):
                Z[va, b] = clone(est).fit(X[tr], y[tr]).predict_cum(X[va])
        return Z

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.arange(self.n_classes)
        Z = self._cum_oof(X, y)
        self.meta_ = [LogisticRegression(C=1.0, max_iter=1000).fit(self._logit(Z[:, :, k]), (y > k).astype(int))
                      for k in range(self.n_classes - 1)]
        self.fitted_bases_ = [clone(est).fit(X, y) for _, est in self.bases]
        return self

    def predict_cum(self, X):
        Z = np.stack([b.predict_cum(X) for b in self.fitted_bases_], 1)
        c = np.column_stack([m.predict_proba(self._logit(Z[:, :, k]))[:, 1] for k, m in enumerate(self.meta_)])
        return np.minimum.accumulate(c, axis=1)

    def predict_proba(self, X):
        return cum_to_class(self.predict_cum(X))

    def predict(self, X):
        return cum_to_grade(self.predict_cum(X))


qwk_scorer = make_scorer(qwk)
inner_cv = StratifiedKFold(5, shuffle=True, random_state=cfg.seed)


def ord_pipe(est, pca=False):
    steps = [("scaler", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=0.95, random_state=cfg.seed)))
    steps.append(("clf", est))
    return OrdinalBinary(Pipeline(steps), K)


grids = {
    "Logistic Regression": (OrdinalBinary(Pipeline([("scaler", StandardScaler()), ("pca", "passthrough"),
                                                    ("clf", LogisticRegression(max_iter=2000))]), K),
                            {"estimator__pca": ["passthrough", PCA(n_components=0.95, random_state=cfg.seed)],
                             "estimator__clf__C": [0.01, 0.1, 1, 10]}),
    "Random Forest": (OrdinalBinary(Pipeline([("scaler", StandardScaler()),
                                              ("clf", RandomForestClassifier(random_state=cfg.seed, n_jobs=-1))]), K),
                      {"estimator__clf__n_estimators": [200, 400], "estimator__clf__max_depth": [None, 8],
                       "estimator__clf__min_samples_leaf": [1, 5]}),
    "Gradient Boosting": (OrdinalBinary(Pipeline([("scaler", StandardScaler()),
                                                  ("clf", GradientBoostingClassifier(random_state=cfg.seed))]), K),
                          {"estimator__clf__n_estimators": [100, 200], "estimator__clf__max_depth": [2, 3],
                           "estimator__clf__learning_rate": [0.05, 0.1]}),
}
if TEST_MODE:
    grids = {k: (e, {p: v[:1] for p, v in g.items()}) for k, (e, g) in grids.items()}


def tune(grids, X, y, tag):
    best, rows = {}, []
    for name, (est, grid) in grids.items():
        t = time.time()
        gs = GridSearchCV(est, grid, scoring=qwk_scorer, cv=inner_cv, n_jobs=1, refit=True).fit(X, y)
        best[name] = gs.best_estimator_
        bp = {k.split("__")[-1]: (("PCA(0.95)" if isinstance(v, PCA) else v)) for k, v in gs.best_params_.items()}
        space = {k.split("__")[-1]: [("PCA(0.95)" if isinstance(x, PCA) else x) for x in v] for k, v in grid.items()}
        rows.append({"Features": tag, "Model": name, "Search space": json.dumps(space), "Best params": json.dumps(bp),
                     "CV QWK mean": gs.best_score_, "CV QWK std": gs.cv_results_["std_test_score"][gs.best_index_],
                     "time_s": time.time() - t})
        print(f"[{tag}] {name}: best CV QWK {gs.best_score_:.4f} {bp}")
    return best, rows


# feature subsets used for the proposed model and the ablations
def cols(groups):
    return [FEAT_NAMES.index(c) for g in groups for c in FEAT_GROUPS[g]]


FULL = cols("PRBS")
Xtr_full = X_oof[:, FULL]
best_full, hp_rows = tune(grids, Xtr_full, y_tr, "P+R+B+S")


def predict_folds(model, cols_idx, how="cum"):
    """Average predictions over the K fold-specific test descriptor sets (cross-fitting)."""
    outs = []
    for Xt in X_te_folds:
        outs.append(model.predict_cum(Xt[:, cols_idx]) if how == "cum" else model.predict_proba(Xt[:, cols_idx]))
    return np.mean(outs, 0)


bases = [(n, best_full[n]) for n in ["Logistic Regression", "Random Forest", "Gradient Boosting"]]
proposed = OrdinalStacking(bases, K, cv=5, random_state=cfg.seed).fit(Xtr_full, y_tr)
meta_w = pd.DataFrame([{"Threshold": f"y>{k}", **{n: m.coef_[0][b] for b, (n, _) in enumerate(bases)},
                        "Intercept": m.intercept_[0]} for k, m in enumerate(proposed.meta_)])
meta_w.to_csv(os.path.join(TAB, "meta_learner_weights.csv"), index=False)
print(meta_w)

# %% [markdown]
# ## 11. Baselines and ablations
# * CE-CNN and CORN-CNN: average of the five fold networks on the test set.
# * Literature-style hybrid: frozen ImageNet EfficientNet-B0 deep features -> PCA -> nominal stacking
#   of LR / RF / GB (the common "deep features + classical ML + stacking" design).
# * Nominal stacking on our descriptors (removes the ordinal decomposition).
# * Ordinal stacking without region/background logits, without CAM statistics, global logits only.

# %%
results, preds = [], {}


def add(name, group, pred, cum=None, prob=None):
    ref = cum[:, 1] if cum is not None else (prob[:, 2:].sum(1) if prob is not None else None)
    r = {"Model": name, "Group": group, **metrics(y_te, pred, ref)}
    lo, hi = boot_ci(y_te, pred); r["QWK 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
    results.append(r); preds[name] = {"pred": pred, "cum": cum, "prob": prob}


ce_te = np.mean(te_prob["ce"], 0)
add("CE-CNN (EfficientNet-B0)", "CNN", ce_te.argmax(1), prob=ce_te)
corn_te = np.mean(te_prob["corn"], 0)
add("CORN-CNN (EfficientNet-B0)", "CNN", cum_to_grade(corn_te), cum=corn_te)

# --- literature-style hybrid on frozen ImageNet features
print("extracting frozen ImageNet features ...")
fz = timm.create_model(cfg.backbone, pretrained=cfg.pretrained, num_classes=0).to(DEVICE).eval()


@torch.no_grad()
def frozen_feats(paths):
    out = []
    for x, _ in make_loader(paths, np.zeros(len(paths), int), False):
        out.append(fz(x.to(DEVICE)).float().cpu().numpy())
    return np.concatenate(out)


F_tr, F_te = frozen_feats(dtr["cpath"].values), frozen_feats(paths_te)
del fz
nom_grids = {
    "Logistic Regression": (Pipeline([("s", StandardScaler()), ("pca", PCA(0.95, random_state=cfg.seed)),
                                      ("clf", LogisticRegression(max_iter=3000))]), {"clf__C": [0.01, 0.1, 1]}),
    "Random Forest": (Pipeline([("s", StandardScaler()), ("pca", PCA(0.95, random_state=cfg.seed)),
                                ("clf", RandomForestClassifier(400, random_state=cfg.seed, n_jobs=-1))]),
                      {"clf__max_depth": [None, 12]}),
    "Gradient Boosting": (Pipeline([("s", StandardScaler()), ("pca", PCA(0.95, random_state=cfg.seed)),
                                    ("clf", GradientBoostingClassifier(n_estimators=150, random_state=cfg.seed))]),
                          {"clf__max_depth": [2, 3]}),
}
if TEST_MODE:
    nom_grids = {k: (e, {p: v[:1] for p, v in g.items()}) for k, (e, g) in nom_grids.items()}
lit_best = {}
for n, (e, g) in nom_grids.items():
    gs = GridSearchCV(e, g, scoring=qwk_scorer, cv=inner_cv, n_jobs=1).fit(F_tr, y_tr)
    lit_best[n] = gs.best_estimator_
    hp_rows.append({"Features": "Frozen ImageNet (literature)", "Model": n, "Search space": json.dumps(g),
                    "Best params": json.dumps({k.split('__')[-1]: v for k, v in gs.best_params_.items()}),
                    "CV QWK mean": gs.best_score_, "CV QWK std": gs.cv_results_["std_test_score"][gs.best_index_], "time_s": 0})
lit_stack = StackingClassifier(list(lit_best.items()), final_estimator=LogisticRegression(max_iter=2000),
                               cv=inner_cv, stack_method="predict_proba").fit(F_tr, y_tr)
p = lit_stack.predict_proba(F_te)
add("Deep features + nominal stacking [lit.]", "Hybrid (literature)", p.argmax(1), prob=p)
for n, m in lit_best.items():
    pp = m.predict_proba(F_te); add(f"Deep features + {n} [lit.]", "Hybrid (literature)", pp.argmax(1), prob=pp)

# --- individual tuned base learners on our descriptors
for n, m in best_full.items():
    c = predict_folds(m, FULL); add(f"Ordinal {n} (ours, single)", "Proposed descriptors", cum_to_grade(c), cum=c)

# --- proposed model
c = predict_folds(proposed, FULL)
add("Proposed: CAM-guided ordinal stacking", "Proposed", cum_to_grade(c), cum=c)

# --- ablations
nom = StackingClassifier([(n, m.estimator) for n, m in best_full.items()],
                         final_estimator=LogisticRegression(max_iter=2000), cv=inner_cv,
                         stack_method="predict_proba").fit(Xtr_full, y_tr)
pp = predict_folds(nom, FULL, how="proba")
add("Ablation: nominal stacking (no ordinal decomposition)", "Ablation", pp.argmax(1), prob=pp)
for tag, grp in [("Ablation: without CAM statistics (P+R+B)", "PRB"),
                 ("Ablation: without background logits (P+R+S)", "PRS"),
                 ("Ablation: without any CAM feature (P only)", "P")]:
    ci = cols(grp)
    st = OrdinalStacking([(n, clone(m)) for n, m in best_full.items()], K, 5, cfg.seed).fit(X_oof[:, ci], y_tr)
    c = predict_folds(st, ci); add(tag, "Ablation", cum_to_grade(c), cum=c)

res = pd.DataFrame(results)
res.to_csv(os.path.join(TAB, "main_results.csv"), index=False)
pd.DataFrame(hp_rows).to_csv(os.path.join(TAB, "hyperparameters.csv"), index=False)
print(res.round(4).to_string())

# %% [markdown]
# ## 12. Cross-validation scores of the base learners, per-class report, statistics

# %%
cv_rows = []
for n, m in best_full.items():
    for name_x, Xc in [("CAM-guided descriptors", Xtr_full), ("Frozen ImageNet features", F_tr)]:
        est = m if name_x.startswith("CAM") else lit_best[n]
        sc = []
        for tr, va in inner_cv.split(Xc, y_tr):
            e = clone(est).fit(Xc[tr], y_tr[tr]); sc.append(qwk(y_tr[va], e.predict(Xc[va])))
        cv_rows.append({"Model": n, "Features": name_x, "mean": np.mean(sc), "std": np.std(sc), "folds": sc})
# out-of-fold CNN scores on the training part (the honest CV estimate of the CNNs)
cv_rows.append({"Model": "CE-CNN", "Features": "image", "mean": np.mean([qwk(y_tr[dtr.fold == f], oof['ce'][dtr.fold == f].argmax(1)) for f in range(cfg.n_folds)]),
                "std": np.std([qwk(y_tr[dtr.fold == f], oof['ce'][dtr.fold == f].argmax(1)) for f in range(cfg.n_folds)]), "folds": []})
cv_rows.append({"Model": "CORN-CNN", "Features": "image", "mean": np.mean([qwk(y_tr[dtr.fold == f], cum_to_grade(oof['corn'][dtr.fold == f])) for f in range(cfg.n_folds)]),
                "std": np.std([qwk(y_tr[dtr.fold == f], cum_to_grade(oof['corn'][dtr.fold == f])) for f in range(cfg.n_folds)]), "folds": []})
cvdf = pd.DataFrame(cv_rows); cvdf.to_csv(os.path.join(TAB, "cv_scores.csv"), index=False)

fig, ax = plt.subplots(figsize=(7, 3.4))
sub = cvdf[cvdf.Features != "image"]
xs = np.arange(3); wdt = 0.36
for i, fx in enumerate(["Frozen ImageNet features", "CAM-guided descriptors"]):
    s = sub[sub.Features == fx]
    b = ax.bar(xs + (i - 0.5) * wdt, s["mean"], wdt, yerr=s["std"], capsize=3, label=fx, color=["#B0B0B0", "#4C72B0"][i])
    for bb, v in zip(b, s["mean"]):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels(list(best_full.keys())); ax.set_ylabel("5-fold CV QWK")
ax.set_ylim(0, 1.05); ax.legend(loc="lower right", fontsize=8); ax.set_title("Cross-validation QWK of the base learners")
savefig("cv_base_learners")

PROP = "Proposed: CAM-guided ordinal stacking"
pr, rc, f1, sup = precision_recall_fscore_support(y_te, preds[PROP]["pred"], labels=range(K), zero_division=0)
pcr = pd.DataFrame({"Grade": GRADE_NAMES, "Precision": pr, "Recall": rc, "F1-Score": f1, "Support": sup})
w = sup / sup.sum()
pcr.loc[len(pcr)] = ["Weighted Avg", (pr * w).sum(), (rc * w).sum(), (f1 * w).sum(), sup.sum()]
pcr.to_csv(os.path.join(TAB, "per_class_proposed.csv"), index=False)

pr2, rc2, f12, _ = precision_recall_fscore_support(y_te, preds["CORN-CNN (EfficientNet-B0)"]["pred"], labels=range(K), zero_division=0)
pd.DataFrame({"Grade": GRADE_NAMES, "Precision": pr2, "Recall": rc2, "F1-Score": f12, "Support": sup}).to_csv(
    os.path.join(TAB, "per_class_corn.csv"), index=False)

# paired bootstrap: proposed vs every other model (difference in QWK)
rng = np.random.default_rng(1)
bs = [rng.integers(0, len(y_te), len(y_te)) for _ in range(cfg.n_boot)]
pv = []
for n in preds:
    if n == PROP: continue
    d = np.array([qwk(y_te[i], preds[PROP]["pred"][i]) - qwk(y_te[i], preds[n]["pred"][i]) for i in bs])
    pv.append({"Compared with": n, "Mean dQWK": d.mean(), "CI low": np.percentile(d, 2.5), "CI high": np.percentile(d, 97.5),
               "P(dQWK<=0)": (d <= 0).mean()})
pd.DataFrame(pv).to_csv(os.path.join(TAB, "paired_bootstrap.csv"), index=False)

# %% [markdown]
# ## 13. Figures: confusion matrices, ROC, learning curves

# %%
def plot_cm(y, p, title, name):
    cm = confusion_matrix(y, p, labels=range(K))
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xticks(range(K)); ax.set_yticks(range(K)); ax.set_xticklabels(GRADE_NAMES, rotation=30, fontsize=8)
    ax.set_yticklabels(GRADE_NAMES, fontsize=8); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title, fontsize=10)
    savefig(name); return cm


cm_prop = plot_cm(y_te, preds[PROP]["pred"], "Proposed model", "cm_proposed")
cm_corn = plot_cm(y_te, preds["CORN-CNN (EfficientNet-B0)"]["pred"], "CORN-CNN", "cm_corn")
cm_ce = plot_cm(y_te, preds["CE-CNN (EfficientNet-B0)"]["pred"], "CE-CNN", "cm_ce")
pd.DataFrame(cm_prop, index=GRADE_NAMES, columns=GRADE_NAMES).to_csv(os.path.join(TAB, "cm_proposed.csv"))

# ROC for each ordinal threshold (proposed) + referable DR comparison
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for k in range(K - 1):
    c = preds[PROP]["cum"][:, k]; fpr, tpr, _ = roc_curve(y_te > k, c)
    axes[0].plot(fpr, tpr, label=f"y > {k} (AUC = {roc_auc_score(y_te > k, c):.3f})")
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8); axes[0].set_title("Proposed model: ROC per ordinal threshold")
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate"); axes[0].legend(fontsize=8)
roc_rows = []
for n in ["CE-CNN (EfficientNet-B0)", "CORN-CNN (EfficientNet-B0)", "Deep features + nominal stacking [lit.]", PROP]:
    d = preds[n]; s = d["cum"][:, 1] if d["cum"] is not None else d["prob"][:, 2:].sum(1)
    fpr, tpr, _ = roc_curve(y_te >= 2, s); auc = roc_auc_score(y_te >= 2, s)
    axes[1].plot(fpr, tpr, label=f"{n.split(' [')[0].split(' (')[0]} (AUC = {auc:.3f})"); roc_rows.append({"Model": n, "AUC_referable": auc})
axes[1].plot([0, 1], [0, 1], "k--", lw=0.8); axes[1].set_title("Referable DR (grade >= 2)")
axes[1].set_xlabel("False Positive Rate"); axes[1].legend(fontsize=7)
savefig("roc_curves")
thr_auc = pd.DataFrame([{"Threshold": f"y>{k}", **{n: roc_auc_score(y_te > k, preds[n]["cum"][:, k])
                                                    for n in [PROP, "CORN-CNN (EfficientNet-B0)"]}} for k in range(K - 1)])
thr_auc.to_csv(os.path.join(TAB, "threshold_auc.csv"), index=False)

# CNN learning curves (mean +- std over folds)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for mdl, col in [("CE-CNN", "#C44E52"), ("CORN-CNN", "#4C72B0")]:
    h = hist[hist.model == mdl].groupby("epoch")
    for metric, ax in [("loss", axes[0]), ("qwk", axes[1])]:
        for part, ls in [("train", "-"), ("val", "--")]:
            mu, sd = h[f"{part}_{metric}"].mean(), h[f"{part}_{metric}"].std().fillna(0)
            ax.plot(mu.index, mu, ls, color=col, label=f"{mdl} {part}")
            ax.fill_between(mu.index, mu - sd, mu + sd, color=col, alpha=0.12)
axes[0].set_title("Loss (mean over folds)"); axes[1].set_title("QWK (mean over folds)")
for a in axes: a.set_xlabel("Epoch"); a.legend(fontsize=7)
savefig("cnn_learning_curves")

if cfg.run_learning_curve:
    st_lc = OrdinalStacking([(n, clone(m)) for n, m in best_full.items()], K, 3, cfg.seed)
    sizes, trs, vas = learning_curve(st_lc, Xtr_full, y_tr, train_sizes=np.linspace(0.2, 1.0, 5),
                                     cv=StratifiedKFold(5, shuffle=True, random_state=cfg.seed), scoring=qwk_scorer, n_jobs=1)
    lc = pd.DataFrame({"n": sizes, "train_mean": trs.mean(1), "train_std": trs.std(1), "val_mean": vas.mean(1), "val_std": vas.std(1)})
    lc.to_csv(os.path.join(TAB, "stacking_learning_curve.csv"), index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for part, col in [("train", "#C44E52"), ("val", "#4C72B0")]:
        ax.plot(lc.n, lc[f"{part}_mean"], "o-", color=col, label="Training score" if part == "train" else "Cross-validation score")
        ax.fill_between(lc.n, lc[f"{part}_mean"] - lc[f"{part}_std"], lc[f"{part}_mean"] + lc[f"{part}_std"], color=col, alpha=0.15)
    ax.set_xlabel("Training examples"); ax.set_ylabel("QWK"); ax.set_title("Learning curve of the ordinal stacking stage"); ax.legend()
    savefig("stacking_learning_curve")

# %% [markdown]
# ## 14. Explainability analysis
# * qualitative panels (image, CE Grad-CAM, four threshold-wise maps)
# * how the activated area of each threshold map changes with the true grade (Spearman rho)
# * deletion test summary
# * permutation importance of the descriptor groups in the proposed stacker

# %%
M_corn = np.mean(te_maps_corn, 0)      # N x 4 x h x w (average of the fold networks)
M_ce = np.mean(te_maps_ce, 0)          # N x h x w


def overlay(img, cam):
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]))
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[..., ::-1]
    return np.uint8(0.55 * img + 0.45 * heat)


pick = []
for g in range(K):
    ids = np.where((y_te == g) & (preds[PROP]["pred"] == g))[0]
    if len(ids) == 0: ids = np.where(y_te == g)[0]
    if len(ids): pick.append(ids[0])
fig, axes = plt.subplots(len(pick), 6, figsize=(13, 2.3 * len(pick)))
axes = np.atleast_2d(axes)
for r, i in enumerate(pick):
    img = cv2.cvtColor(cv2.imread(paths_te[i]), cv2.COLOR_BGR2RGB)
    panels = [img, overlay(img, M_ce[i])] + [overlay(img, M_corn[i, k]) for k in range(K - 1)]
    titles = [f"Grade {y_te[i]} ({GRADE_NAMES[y_te[i]]})", "CE Grad-CAM"] + [f"Threshold y>{k}" for k in range(K - 1)]
    for c in range(6):
        axes[r, c].imshow(panels[c]); axes[r, c].axis("off")
        if r == 0 and c > 0:
            axes[r, c].set_title(titles[c], fontsize=9)
    axes[r, 0].set_title(titles[0], fontsize=9)
savefig("gradcam_threshold_panels")

st_idx = {t: FEAT_NAMES.index(f"cam{t}_area") for t in range(K - 1)}
Xte_mean = np.mean(X_te_folds, 0)
area_rows = []
for t in range(K - 1):
    a = Xte_mean[:, st_idx[t]]
    rho, pval = spearmanr(y_te, a)
    area_rows.append({"Map": f"y>{t}", "Spearman rho (grade vs area)": rho, "p-value": pval,
                      **{f"mean area grade {g}": a[y_te == g].mean() for g in range(K)}})
area_df = pd.DataFrame(area_rows); area_df.to_csv(os.path.join(TAB, "cam_area_vs_grade.csv"), index=False)
fig, ax = plt.subplots(figsize=(5.8, 3.4))
for t in range(K - 1):
    ax.plot(range(K), [Xte_mean[y_te == g, st_idx[t]].mean() for g in range(K)], "o-", label=f"map y>{t}")
ax.set_xticks(range(K)); ax.set_xticklabels(GRADE_NAMES); ax.set_ylabel("Activated area (CAM > 0.5)")
ax.set_title("Threshold-wise CAM area by true grade"); ax.legend(fontsize=8)
savefig("cam_area_by_grade")

dsum = deletion.assign(drop_cam=lambda d: d.base - d.cam, drop_rand=lambda d: d.base - d.random)
del_rows = []
for (mdl, t), g in dsum.groupby(["model", "target"]):
    try:
        p_w = wilcoxon(g.drop_cam, g.drop_rand, alternative="greater").pvalue
    except ValueError:
        p_w = np.nan
    del_rows.append({"Explanation": mdl, "Target": ("pred. class" if mdl.startswith("CE") else f"y>{t}"),
                     "Score drop (CAM)": g.drop_cam.mean(), "Score drop (random)": g.drop_rand.mean(),
                     "Difference": g.drop_cam.mean() - g.drop_rand.mean(),
                     "Ratio": (g.drop_cam.mean() / g.drop_rand.mean()) if g.drop_rand.mean() > 1e-6 else np.nan,
                     "Wilcoxon p": p_w, "n": len(g)})
del_df = pd.DataFrame(del_rows); del_df.to_csv(os.path.join(TAB, "deletion_test_summary.csv"), index=False)
print(del_df.round(4))

# permutation importance by group (averaged over fold descriptor sets)
grp_names = {"P": "Global ordinal logits", "R": "CAM-region logits", "B": "Background logits", "S": "CAM statistics"}
rng = np.random.default_rng(cfg.seed)
base_q = qwk(y_te, cum_to_grade(predict_folds(proposed, FULL)))
imp_rows = []
for g in "PRBS":
    gi = [FULL.index(c) for c in cols(g)]
    drops = []
    for rep in range(10 if not TEST_MODE else 2):
        perm = rng.permutation(len(y_te)); outs = []
        for Xt in X_te_folds:
            Xp = Xt[:, FULL].copy(); Xp[:, gi] = Xp[perm][:, gi]; outs.append(proposed.predict_cum(Xp))
        drops.append(base_q - qwk(y_te, cum_to_grade(np.mean(outs, 0))))
    imp_rows.append({"Group": grp_names[g], "n_features": len(gi), "QWK drop mean": np.mean(drops), "QWK drop std": np.std(drops)})
imp = pd.DataFrame(imp_rows); imp.to_csv(os.path.join(TAB, "group_permutation_importance.csv"), index=False)
fig, ax = plt.subplots(figsize=(5.8, 3))
ax.barh(imp.Group, imp["QWK drop mean"], xerr=imp["QWK drop std"], color="#4C72B0", capsize=3)
ax.set_xlabel("Decrease in test QWK when the group is permuted"); ax.set_title("Permutation importance of descriptor groups")
savefig("group_importance")

# PCA explained variance on the descriptors (data geometry figure)
pca_full = PCA().fit(StandardScaler().fit_transform(Xtr_full))
ev = np.cumsum(pca_full.explained_variance_ratio_)
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.plot(range(1, len(ev) + 1), ev, "o-", ms=3); ax.axhline(0.95, color="r", ls="--", lw=0.8)
ax.set_xlabel("Number of principal components"); ax.set_ylabel("Cumulative explained variance")
ax.set_title("PCA of the standardised CAM-guided descriptors")
savefig("pca_variance")
n95 = int(np.searchsorted(ev, 0.95) + 1)

# feature correlation heatmap (descriptor geometry)
corr = pd.DataFrame(Xtr_full, columns=[FEAT_NAMES[i] for i in FULL]).corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1); ax.grid(False)
bounds = np.cumsum([len(FEAT_GROUPS[g]) for g in "PRBS"])[:-1] - 0.5
for b in bounds: ax.axhline(b, color="k", lw=0.6); ax.axvline(b, color="k", lw=0.6)
centers = np.concatenate([[0], bounds + 0.5]) + np.array([len(FEAT_GROUPS[g]) for g in "PRBS"]) / 2 - 0.5
ax.set_xticks(centers); ax.set_xticklabels(["P", "R", "B", "S"]); ax.set_yticks(centers); ax.set_yticklabels(["P", "R", "B", "S"])
plt.colorbar(im, fraction=0.046); ax.set_title("Correlation of the 52 descriptors")
savefig("descriptor_correlation")

# %% [markdown]
# ## 15. Export LaTeX macros and table rows for the paper, zip everything

# %%
def fmt(v, d=4):
    return f"{v:.{d}f}"


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace(">", r"$>$").replace("#", r"\#")


macros = {}
short = {"CE-CNN (EfficientNet-B0)": "CE", "CORN-CNN (EfficientNet-B0)": "CORN", PROP: "Prop",
         "Deep features + nominal stacking [lit.]": "Lit"}
for _, r in res.iterrows():
    if r.Model in short:
        for m in ["Accuracy", "QWK", "Macro-F1", "MAE", "AUC(ref)"]:
            if not pd.isna(r.get(m, np.nan)):
                macros[f"res{short[r.Model]}{m.replace('-', '').replace('(ref)', 'ref').replace('1', 'one')}"] = fmt(r[m])
        macros[f"res{short[r.Model]}CI"] = r["QWK 95% CI"]
macros.update({"nTotal": str(len(df)), "nTrain": str(len(dtr)), "nTest": str(len(dte)), "nPCAninetyfive": str(n95),
               "imgSize": str(cfg.img_size), "nEpochs": str(cfg.epochs), "nFolds": str(cfg.n_folds),
               "cvCORN": fmt(cvdf[cvdf.Model == "CORN-CNN"]["mean"].iloc[0]), "cvCE": fmt(cvdf[cvdf.Model == "CE-CNN"]["mean"].iloc[0])})
with open(os.path.join(OUT, "macros.tex"), "w") as f:
    for k, v in macros.items():
        f.write(f"\\renewcommand{{\\{k}}}{{{v}}}\n")

with open(os.path.join(TAB, "rows_main.tex"), "w") as f:
    for _, r in res.iterrows():
        f.write(f"{tex_escape(r.Model)} & {fmt(r.Accuracy)} & {fmt(r.QWK)} & {fmt(r['Macro-F1'])} & {fmt(r.MAE)} & "
                f"{fmt(r['AUC(ref)']) if not pd.isna(r['AUC(ref)']) else '--'} & {r['QWK 95% CI']} \\\\\n")
with open(os.path.join(TAB, "rows_perclass.tex"), "w") as f:
    for _, r in pcr.iterrows():
        f.write(f"{r.Grade} & {fmt(r.Precision)} & {fmt(r.Recall)} & {fmt(r['F1-Score'])} & {int(r.Support)} \\\\\n")
with open(os.path.join(TAB, "rows_hyper.tex"), "w") as f:
    for _, r in pd.DataFrame(hp_rows).iterrows():
        bp = ", ".join(f"{k}={v}" for k, v in json.loads(r["Best params"]).items())
        f.write(f"{tex_escape(r.Features)} & {r.Model} & {tex_escape(bp)} & {fmt(r['CV QWK mean'])} $\\pm$ {fmt(r['CV QWK std'])} \\\\\n")
with open(os.path.join(TAB, "rows_cm.tex"), "w") as f:
    for i in range(K):
        f.write(f"{GRADE_NAMES[i]} & " + " & ".join(str(v) for v in cm_prop[i]) + f" & {cm_prop[i].sum()} \\\\\n")
with open(os.path.join(TAB, "rows_deletion.tex"), "w") as f:
    for _, r in del_df.iterrows():
        ratio = "N/A" if pd.isna(r.Ratio) else f"{r.Ratio:.2f}"
        f.write(f"{r.Explanation} & {tex_escape(r.Target)} & {fmt(r['Score drop (CAM)'])} & {fmt(r['Score drop (random)'])} & "
                f"{fmt(r.Difference)} & {ratio} & {r['Wilcoxon p']:.2e} \\\\\n")
with open(os.path.join(TAB, "rows_area.tex"), "w") as f:
    for _, r in area_df.iterrows():
        f.write(f"{tex_escape(r.Map)} & " + " & ".join(fmt(r[f'mean area grade {g}'], 3) for g in range(K)) +
                f" & {r['Spearman rho (grade vs area)']:.3f} \\\\\n")
with open(os.path.join(TAB, "rows_meta.tex"), "w") as f:
    for _, r in meta_w.iterrows():
        f.write(f"{tex_escape(r.Threshold)} & {fmt(r['Logistic Regression'],3)} & {fmt(r['Random Forest'],3)} & "
                f"{fmt(r['Gradient Boosting'],3)} & {fmt(r.Intercept,3)} \\\\\n")
with open(os.path.join(TAB, "rows_importance.tex"), "w") as f:
    for _, r in imp.iterrows():
        f.write(f"{r.Group} & {r.n_features} & {fmt(r['QWK drop mean'])} $\\pm$ {fmt(r['QWK drop std'])} \\\\\n")
with open(os.path.join(TAB, "rows_cv.tex"), "w") as f:
    for _, r in cvdf.iterrows():
        f.write(f"{r.Model} & {r.Features} & {fmt(r['mean'])} $\\pm$ {fmt(r['std'])} \\\\\n")
with open(os.path.join(TAB, "rows_dist.tex"), "w") as f:
    for _, r in dist.iterrows():
        f.write(f"{r['Grade']} & {r['Name']} & {r['All']} & {r['Share(%)']:.2f} & {r['Train+CV']} & {r['Test']} \\\\\n")

summary = {"config": asdict(cfg), "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
           "minutes_total": (time.time() - t_all) / 60, "results": res.to_dict(orient="records"),
           "macros": macros, "test_mode": TEST_MODE}
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)

import shutil
shutil.make_archive(os.path.join(cfg.work_dir, "results"), "zip", OUT)
print("DONE. Download:", os.path.join(cfg.work_dir, "results.zip"))
print(res[["Model", "Accuracy", "QWK", "Macro-F1", "MAE", "AUC(ref)"]].round(4).to_string())
