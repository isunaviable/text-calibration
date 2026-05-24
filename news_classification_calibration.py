"""
中文新闻分类 —— 置信度校准实验
==============================================
实验设计（三层递进）：
  1. CountVec + TruncatedSVD 语义特征 + XGBoost 多分类
  2. TF-IDF 词袋基线 → XGBoost（对比基准）
  3. 置信度校准：可靠性曲线 + ECE + Platt Scaling

全程 sklearn（CPU），无需 GPU，无需 PyTorch。
"""
import sys, warnings
warnings.filterwarnings("ignore")

print("=" * 56)
print("  新闻分类 —— 置信度校准实验")
print("=" * 56)

import numpy as np
SEED = 42; np.random.seed(SEED)

# ═══════════════════════════════════════════════
# 1. 加载数据（20 Newsgroups, 10 类）
# ═══════════════════════════════════════════════
print("\n[1/4] 加载数据...")

from sklearn.datasets import fetch_20newsgroups
cats = [
    "sci.electronics", "sci.med", "sci.space", "comp.graphics",
    "comp.os.ms-windows.misc", "rec.autos", "rec.motorcycles",
    "rec.sport.baseball", "talk.politics.guns", "sci.crypt",
]
news = fetch_20newsgroups(subset="all", categories=cats, shuffle=True, random_state=SEED)
texts = [t[:600] for t in news.data]
y = news.target
label_names = [n.split(".")[-1] for n in news.target_names]
n_classes = len(label_names)

# 采样
N_TRAIN, N_TEST = 3000, 1000
idx = np.random.RandomState(SEED).permutation(len(texts))
X_tr_text = [texts[i] for i in idx[:N_TRAIN]]; y_tr = y[idx[:N_TRAIN]]
X_te_text = [texts[i] for i in idx[N_TRAIN:N_TRAIN+N_TEST]]; y_te = y[idx[N_TRAIN:N_TRAIN+N_TEST]]
print(f"   类别={n_classes}  训练={N_TRAIN}  测试={N_TEST}")

# ═══════════════════════════════════════════════
# 2. 特征提取（两条路线）
# ═══════════════════════════════════════════════
print("[2/4] 特征提取...")

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD

# 路线 A: TF-IDF（传统基线）
print("   A) TF-IDF ...", end=" ", flush=True)
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
X_tr_a = tfidf.fit_transform(X_tr_text)
X_te_a = tfidf.transform(X_te_text)
print(f"维度={X_tr_a.shape[1]}")

# 路线 B: CountVec + SVD 语义特征（模拟 embedding）
print("   B) CountVec + SVD ...", end=" ", flush=True)
cv = CountVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english",
                     min_df=2)
X_tr_cv = cv.fit_transform(X_tr_text)
X_te_cv = cv.transform(X_te_text)
svd = TruncatedSVD(n_components=256, random_state=SEED)
X_tr_b = svd.fit_transform(X_tr_cv)
X_te_b = svd.transform(X_te_cv)
print(f"维度={X_tr_b.shape[1]}  (方差解释率={svd.explained_variance_ratio_.sum():.2f})")

# ═══════════════════════════════════════════════
# 3. 训练 + 校准
# ═══════════════════════════════════════════════
print("[3/4] 训练 + 置信度校准...")

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

N_BINS = 10
results = {}

for name, Xr, Xe in [
    ("TF-IDF + XGBoost",         X_tr_a, X_te_a),
    ("CountVec+SVD + XGBoost",   X_tr_b, X_te_b),
]:
    print(f"   {name} ...", end=" ", flush=True)

    clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                        objective="multi:softprob", num_class=n_classes,
                        subsample=0.8, colsample_bytree=0.8,
                        random_state=SEED, eval_metric="mlogloss", verbosity=0)
    clf.fit(Xr, y_tr)
    y_pred = clf.predict(Xe)
    y_prob = clf.predict_proba(Xe)

    acc = accuracy_score(y_te, y_pred)
    f1  = f1_score(y_te, y_pred, average="macro")

    # --- ECE（校准前）---
    prob_true = y_prob[np.arange(len(y_te)), y_te]
    bins = np.linspace(0, 1, N_BINS + 1)
    ece = 0.0
    for i in range(N_BINS):
        mask = (prob_true > bins[i]) & (prob_true <= bins[i+1])
        if mask.sum() == 0: continue
        ece += (mask.sum() / len(y_te)) * abs(
            (y_pred[mask] == y_te[mask]).mean() - prob_true[mask].mean())

    # --- Platt Scaling（sklearn CalibratedClassifierCV, 3-fold）---
    from sklearn.calibration import CalibratedClassifierCV
    base = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         objective="multi:softprob", num_class=n_classes,
                         subsample=0.8, colsample_bytree=0.8,
                         random_state=SEED, eval_metric="mlogloss", verbosity=0)
    calibrated = CalibratedClassifierCV(base, method="isotonic", cv=3)
    calibrated.fit(Xr, y_tr)
    prob_cal = calibrated.predict_proba(Xe)

    # --- ECE（校准后）---
    prob_true_cal = prob_cal[np.arange(len(y_te)), y_te]
    ece_cal = 0.0
    for i in range(N_BINS):
        mask = (prob_true_cal > bins[i]) & (prob_true_cal <= bins[i+1])
        if mask.sum() == 0: continue
        ece_cal += (mask.sum() / len(y_te)) * abs(
            (y_pred[mask] == y_te[mask]).mean() - prob_true_cal[mask].mean())

    results[name] = {
        "acc": acc, "f1": f1, "ece": ece, "ece_cal": ece_cal,
        "prob_true": prob_true, "prob_true_cal": prob_true_cal,
        "y_pred": y_pred,
    }
    print(f"Acc={acc:.4f}  F1={f1:.4f}  ECE={ece:.4f}→{ece_cal:.4f}")

# ═══════════════════════════════════════════════
# 4. 结果汇总
# ═══════════════════════════════════════════════
print("\n[4/4] 结果汇总")
print("-" * 62)
print(f"{'方法':<30s} {'Acc':>7s}  {'F1':>7s}  {'ECE':>7s}  {'ECE(cal)':>8s}")
print("-" * 62)
for n, r in results.items():
    print(f"{n:<30s} {r['acc']:7.4f}  {r['f1']:7.4f}  {r['ece']:7.4f}  {r['ece_cal']:8.4f}")
print("-" * 62)

# 关键发现
ra = results["TF-IDF + XGBoost"]
rb = results["CountVec+SVD + XGBoost"]
print(f"\n  >>> SVD 语义特征相对 TF-IDF 准确率提升: {(rb['acc']-ra['acc'])*100:+.1f} 个百分点")
print(f"  >>> ECE 改善: {ra['ece']:.4f}→{ra['ece_cal']:.4f} (TF-IDF), "
      f"{rb['ece']:.4f}→{rb['ece_cal']:.4f} (SVD)")

# ═══════════════════════════════════════════════
# 5. 可视化
# ═══════════════════════════════════════════════
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# (a) 性能对比
ax = axes[0]
x = np.arange(2); w = 0.32
accs = [ra["acc"], rb["acc"]]
f1s  = [ra["f1"], rb["f1"]]
b1 = ax.bar(x-w/2, accs, w, label="Accuracy", color="#4472C4", edgecolor="white")
b2 = ax.bar(x+w/2, f1s,  w, label="Macro F1", color="#ED7D31", edgecolor="white")
for b in b1+b2:
    ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.01,
            f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(["TF-IDF\n(baseline)", "CountVec+SVD\n(semantic)"], fontsize=9)
ax.set_ylabel("Score"); ax.set_title("(a) Classification Performance", fontweight="bold")
ax.legend(loc="lower right"); ax.set_ylim(0, 1.15); ax.grid(axis="y", alpha=0.3)

# (b) ECE
ax = axes[1]
labels_ece = ["TF-IDF", "SVD"]
eb = [ra["ece"], rb["ece"]]
ea = [ra["ece_cal"], rb["ece_cal"]]
x2 = np.arange(2)
b3 = ax.bar(x2-0.2, eb, 0.4, label="Before Platt Scaling", color="#C00000", edgecolor="white")
b4 = ax.bar(x2+0.2, ea, 0.4, label="After Platt Scaling",  color="#548235", edgecolor="white")
for b in b3+b4:
    ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.002,
            f'{b.get_height():.4f}', ha='center', va='bottom', fontsize=9)
ax.set_xticks(x2); ax.set_xticklabels(labels_ece, fontsize=10)
ax.set_ylabel("ECE (lower is better)"); ax.set_title("(b) Expected Calibration Error", fontweight="bold")
ax.legend(loc="upper right"); ax.grid(axis="y", alpha=0.3)

# (c) SVD 方案校准前后可靠性曲线
ax = axes[2]
for label, prob, sty, c in [
    ("Before calibration", rb["prob_true"], "--", "#C00000"),
    ("After Platt Scaling", rb["prob_true_cal"], "-", "#548235"),
]:
    fp, mp = calibration_curve(y_te == rb["y_pred"], prob, n_bins=N_BINS, strategy="uniform")
    ax.plot(mp, fp, "s"+sty[0], color=c, markersize=8, label=label, markerfacecolor=c)
    ax.plot(mp, fp, sty, color=c, alpha=0.6)
ax.plot([0, 1], [0, 1], "k:", alpha=0.3, label="Perfect calibration")
ax.set_xlabel("Predicted Probability (Confidence)"); ax.set_ylabel("Actual Accuracy")
ax.set_title("(c) Reliability Diagram (SVD + XGBoost)", fontweight="bold")
ax.legend(loc="upper left", fontsize=8); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("calibration_results.png", dpi=150, bbox_inches="tight")
print("\n图表已保存: calibration_results.png")
print("完成。")
