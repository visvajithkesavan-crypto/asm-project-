"""
MATH F432 Assignment - Topic 9
Hotelling T^2, Mahalanobis D^2 and Discriminant Analysis
Dataset: UCI Taiwanese Bankruptcy Prediction (ID 572), 6,819 firms, 1999-2009

Run:  python topic9_discriminant.py data/taiwan_bankruptcy.csv
Writes text outputs to out/t9_*.txt and figures to out/t9_*.png
"""
import sys, os, json
import numpy as np
import pandas as pd
import scipy.stats as st
import pingouin as pg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.multivariate.manova import MANOVA
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import confusion_matrix

SEED = 42
OUT = "out"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
results = {}


def save(name, text):
    with open(f"{OUT}/t9_{name}.txt", "w") as f:
        f.write(text.rstrip() + "\n")
    print(f"\n===== {name} =====\n{text}")


# ---------------------------------------------------------------- data
path = sys.argv[1] if len(sys.argv) > 1 else "data/taiwan_bankruptcy.csv"
raw = pd.read_csv(path)
raw.columns = [c.strip() for c in raw.columns]

VARS = {
    "ROA(A) before interest and % after tax": "ROA",
    "Debt ratio %": "DebtRatio",
    "Working Capital to Total Assets": "WC_TA",
    "Retained Earnings to Total Assets": "RE_TA",
    "Total Asset Turnover": "AssetTurn",
    "Cash/Total Assets": "Cash_TA",
}
df = raw[["Bankrupt?"] + list(VARS)].rename(columns=VARS).rename(columns={"Bankrupt?": "Bankrupt"})
X_names = list(VARS.values())
p = len(X_names)

bank = df[df.Bankrupt == 1]
solv_all = df[df.Bankrupt == 0]
solv = solv_all.sample(n=len(bank), random_state=SEED)
holdout = solv_all.drop(solv.index)            # untouched solvent firms
s = pd.concat([bank, solv]).reset_index(drop=True)
s["Group"] = np.where(s.Bankrupt == 1, "Bankrupt", "Solvent")
n1, n2 = (s.Bankrupt == 1).sum(), (s.Bankrupt == 0).sum()
N = n1 + n2

save("01_sample", f"""Full dataset: {len(df)} firms ({len(bank)} bankrupt, {len(solv_all)} solvent, {len(bank)/len(df):.2%} bankrupt)
Analysis sample (Altman-style balanced design, random seed = {SEED}):
  Bankrupt firms  n1 = {n1}   (all bankrupt firms)
  Solvent firms   n2 = {n2}   (simple random sample of solvent firms)
  Total           N  = {N}
Hold-out set (solvent firms not sampled): {len(holdout)} firms
Variables (p = {p}): {', '.join(X_names)}""")

# ---------------------------------------------------------------- descriptives
desc = s.groupby("Group")[X_names].agg(["mean", "std"]).T.unstack(level=1)
desc.columns = [f"{g} {stat}" for g, stat in desc.columns]
save("02_descriptives", desc.round(4).to_string())

# ---------------------------------------------------------------- univariate Welch t tests
rows = []
for v in X_names:
    t = st.ttest_ind(bank[v], solv[v], equal_var=False)
    d = (bank[v].mean() - solv[v].mean()) / np.sqrt((bank[v].var() + solv[v].var()) / 2)
    rows.append([v, t.statistic, t.df, t.pvalue, d])
uni = pd.DataFrame(rows, columns=["Variable", "Welch t", "df", "p-value", "Cohen d"])
uni["Bonferroni p"] = np.minimum(uni["p-value"] * p, 1)
save("03_univariate", uni.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# ---------------------------------------------------------------- correlation + VIF
corr = s[X_names].corr()
Xc = add_constant(s[X_names])
vif = pd.DataFrame({"Variable": X_names,
                    "VIF": [variance_inflation_factor(Xc.values, i + 1) for i in range(p)]})
save("04_corr_vif", "Pooled correlation matrix\n" + corr.round(3).to_string()
     + "\n\nVariance Inflation Factors\n" + vif.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ---------------------------------------------------------------- multivariate normality
mvn_txt = "Henze-Zirkler test of multivariate normality (pingouin)\n"
for g in ["Bankrupt", "Solvent"]:
    r = pg.multivariate_normality(s.loc[s.Group == g, X_names], alpha=0.05)
    mvn_txt += f"  {g:9s}: HZ = {r.hz:.4f}, p = {r.pval:.3g}, normal = {r.normal}\n"
save("05_mvn", mvn_txt)

# ---------------------------------------------------------------- outliers via Mahalanobis distance
cut = st.chi2.ppf(0.999, p)
out_flags = pd.Series(False, index=s.index)
for g in ["Bankrupt", "Solvent"]:
    idx = s.Group == g
    Z = s.loc[idx, X_names].values
    mu, Sinv = Z.mean(0), np.linalg.inv(np.cov(Z, rowvar=False))
    d2 = np.einsum("ij,jk,ik->i", Z - mu, Sinv, Z - mu)
    s.loc[idx, "MD2"] = d2
    out_flags[idx] = d2 > cut
n_out = int(out_flags.sum())
save("06_outliers", f"""Mahalanobis distance of each firm from its own group centroid
Cut-off: chi-square({p}) at 0.999 = {cut:.3f}
Multivariate outliers flagged: {n_out} of {N} firms
  Bankrupt: {int(out_flags[s.Group=='Bankrupt'].sum())}   Solvent: {int(out_flags[s.Group=='Solvent'].sum())}""")

# chi-square QQ plot
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for a, g in zip(ax, ["Bankrupt", "Solvent"]):
    d2 = np.sort(s.loc[s.Group == g, "MD2"].values)
    q = st.chi2.ppf((np.arange(1, len(d2) + 1) - 0.5) / len(d2), p)
    a.scatter(q, d2, s=8, color="#2b6cb0")
    a.plot([0, q.max()], [0, q.max()], color="#c53030", lw=1)
    a.set_title(f"{g}: chi-square Q-Q of $D^2$", fontsize=10)
    a.set_xlabel(r"$\chi^2_6$ quantile"); a.set_ylabel("Ordered $D^2$")
fig.tight_layout(); fig.savefig(f"{OUT}/t9_qq.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- Box's M
bm = pg.box_m(s, dvs=X_names, group="Group", alpha=0.001)
save("07_boxm", "Box's M test of equality of covariance matrices (pingouin, alpha = 0.001)\n"
     + bm.to_string(float_format=lambda x: f"{x:.4g}"))

# ---------------------------------------------------------------- Hotelling T^2 (pingouin) + manual check
Xb, Xs = bank[X_names].values, solv[X_names].values
ht = pg.multivariate_ttest(Xb, Xs)
m1, m2 = Xb.mean(0), Xs.mean(0)
Sp = ((n1 - 1) * np.cov(Xb, rowvar=False) + (n2 - 1) * np.cov(Xs, rowvar=False)) / (N - 2)
dvec = m1 - m2
D2 = float(dvec @ np.linalg.inv(Sp) @ dvec)
T2_manual = n1 * n2 / N * D2
F_manual = (N - p - 1) / ((N - 2) * p) * T2_manual
pF = st.f.sf(F_manual, p, N - p - 1)
F_crit = st.f.ppf(0.95, p, N - p - 1)
save("08_hotelling", "Two-sample Hotelling T^2 test (pingouin.multivariate_ttest)\n"
     + ht.to_string(float_format=lambda x: f"{x:.4g}")
     + f"""

Manual verification
  Mahalanobis D^2 between group centroids = {D2:.4f}   (D = {np.sqrt(D2):.4f})
  T^2 = n1*n2/(n1+n2) * D^2               = {T2_manual:.4f}
  F   = (N-p-1)/((N-2)p) * T^2            = {F_manual:.4f}  on ({p}, {N-p-1}) df
  p-value                                 = {pF:.3g}
  F critical (alpha = 0.05)               = {F_crit:.4f}""")
results.update(D2=D2, T2=T2_manual, F=F_manual, df1=p, df2=N - p - 1, pF=pF)

# ---------------------------------------------------------------- MANOVA (Wilks, Pillai ...)
man = MANOVA.from_formula(" + ".join(X_names) + " ~ Group", data=s).mv_test()
mtab = man.results["Group"]["stat"]
save("09_manova", "One-way MANOVA (statsmodels) - effect: Group\n" + mtab.to_string(float_format=lambda x: f"{x:.4g}"))
results["wilks"] = float(mtab.loc["Wilks' lambda", "Value"])

# ---------------------------------------------------------------- LDA fit on standardised predictors
mu_all, sd_all = s[X_names].mean(), s[X_names].std()
Z = (s[X_names] - mu_all) / sd_all
y = s.Bankrupt.values
lda = LDA(solver="eigen", priors=[0.5, 0.5]).fit(Z, y)
w = lda.scalings_[:, 0]
scores = Z.values @ w
# orient so that higher score = more bankrupt-like
if scores[y == 1].mean() < scores[y == 0].mean():
    w, scores = -w, -scores
# standardised coefficients scaled to unit within-group variance of scores
within_sd = np.sqrt(((scores[y == 1].var(ddof=1) * (n1 - 1)) + (scores[y == 0].var(ddof=1) * (n2 - 1))) / (N - 2))
w_std, scores = w / within_sd, scores / within_sd
# structure matrix: pooled within-group correlations between predictors and scores
def within_corr(v):
    a = np.concatenate([Z[v].values[y == g] - Z[v].values[y == g].mean() for g in (1, 0)])
    b = np.concatenate([scores[y == g] - scores[y == g].mean() for g in (1, 0)])
    return np.corrcoef(a, b)[0, 1]
struct = pd.DataFrame({"Variable": X_names, "Std. coefficient": w_std,
                       "Structure r": [within_corr(v) for v in X_names]})
struct = struct.reindex(struct["Structure r"].abs().sort_values(ascending=False).index)
c1, c2 = scores[y == 1].mean(), scores[y == 0].mean()
cutting = (c1 + c2) / 2
# canonical correlation & eigenvalue
# between-group / within-group variance ratio of the scores (within variance = 1)
eig =float(np.var(np.r_[np.full(n1, c1), np.full(n2, c2)]) * N / (N - 2))
canon_r = np.sqrt(eig / (1 + eig))
save("10_lda_function", "Fisher linear discriminant function (standardised predictors, equal priors)\n"
     + struct.to_string(index=False, float_format=lambda x: f"{x:.4f}")
     + f"""

Group centroids on discriminant function:  Bankrupt = {c1:.4f},  Solvent = {c2:.4f}
Cutting score (equal priors, equal n)     = {cutting:.4f}
Eigenvalue = {eig:.4f}   Canonical correlation = {canon_r:.4f}   (Wilks' lambda = 1/(1+eig) = {1/(1+eig):.4f})
Rule: classify as Bankrupt if score > {cutting:.4f}""")
results.update(canon_r=canon_r, eig=eig, c1=c1, c2=c2)

# discriminant-score histogram
fig, ax = plt.subplots(figsize=(7, 3.4))
bins = np.linspace(scores.min(), scores.max(), 40)
ax.hist(scores[y == 0], bins=bins, alpha=.6, label="Solvent", color="#2b6cb0")
ax.hist(scores[y == 1], bins=bins, alpha=.6, label="Bankrupt", color="#c53030")
ax.axvline(cutting, color="k", ls="--", lw=1, label="Cutting score")
ax.set_xlabel("Discriminant score"); ax.set_ylabel("Firms"); ax.legend(frameon=False)
ax.set_title("Separation of groups on the linear discriminant function", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/t9_scores.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- classification accuracy
def cm_text(cm, title):
    tot = cm.sum(); hit = np.trace(cm) / tot
    tab = pd.DataFrame(cm, index=["Actual Solvent", "Actual Bankrupt"], columns=["Pred Solvent", "Pred Bankrupt"])
    tab["% correct"] = [cm[0, 0] / cm[0].sum() * 100, cm[1, 1] / cm[1].sum() * 100]
    return f"{title}\n{tab.round(2).to_string()}\nOverall hit ratio = {hit:.2%}\n", hit

y_res = lda.predict(Z)
cm_res = confusion_matrix(y, y_res)
t_res, hit_res = cm_text(cm_res, "(a) Resubstitution (apparent error rate, APER)")

loo = cross_val_predict(LDA(solver="eigen", priors=[0.5, 0.5]), Z, y, cv=LeaveOneOut())
cm_loo = confusion_matrix(y, loo)
t_loo, hit_loo = cm_text(cm_loo, "(b) Leave-one-out cross-validation (Lachenbruch hold-out)")

Cpro = 0.5 ** 2 + 0.5 ** 2
nK = int(np.trace(cm_loo))
pressQ = (N - nK * 2) ** 2 / (N * (2 - 1))
pQ = st.chi2.sf(pressQ, 1)
# untouched hold-out solvent firms
Zh = (holdout[X_names] - mu_all) / sd_all
spec_hold = (lda.predict(Zh) == 0).mean()
prev = len(bank) / len(df)
sens_loo_ = cm_loo[1, 1] / cm_loo[1].sum()
ppv = sens_loo_ * prev / (sens_loo_ * prev + (1 - spec_hold) * (1 - prev))
save("11_classification", t_res + "\n" + t_loo + f"""
Benchmarks
  Proportional chance criterion C_pro = p^2 + (1-p)^2 = {Cpro:.2%}
  Hair et al. 25% rule: 1.25 x C_pro                 = {1.25*Cpro:.2%}
  Press's Q = [N - nK]^2 / [N(K-1)] = [{N} - {nK}*2]^2 / {N} = {pressQ:.2f}   (chi-square(1) crit 6.63 at 0.01; p = {pQ:.3g})
  APER = {1-hit_res:.2%}   LOOCV error E(AER) = {1-hit_loo:.2%}

Hold-out check on {len(holdout)} solvent firms never used in fitting:
  correctly classified as Solvent (specificity) = {spec_hold:.2%}
  At the real prevalence of {prev:.2%}, precision (P(bankrupt | flagged)) = {ppv:.2%}""")
results.update(ppv=ppv,hit_res=hit_res, hit_loo=hit_loo, pressQ=pressQ, spec_hold=spec_hold,
               sens_loo=cm_loo[1, 1] / cm_loo[1].sum(), spec_loo=cm_loo[0, 0] / cm_loo[0].sum())

# ---------------------------------------------------------------- QDA comparison (Box's M remedy)
qloo = cross_val_predict(QDA(priors=[0.5, 0.5], reg_param=0.0), Z, y, cv=LeaveOneOut())
cm_q = confusion_matrix(y, qloo)
t_q, hit_q = cm_text(cm_q, "Quadratic discriminant analysis - leave-one-out")
save("12_qda", t_q)
results["hit_qda"] = hit_q

# ---------------------------------------------------------------- robustness: drop outliers
keep = ~out_flags
sb, ss = s[keep & (s.Bankrupt == 1)], s[keep & (s.Bankrupt == 0)]
ht2 = pg.multivariate_ttest(sb[X_names].values, ss[X_names].values)
Zk, yk = Z[keep.values], y[keep.values]
loo_k = cross_val_predict(LDA(solver="eigen", priors=[0.5, 0.5]), Zk, yk, cv=LeaveOneOut())
save("13_robust", f"""Sensitivity check: analysis repeated without the {n_out} multivariate outliers
  n1 = {len(sb)}, n2 = {len(ss)}
  Hotelling T^2 = {ht2['T2'].iloc[0]:.3f},  F({int(ht2['df1'].iloc[0])}, {int(ht2['df2'].iloc[0])}) = {ht2['F'].iloc[0]:.3f},  p = {ht2['pval'].iloc[0]:.3g}
  LOOCV hit ratio = {(loo_k == yk).mean():.2%}""")
results.update(n_out=n_out, hit_loo_robust=float((loo_k == yk).mean()), F_robust=float(ht2['F'].iloc[0]))

# ---------------------------------------------------------------- boxplots
fig, axs = plt.subplots(1, p, figsize=(11, 3))
for a, v in zip(axs, X_names):
    a.boxplot([solv[v], bank[v]], widths=.6, flierprops=dict(markersize=2))
    a.set_xticks([1, 2]); a.set_xticklabels(["Solv", "Bank"])
    a.set_title(v, fontsize=9); a.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/t9_boxplots.png", dpi=170); plt.close(fig)

json.dump({k: float(v) for k, v in results.items()}, open(f"{OUT}/t9_results.json", "w"), indent=1)
