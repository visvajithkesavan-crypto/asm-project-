"""
MATH F432 Assignment - Topic 8
Categorical Independent Variables and Logistic Regression
Dataset: UCI Default of Credit Card Clients (ID 350), 30,000 clients, Taiwan, Apr-Sep 2005

Run:  python topic8_logistic.py data/credit_default.xls
Writes text outputs to out/t8_*.txt and figures to out/t8_*.png
"""
import sys, os, json
import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

SEED = 42
OUT = "out"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
R = {}


def save(name, text):
    with open(f"{OUT}/t8_{name}.txt", "w") as f:
        f.write(text.rstrip() + "\n")
    print(f"\n===== {name} =====\n{text}")


# ---------------------------------------------------------------- data & recoding
path = sys.argv[1] if len(sys.argv) > 1 else "data/credit_default.xls"
c = pd.read_excel(path, header=1)
d = pd.DataFrame({"Default": c["default payment next month"]})
d["Sex"] = c.SEX.map({1: "Male", 2: "Female"})
d["Education"] = c.EDUCATION.map({1: "Graduate", 2: "University", 3: "HighSchool"}).fillna("Other")
d["Marital"] = c.MARRIAGE.map({1: "Married", 2: "Single"}).fillna("Other")
d["Age10"] = c.AGE / 10                                   # per 10 years
d["Limit50k"] = c.LIMIT_BAL / 50000                       # per NT$50,000
pay0 = c.PAY_0
d["RepaySep"] = np.select([pay0 == -2, pay0 == -1, pay0 == 0, pay0 == 1],
                          ["NoUse", "PaidFull", "Revolving", "Delay1"], "Delay2plus")
d["PastDelays"] = (c[["PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]] >= 1).sum(axis=1)   # 0-5 months
d["Util"] = (c.BILL_AMT1 / c.LIMIT_BAL).clip(-0.5, 1.5)  # credit utilisation, Sept
d["LogPay"] = np.log1p(c.PAY_AMT1)                        # log(1 + payment made in Sept)
d["L2Limit"] = np.log2(c.LIMIT_BAL / 10000)               # doublings of credit limit above NT$10,000
# reference category listed first -> treatment coding uses it as baseline
for v, levels in {"Sex": ["Male", "Female"], "Education": ["University", "Graduate", "HighSchool", "Other"],
                  "Marital": ["Married", "Single", "Other"],
                  "RepaySep": ["Revolving", "NoUse", "PaidFull", "Delay1", "Delay2plus"]}.items():
    d[v] = pd.Categorical(d[v], categories=levels)

recode = f"""Response: Default (1 = defaulted in Oct 2005, 0 = did not). N = {len(d)}, defaults = {d.Default.sum()} ({d.Default.mean():.2%})
Categorical predictors (dummy coded, reference category in brackets):
  Sex        : Male, Female                                      [Male]
  Education  : Graduate, University, HighSchool, Other*          [University]
  Marital    : Married, Single, Other*                           [Married]
  RepaySep   : NoUse(-2), PaidFull(-1), Revolving(0), Delay1(1), Delay2plus(>=2)   [Revolving]
  * EDUCATION codes 0,4,5,6 and MARRIAGE codes 0,3 are undocumented/rare -> pooled into 'Other'
Continuous predictors:
  Age10      = AGE / 10                     (effect per 10 years)
  L2Limit    = log2(LIMIT_BAL / 10,000)     (effect per doubling of credit limit)
               [linear Limit50k = LIMIT_BAL/50,000 tried first; replaced after Box-Tidwell, see Output 8.9]
  PastDelays = no. of months Apr-Aug with a payment delay (0-5)
  Util       = Sept bill / credit limit, clipped to [-0.5, 1.5]
  LogPay     = ln(1 + Sept payment amount)"""
save("01_data", recode)

# ---------------------------------------------------------------- chi-square tests of independence
rows = []
for v in ["Sex", "Education", "Marital", "RepaySep"]:
    tab = pd.crosstab(d[v], d.Default)
    chi2, pv, dof, _ = st.chi2_contingency(tab)
    V = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
    rows.append([v, chi2, dof, pv, V])
chi = pd.DataFrame(rows, columns=["Variable", "Chi-square", "df", "p-value", "Cramer V"])
rates = "\n\nDefault rate by category\n"
for v in ["Sex", "Education", "Marital", "RepaySep"]:
    g = d.groupby(v).Default.agg(["count", "mean"]).rename(columns={"count": "n", "mean": "default rate"})
    rates += f"\n{g.round(4).to_string()}\n"
save("02_chisq", "Pearson chi-square tests of independence with Default\n"
     + chi.to_string(index=False, float_format=lambda x: f"{x:.4g}") + rates)

# ---------------------------------------------------------------- train / test split
tr, te = train_test_split(d, test_size=0.30, stratify=d.Default, random_state=SEED)
save("03_split", f"Stratified 70/30 split (seed {SEED}): train n = {len(tr)} (default {tr.Default.mean():.2%}), "
     f"test n = {len(te)} (default {te.Default.mean():.2%})")

CATS = "C(Sex) + C(Education) + C(Marital)"
f1 = f"Default ~ {CATS} + Age10"
f2 = f1 + " + L2Limit"
f3 = f2 + " + C(RepaySep) + PastDelays + Util + LogPay"
m1 = smf.logit(f1, tr).fit(disp=0)
m2 = smf.logit(f2, tr).fit(disp=0)
m3 = smf.logit(f3, tr).fit(disp=0)


def short(s):
    import re
    return re.sub(r"C\((\w+)\)\[T\.(\w+)\]", r"\1[\2]", s)


summ = m3.summary(xname=[short(n) for n in m3.model.exog_names]).as_text()
save("04_model3_summary", summ)

# ---------------------------------------------------------------- nested model comparison
def lr(a, b):
    stat = 2 * (b.llf - a.llf); df = b.df_model - a.df_model
    return stat, int(df), st.chi2.sf(stat, df)
cmp = pd.DataFrame({
    "Model": ["M1 Demographics", "M2 + Credit limit", "M3 + Repayment behaviour"],
    "k": [int(m.df_model) for m in (m1, m2, m3)],
    "LogLik": [m.llf for m in (m1, m2, m3)],
    "McFadden R2": [m.prsquared for m in (m1, m2, m3)],
    "AIC": [m.aic for m in (m1, m2, m3)],
    "BIC": [m.bic for m in (m1, m2, m3)],
    "LR chi2 vs null": [m.llr for m in (m1, m2, m3)],
    "p (vs null)": [m.llr_pvalue for m in (m1, m2, m3)],
})
l12, l23 = lr(m1, m2), lr(m2, m3)
save("05_nested", cmp.to_string(index=False, float_format=lambda x: f"{x:.4g}")
     + f"""

Likelihood-ratio tests of nested models
  M2 vs M1: G^2 = {l12[0]:.2f}, df = {l12[1]}, p = {l12[2]:.3g}
  M3 vs M2: G^2 = {l23[0]:.2f}, df = {l23[1]}, p = {l23[2]:.3g}""")
R.update(llr3=m3.llr, llr3_df=m3.df_model, r2_1=m1.prsquared, r2_2=m2.prsquared, r2_3=m3.prsquared,
         G12=l12[0], G23=l23[0], G23_df=l23[1])

# block LR test for each categorical variable (joint significance of its dummies)
blk = []
for name, term in [("Sex", "C(Sex) + "), ("Education", "C(Education) + "),
                   ("Marital", "C(Marital) + "), ("RepaySep", " + C(RepaySep)")]:
    mr = smf.logit(f3.replace(term, ""), tr).fit(disp=0)
    s_, df_, p_ = lr(mr, m3)
    blk.append([name, s_, df_, p_])
blk = pd.DataFrame(blk, columns=["Variable dropped", "LR chi2", "df", "p-value"])
save("06_block_lr", "Joint LR test for each categorical predictor in M3 (all its dummies = 0)\n"
     + blk.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# ---------------------------------------------------------------- odds ratios
ci = m3.conf_int()
orr = pd.DataFrame({"Coef": m3.params, "Odds ratio": np.exp(m3.params),
                    "OR 2.5%": np.exp(ci[0]), "OR 97.5%": np.exp(ci[1]), "p-value": m3.pvalues})
orr.index = [short(i) for i in orr.index]
save("07_odds_ratios", orr.to_string(float_format=lambda x: f"{x:.4g}"))
R["OR"] = {k: float(v) for k, v in orr["Odds ratio"].items()}
R["ORlo"] = {k: float(v) for k, v in orr["OR 2.5%"].items()}
R["ORhi"] = {k: float(v) for k, v in orr["OR 97.5%"].items()}
R["P"] = {k: float(v) for k, v in orr["p-value"].items()}

# forest plot
o = orr.drop("Intercept")
fig, ax = plt.subplots(figsize=(7, 4.6))
yy = np.arange(len(o))[::-1]
ax.errorbar(o["Odds ratio"], yy, xerr=[o["Odds ratio"] - o["OR 2.5%"], o["OR 97.5%"] - o["Odds ratio"]],
            fmt="o", color="#2b6cb0", ms=4, capsize=2)
ax.axvline(1, color="#c53030", lw=1, ls="--")
ax.set_xscale("log"); ax.set_yticks(yy); ax.set_yticklabels(o.index, fontsize=8)
ax.set_xlabel("Odds ratio (log scale) with 95% CI"); ax.set_title("Model M3: adjusted odds ratios", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/t8_forest.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- VIF
X = pd.DataFrame(m3.model.exog, columns=[short(n) for n in m3.model.exog_names])
vif = pd.DataFrame({"Term": X.columns[1:], "VIF": [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]})
save("08_vif", "Variance inflation factors (M3 design matrix)\n" + vif.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
R["vif_max"] = float(vif.VIF.max())

# ---------------------------------------------------------------- Box-Tidwell linearity of logit
bt = tr.copy()
bt["Age10_xlnx"] = bt.Age10 * np.log(bt.Age10)
bt["Limit50k_xlnx"] = bt.Limit50k * np.log(bt.Limit50k)
bt["L2p"] = bt.L2Limit + 1                                  # shift so the variable is > 0
bt["L2p_xlnx"] = bt.L2p * np.log(bt.L2p)
f_lin = f3.replace("L2Limit", "Limit50k")
m_lin = smf.logit(f_lin, tr).fit(disp=0)
b1 = smf.logit(f_lin + " + Age10_xlnx + Limit50k_xlnx", bt).fit(disp=0)
b2 = smf.logit(f3.replace("L2Limit", "L2p") + " + L2p_xlnx", bt).fit(disp=0)
btt = pd.DataFrame({"Spec": ["linear limit", "linear limit", "log2 limit"],
                    "Coef": [b1.params["Age10_xlnx"], b1.params["Limit50k_xlnx"], b2.params["L2p_xlnx"]],
                    "z": [b1.tvalues["Age10_xlnx"], b1.tvalues["Limit50k_xlnx"], b2.tvalues["L2p_xlnx"]],
                    "p-value": [b1.pvalues["Age10_xlnx"], b1.pvalues["Limit50k_xlnx"], b2.pvalues["L2p_xlnx"]]},
                   index=["Age10*ln(Age10)", "Limit50k*ln(Limit50k)", "L2Limit*ln(L2Limit)"])
save("09_box_tidwell", "Box-Tidwell test: x*ln(x) term added to the full model; H0: logit is linear in x\n"
     + btt.to_string(float_format=lambda x: f"{x:.4g}")
     + f"\n\nAIC with linear credit limit = {m_lin.aic:.1f}   AIC with log2 credit limit = {m3.aic:.1f}")
R.update(bt_age_p=float(btt["p-value"].iloc[0]), bt_lim_p=float(btt["p-value"].iloc[1]),
         bt_l2_p=float(btt["p-value"].iloc[2]), aic_lin=m_lin.aic, aic_log=m3.aic)

# empirical logit plots
fig, axs = plt.subplots(1, 2, figsize=(8, 3))
for a, v, lab in zip(axs, ["Age10", "Limit50k"], ["Age (years)", "Credit limit (NT$)"]):
    if v == "Limit50k": a.set_xscale("log")
    q = pd.qcut(tr[v], 10, duplicates="drop")
    g = tr.groupby(q, observed=True).agg(x=(v, "mean"), p=("Default", "mean"))
    mult = 10 if v == "Age10" else 50000
    a.plot(g.x * mult, np.log(g.p / (1 - g.p)), "o-", color="#2b6cb0")
    a.set_xlabel(lab + ", decile mean"); a.set_ylabel("Empirical logit")
fig.tight_layout(); fig.savefig(f"{OUT}/t8_logit_lin.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- influence
glm = sm.GLM(m3.model.endog, m3.model.exog, family=sm.families.Binomial()).fit()
inf = glm.get_influence(observed=False)
cook = inf.cooks_distance[0]
lev = inf.hat_matrix_diag
n_tr = len(tr); kpar = X.shape[1]
save("10_influence", f"""Influence diagnostics (GLM Binomial, training data, n = {n_tr}, parameters = {kpar})
  Max Cook's distance           = {cook.max():.4f}   (cases with D > 1: {(cook > 1).sum()})
  Cases with D > 4/n = {4/n_tr:.5f}: {(cook > 4/n_tr).sum()} ({(cook > 4/n_tr).mean():.2%})
  Max leverage                  = {lev.max():.4f}   (cases above 3k/n = {3*kpar/n_tr:.4f}: {(lev > 3*kpar/n_tr).sum()})
  (the 4/n rule flags many cases when n is large; the relevant check is D > 1, which no case reaches)""")
R["cook_max"] = float(cook.max())

# ---------------------------------------------------------------- Hosmer-Lemeshow (manual)
def hosmer_lemeshow(y, p, g=10):
    q = pd.qcut(p, g, labels=False, duplicates="drop")
    t = pd.DataFrame({"y": y, "p": p, "g": q}).groupby("g").agg(n=("y", "size"), obs=("y", "sum"), exp=("p", "sum"), pbar=("p", "mean"))
    t["obs0"], t["exp0"] = t.n - t.obs, t.n - t.exp
    hl = (((t.obs - t.exp) ** 2) / t.exp + ((t.obs0 - t.exp0) ** 2) / t.exp0).sum()
    dfh = len(t) - 2
    return hl, dfh, st.chi2.sf(hl, dfh), t

p_tr = m3.predict(tr); p_te = m3.predict(te)
hl_tr = hosmer_lemeshow(tr.Default.values, p_tr.values)
hl_te = hosmer_lemeshow(te.Default.values, p_te.values)
tab = hl_te[3][["n", "obs", "exp"]].rename(columns={"obs": "Observed defaults", "exp": "Expected defaults"})
save("12_hosmer", f"""Hosmer-Lemeshow goodness-of-fit test (10 groups by deciles of predicted risk)
  Training set: HL = {hl_tr[0]:.2f}, df = {hl_tr[1]}, p = {hl_tr[2]:.3g}
  Test set    : HL = {hl_te[0]:.2f}, df = {hl_te[1]}, p = {hl_te[2]:.3g}

Observed vs expected defaults by risk decile (test set)
{tab.round(1).to_string()}""")
R.update(hl_tr=hl_tr[0], hl_tr_p=hl_tr[2], hl_te=hl_te[0], hl_te_p=hl_te[2])

# calibration plot
t = hl_te[3]
fig, ax = plt.subplots(figsize=(4.2, 4))
ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
ax.plot(t.pbar, t.obs / t.n, "o-", color="#2b6cb0")
ax.set_xlabel("Mean predicted P(default)"); ax.set_ylabel("Observed default rate")
ax.set_title("Calibration by risk decile (test set)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/t8_calibration.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- ROC / AUC / confusion matrices on test set
auc = {}
fig, ax = plt.subplots(figsize=(4.4, 4))
for name, m in [("M1", m1), ("M2", m2), ("M3", m3)]:
    pp = m.predict(te)
    auc[name] = roc_auc_score(te.Default, pp)
    fpr, tpr, _ = roc_curve(te.Default, pp)
    ax.plot(fpr, tpr, label=f"{name} (AUC = {auc[name]:.3f})")
ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity"); ax.legend(frameon=False, fontsize=8)
ax.set_title("ROC curves on the 30% test set", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/t8_roc.png", dpi=170); plt.close(fig)

# bootstrap CI for M3 AUC
rng = np.random.default_rng(SEED)
yv, pv_ = te.Default.values, p_te.values
boots = []
for _ in range(1000):
    i = rng.integers(0, len(yv), len(yv))
    boots.append(roc_auc_score(yv[i], pv_[i]))
auc_lo, auc_hi = np.percentile(boots, [2.5, 97.5])

fpr, tpr, thr = roc_curve(te.Default, p_te)
# Youden threshold chosen on the TRAINING set to avoid tuning on test data
fpr_t, tpr_t, thr_t = roc_curve(tr.Default, p_tr)
youden = thr_t[np.argmax(tpr_t - fpr_t)]


def cm_block(cut):
    pred = (p_te >= cut).astype(int)
    cm = confusion_matrix(te.Default, pred)
    tn, fp, fn, tp = cm.ravel()
    tabc = pd.DataFrame(cm, index=["Actual 0 (no default)", "Actual 1 (default)"], columns=["Pred 0", "Pred 1"])
    m = dict(acc=(tp + tn) / cm.sum(), sens=tp / (tp + fn), spec=tn / (tn + fp), prec=tp / (tp + fp))
    m["f1"] = 2 * m["prec"] * m["sens"] / (m["prec"] + m["sens"])
    txt = (f"Cut-off = {cut:.3f}\n{tabc.to_string()}\n  Accuracy {m['acc']:.2%} | Sensitivity {m['sens']:.2%} | "
           f"Specificity {m['spec']:.2%} | Precision {m['prec']:.2%} | F1 {m['f1']:.3f}\n")
    return txt, m

t05, mc05 = cm_block(0.5)
tyj, mcyj = cm_block(youden)
save("13_roc_cm", f"""Discrimination on the held-out test set (n = {len(te)})
  AUC  M1 = {auc['M1']:.4f}   M2 = {auc['M2']:.4f}   M3 = {auc['M3']:.4f}
  M3 AUC 95% bootstrap CI (1000 resamples) = [{auc_lo:.4f}, {auc_hi:.4f}]
  No-information accuracy (predict 'no default' for all) = {1-te.Default.mean():.2%}

(a) Conventional cut-off
{t05}
(b) Youden-optimal cut-off (chosen on training data)
{tyj}""")
R.update(auc1=auc["M1"], auc2=auc["M2"], auc3=auc["M3"], auc_lo=auc_lo, auc_hi=auc_hi, youden=youden,
         cm05=mc05, cmyj=mcyj, base=1 - te.Default.mean())

json.dump(R, open(f"{OUT}/t8_results.json", "w"), indent=1, default=float)
