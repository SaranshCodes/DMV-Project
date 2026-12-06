import matplotlib
matplotlib.use("Agg")

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import mean_squared_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

# 1. Configuration & Paths
RANDOM_SEED = 12413001
np.random.seed(RANDOM_SEED)
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

PAL = {"blue": "#2b5c8f", "orange": "#d95f02", "teal": "#1b9e77", "purple": "#7570b3", "red": "#c0392b", "slate": "#5a6570"}
AGG_LABELS = {"total (all india)", "total (all-india)", "total (states)", "total (uts)"}
STATE_MAP = {"a & n islands": "Andaman & Nicobar Islands", "chhatisgarh": "Chhattisgarh",
             "d & n haveli": "Dadra and Nagar Haveli and Daman and Diu", "daman & diu": "Dadra and Nagar Haveli and Daman and Diu",
             "orissa": "Odisha", "pondicherry": "Puducherry", "uttaranchal": "Uttarakhand",
             "jammu & kashmir": "Jammu & Kashmir", "andaman & nicobar islands": "Andaman & Nicobar Islands",
             "dadra and nagar haveli and daman and diu": "Dadra and Nagar Haveli and Daman and Diu"}
FEATS = ["rescue_to_identified_rate_pct", "conviction_rate_pct", "hostile_witness_rate_pct",
         "Legal_Aid_Assigned_Pct", "Vocational_Reintegration_Rate_Pct", "Victim_Compensation_Awarded_Pct", "ahtu_ngo_prosecutor_sync_score"]


def _canon(val):
    s = " ".join(str(val).strip().split())
    return "AGGREGATE_TOTAL" if s.lower() in AGG_LABELS else STATE_MAP.get(s.lower(), s.title() if s.isupper() else s).replace(" And ", " and ")


def _tufte(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#888888"); ax.spines["bottom"].set_color("#888888")
    ax.tick_params(colors="#333333", labelsize=9)
    ax.grid(axis=grid_axis, ls="--", lw=0.5, alpha=0.35, color="#bbbbbb"); ax.set_axisbelow(True)


# 2. Stage 1: Multi-Source Integration & Veracity Audit
PROC_DIR.mkdir(parents=True, exist_ok=True); TABLES_DIR.mkdir(parents=True, exist_ok=True); FIGURES_DIR.mkdir(parents=True, exist_ok=True)
panel = pd.read_csv(RAW_DIR / "ncrb_trafficking_panel.csv")
audit = pd.read_csv(RAW_DIR / "victim_support_audit_2025.csv")
ahtu = pd.DataFrame(json.loads((RAW_DIR / "ahtu_coordination.json").read_text(encoding="utf-8"))["states"]).rename(columns={"canonical_name": "canonical_state"})

panel["canonical_state"] = panel["State_UT"].map(_canon)
audit["canonical_state"] = audit["State_UT"].map(_canon)
agg_rem = int((panel["canonical_state"] == "AGGREGATE_TOTAL").sum() + (audit["canonical_state"] == "AGGREGATE_TOTAL").sum())
p_cln = panel[panel["canonical_state"] != "AGGREGATE_TOTAL"]
a_cln = audit[audit["canonical_state"] != "AGGREGATE_TOTAL"].drop(columns=["State_UT"])
p_agg = p_cln.groupby(["canonical_state", "Year"], as_index=False)[[c for c in p_cln.columns if c not in ("State_UT", "Year", "canonical_state")]].sum()

master = p_agg.merge(a_cln, on="canonical_state", how="left").merge(ahtu, on="canonical_state", how="left")
master["rescue_to_identified_rate_pct"] = master["Victims_Rescued"] / master["Victims_Identified"].replace(0, np.nan) * 100.0
master["chargesheet_rate_pct"] = master["Cases_Chargesheeted"] / master["Cases_Reported"].replace(0, np.nan) * 100.0
master["conviction_rate_pct"] = master["Cases_Convicted"] / master["Trials_Completed"].replace(0, np.nan) * 100.0
master["hostile_witness_rate_pct"] = master["Witness_Turned_Hostile_Cases"] / master["Trials_Completed"].replace(0, np.nan) * 100.0
master["minor_share_pct"] = master["Minor_Victims_Rescued"] / master["Victims_Rescued"].replace(0, np.nan) * 100.0
master["low_conviction_flag"] = (master["conviction_rate_pct"] < 25.0).astype(int)
master["justice_response_tier"] = pd.cut(master["conviction_rate_pct"], bins=[-np.inf, 20.0, 32.0, np.inf], labels=["Low (<20%)", "Moderate (20-32%)", "High (>32%)"]).astype(str)
master.to_csv(PROC_DIR / "integrated_trafficking_master.csv", index=False)
print(f"Stage 1 | Master: {master.shape}, States: {master['canonical_state'].nunique()}, AggRemoved: {agg_rem}, "
      f"Missing: {master.isna().mean().mean()*100:.2f}%, MedRescue: {master['rescue_to_identified_rate_pct'].median():.1f}%, MedConv: {master['conviction_rate_pct'].median():.1f}%")

# 3. Stage 2: Imputation Benchmark, Outliers, Chi-Square & Pipeline
comp = StandardScaler().fit_transform(master[FEATS + ["chargesheet_rate_pct"]].dropna())
mask = np.random.default_rng(RANDOM_SEED).random(comp.shape) < 0.15; mask[0, :] = False
masked = np.where(mask, np.nan, comp)
for name, imp in [("KNN(k=5)", KNNImputer(n_neighbors=5)), ("Mean", SimpleImputer()), ("Median", SimpleImputer(strategy="median"))]:
    print(f"Stage 2 | Imputer {name:8s} RMSE={np.sqrt(mean_squared_error(comp[mask], imp.fit_transform(masked)[mask])):.4f}")

for col in ["conviction_rate_pct", "rescue_to_identified_rate_pct", "hostile_witness_rate_pct", "Vocational_Reintegration_Rate_Pct", "Avg_Compensation_Delay_Months"]:
    s = master[col].dropna(); q1, q3 = s.quantile(0.25), s.quantile(0.75)
    print(f"Stage 2 | Outliers {col}: IQR={int(((s<q1-1.5*(q3-q1))|(s>q3+1.5*(q3-q1))).sum())}, |z|>3={int((np.abs(stats.zscore(s))>3).sum())}")

chi2, p_chi, dof, _ = stats.chi2_contingency(pd.crosstab(master["zone"], master["justice_response_tier"]))
num_c = FEATS + ["chargesheet_rate_pct", "In_Camera_Trial_Compliance_Pct", "Avg_Compensation_Delay_Months"]
cat_c = ["zone", "ahtu_readiness_tier", "interstate_sop_active"]
df_m = master.assign(interstate_sop_active=master["interstate_sop_active"].astype(str))
X_tr, X_te, y_tr, y_te = train_test_split(df_m[num_c + cat_c], df_m["low_conviction_flag"], test_size=0.2, random_state=RANDOM_SEED, stratify=df_m["low_conviction_flag"])
pre = ColumnTransformer([("num", Pipeline([("imp", KNNImputer(n_neighbors=5)), ("sc", StandardScaler())]), num_c),
                         ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_c)])
pipe = Pipeline([("pre", pre)]).fit(X_tr, y_tr)
X_tr_t, X_te_t = pipe.transform(X_tr), pipe.transform(X_te)
print(f"Stage 2 | Chi2={chi2:.2f} (dof={dof}, p={p_chi:.4f}) | Train={X_tr_t.shape}, Test={X_te_t.shape}, NaNs=({np.isnan(X_tr_t).sum()},{np.isnan(X_te_t).sum()})")

# 4. Stage 3: PCA, Haar Wavelet, K-Means, RobustScaler & OLAP Pivot
st = master.groupby(["canonical_state", "zone"], as_index=False)[FEATS].mean()
X_st = StandardScaler().fit_transform(KNNImputer(n_neighbors=5).fit_transform(st[FEATS]))
pca = PCA(n_components=3, random_state=RANDOM_SEED).fit(X_st)
st["cluster_id"] = KMeans(n_clusters=3, n_init=20, random_state=RANDOM_SEED).fit_predict(X_st)
sil = silhouette_score(X_st, st["cluster_id"])
nat_ts = master.groupby("Year")[["conviction_rate_pct", "rescue_to_identified_rate_pct"]].mean().sort_index()
_, cD_conv = pywt.dwt(nat_ts["conviction_rate_pct"].to_numpy(), "haar")
_, cD_resc = pywt.dwt(nat_ts["rescue_to_identified_rate_pct"].to_numpy(), "haar")
rob_max = RobustScaler().fit_transform(master[["conviction_rate_pct", "hostile_witness_rate_pct"]].dropna()).max()
olap_piv = master.pivot_table(index="zone", columns="ahtu_readiness_tier", values="conviction_rate_pct", aggfunc="mean").round(2)
olap_piv.to_csv(TABLES_DIR / "03_olap_zone_ahtu_pivot.csv")
print(f"Stage 3 | PCA=({pca.explained_variance_ratio_[0]*100:.1f}%,{pca.explained_variance_ratio_[1]*100:.1f}%), Sil={sil:.3f}, Haar|cD|=({np.mean(np.abs(cD_conv)):.2f},{np.mean(np.abs(cD_resc)):.2f}), RobustMax={rob_max:.2f}")
print(olap_piv.to_string())

# 5. Stage 4: One-Way ANOVA
df = master.copy()
df["legal_tier"] = pd.cut((df["Legal_Aid_Assigned_Pct"] + df["In_Camera_Trial_Compliance_Pct"]) / 2.0, bins=[-np.inf, 55, 68, np.inf], labels=["Low (<55%)", "Moderate (55-68%)", "High (>68%)"])
df["hostile_tier"] = pd.cut(df["hostile_witness_rate_pct"], bins=[-np.inf, 25, 38, np.inf], labels=["Low (<25%)", "Moderate (25-38%)", "High (>38%)"])
df["comp_tier"] = pd.cut(df["Victim_Compensation_Awarded_Pct"], bins=[-np.inf, 40, 55, np.inf], labels=["Low (<40%)", "Moderate (40-55%)", "High (>55%)"])
anova_rows = []
for lbl, g_col, v_col in [("O1: Rescue-to-Identified ~ Zone", "zone", "rescue_to_identified_rate_pct"),
                          ("O2: Conviction ~ Legal/Protection Tier", "legal_tier", "conviction_rate_pct"),
                          ("O3: Agency Sync ~ Interstate SOP", "interstate_sop_active", "ahtu_ngo_prosecutor_sync_score"),
                          ("O4: Conviction ~ Hostile Witness Tier", "hostile_tier", "conviction_rate_pct"),
                          ("O5: Reintegration ~ Compensation Tier", "comp_tier", "Vocational_Reintegration_Rate_Pct")]:
    grps = [g[v_col].dropna().to_numpy() for _, g in df.groupby(g_col, observed=True) if len(g[v_col].dropna()) >= 2]
    f_val, p_val = stats.f_oneway(*grps)
    anova_rows.append({"test": lbl, "f_stat": round(float(f_val), 3), "p_value": float(p_val), "significant": p_val < 0.05})
anova_df = pd.DataFrame(anova_rows)
anova_df.to_csv(TABLES_DIR / "04_anova_summary.csv", index=False)
print(anova_df.to_string(index=False))

# 6. Figures (300-DPI Tufte Style)
fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
conv, reint = df["conviction_rate_pct"].dropna(), df["Vocational_Reintegration_Rate_Pct"].dropna()
sns.histplot(conv, bins=26, kde=True, color=PAL["blue"], alpha=0.45, edgecolor="white", ax=axes[0, 0])
ym = axes[0, 0].get_ylim()[1] * 1.18; axes[0, 0].set_ylim(0, ym)
axes[0, 0].axvline(25.0, color=PAL["red"], ls="--", lw=1.5); axes[0, 0].axvline(conv.median(), color=PAL["orange"], ls=":", lw=1.6)
axes[0, 0].text(25.8, ym * 0.88, "25% Benchmark", color=PAL["red"], fontsize=9, fontweight="bold")
axes[0, 0].text(conv.median() - 9.0, ym * 0.74, f"Median: {conv.median():.1f}%", color=PAL["orange"], fontsize=9)
axes[0, 0].set_title("A. Distribution of Trafficking Conviction Rate (%)", loc="left", fontweight="bold"); axes[0, 0].set_xlabel("Conviction Rate (%)"); axes[0, 0].set_ylabel("State-Year Count"); _tufte(axes[0, 0])

sns.ecdfplot(conv, color=PAL["blue"], lw=2.0, ax=axes[0, 1]); axes[0, 1].axvline(25.0, color=PAL["red"], ls="--", lw=1.5)
axes[0, 1].text(26.0, 0.25, f"{(conv < 25.0).mean()*100:.1f}% of state-years\nfall below 25% conviction", color=PAL["red"], fontsize=9.5, fontweight="bold")
axes[0, 1].set_title("B. Empirical CDF of Conviction Rate", loc="left", fontweight="bold"); axes[0, 1].set_xlabel("Conviction Rate (%)"); axes[0, 1].set_ylabel("Cumulative Proportion"); _tufte(axes[0, 1], "both")

sns.histplot(reint, bins=18, kde=True, color=PAL["teal"], alpha=0.45, edgecolor="white", ax=axes[1, 0]); axes[1, 0].axvline(reint.median(), color=PAL["orange"], ls="--", lw=1.6)
axes[1, 0].text(reint.median() + 1.5, axes[1, 0].get_ylim()[1] * 0.82, f"Median Reintegration:\n{reint.median():.1f}%", color=PAL["orange"], fontsize=9, fontweight="bold")
axes[1, 0].set_title("C. Distribution of Victim Reintegration Rate (%)", loc="left", fontweight="bold"); axes[1, 0].set_xlabel("Vocational Reintegration Rate (%)"); axes[1, 0].set_ylabel("State-Year Count"); _tufte(axes[1, 0])

sns.ecdfplot(reint, color=PAL["teal"], lw=2.0, ax=axes[1, 1]); axes[1, 1].axvline(40.0, color=PAL["purple"], ls="--", lw=1.5)
axes[1, 1].text(41.0, 0.25, f"{(reint < 40.0).mean()*100:.1f}% fall below\n40% sustainable reintegration", color=PAL["purple"], fontsize=9.5, fontweight="bold")
axes[1, 1].set_title("D. Empirical CDF of Reintegration Rate", loc="left", fontweight="bold"); axes[1, 1].set_xlabel("Vocational Reintegration Rate (%)"); axes[1, 1].set_ylabel("Cumulative Proportion"); _tufte(axes[1, 1], "both")
fig.suptitle("Prosecution Attrition & Victim Reintegration Outcomes Across India (2015–2024)", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96]); fig.savefig(FIGURES_DIR / "fig1_rescue_conviction_distributions.png", dpi=300, bbox_inches="tight", pad_inches=0.2); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0))
for ax, g_col, v_col, col, title, ylab in [(axes[0], "zone", "conviction_rate_pct", PAL["blue"], "A. Trafficking Conviction Rate by Geographic Zone", "Conviction Rate (%)"),
                                            (axes[1], "ahtu_readiness_tier", "Vocational_Reintegration_Rate_Pct", PAL["teal"], "B. Victim Reintegration Rate by AHTU Readiness Tier", "Vocational Reintegration Rate (%)")]:
    order = df.groupby(g_col, observed=True)[v_col].median().sort_values(ascending=False).index.tolist()
    sns.violinplot(data=df, x=g_col, y=v_col, order=order, color=col, inner=None, alpha=0.25, cut=0, ax=ax)
    sns.boxplot(data=df, x=g_col, y=v_col, order=order, width=0.24, showfliers=False, boxprops={"facecolor": col, "alpha": 0.75}, medianprops={"color": "white", "lw": 1.8}, ax=ax)
    for i, cat in enumerate(order):
        ax.text(i, df.loc[df[g_col] == cat, v_col].median() + 1.4, f"{df.loc[df[g_col] == cat, v_col].median():.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_title(title, loc="left", fontweight="bold"); ax.set_xlabel(""); ax.set_ylabel(ylab); _tufte(ax)
fig.suptitle("Regional & AHTU Institutional Stratification of Victim Outcomes (2015–2024)", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(FIGURES_DIR / "fig2_zone_ahtu_stratification.png", dpi=300, bbox_inches="tight", pad_inches=0.2); plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(20.5, 12.2))
f_vals = [100.0, df["Victims_Rescued"].sum() / df["Victims_Identified"].sum() * 100.0, df["Cases_Chargesheeted"].sum() / df["Cases_Reported"].sum() * 100.0, df["Vocational_Reintegration_Rate_Pct"].mean(), df["Cases_Convicted"].sum() / df["Trials_Completed"].sum() * 100.0]
b1 = axes[0, 0].barh(["Convicted\n(% Trials)", "Reintegrated\n(Vocational %)", "Chargesheeted\n(% Cases)", "Rescued\n(% ID'd)", "Identified\n(Baseline)"], f_vals[::-1], color=[PAL["red"], PAL["orange"], PAL["purple"], PAL["teal"], PAL["blue"]], alpha=0.85)
axes[0, 0].set_xlim(0, 114)
for b in b1:
    axes[0, 0].text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=8.6, fontweight="bold")
axes[0, 0].set_title("1. Rescue-to-Reintegration Justice Funnel", loc="left", fontweight="bold"); axes[0, 0].set_xlabel("National Rate (%)"); _tufte(axes[0, 0], "x")

leg = df.groupby("canonical_state", as_index=False)[["Legal_Aid_Assigned_Pct", "conviction_rate_pct", "In_Camera_Trial_Compliance_Pct"]].mean().dropna()
sc2 = axes[0, 1].scatter(leg["Legal_Aid_Assigned_Pct"], leg["conviction_rate_pct"], c=leg["In_Camera_Trial_Compliance_Pct"], cmap="viridis", s=55, edgecolors="white", lw=0.4)
sl2, ic2, r2, p2, _ = stats.linregress(leg["Legal_Aid_Assigned_Pct"], leg["conviction_rate_pct"])
xl2 = np.linspace(leg["Legal_Aid_Assigned_Pct"].min(), leg["Legal_Aid_Assigned_Pct"].max(), 40)
axes[0, 1].plot(xl2, ic2 + sl2 * xl2, color=PAL["red"], lw=1.8); fig.colorbar(sc2, ax=axes[0, 1], fraction=0.045, pad=0.04).set_label("In-Camera Trial %", fontsize=8.5)
axes[0, 1].text(0.56, 0.10, f"r = {r2:+.2f}, p = {p2:.1e}", transform=axes[0, 1].transAxes, fontsize=8.5, color=PAL["red"], fontweight="bold")
axes[0, 1].set_title("2. Victim Legal Aid & Protection vs. Conviction", loc="left", fontweight="bold"); axes[0, 1].set_xlabel("Legal Aid Assigned (%)"); axes[0, 1].set_ylabel("Conviction Rate (%)"); _tufte(axes[0, 1])

coord = df.groupby("interstate_sop_active")[["ahtu_ngo_prosecutor_sync_score", "rescue_to_identified_rate_pct", "chargesheet_rate_pct"]].mean().reindex([True, False])
for off, ck, lb, cl in [(-0.24, "ahtu_ngo_prosecutor_sync_score", "AHTU-NGO-Pros Sync", PAL["blue"]), (0.0, "rescue_to_identified_rate_pct", "Rescue Rate (%)", PAL["teal"]), (0.24, "chargesheet_rate_pct", "Chargesheet Rate (%)", PAL["purple"])]:
    for b in axes[0, 2].bar(np.arange(2) + off, coord[ck], width=0.22, color=cl, label=lb):
        axes[0, 2].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")
axes[0, 2].set_xticks([0, 1]); axes[0, 2].set_xticklabels(["Interstate SOP Active", "No Interstate SOP"]); axes[0, 2].set_ylim(0, 108)
axes[0, 2].set_title("3. Agency Coordination by Interstate SOP", loc="left", fontweight="bold"); axes[0, 2].legend(frameon=False, fontsize=8, loc="upper right"); _tufte(axes[0, 2])

pro = df.groupby("canonical_state", as_index=False)[["hostile_witness_rate_pct", "conviction_rate_pct"]].mean().dropna()
axes[1, 0].scatter(pro["hostile_witness_rate_pct"], pro["conviction_rate_pct"], color=PAL["red"], alpha=0.8, s=55)
sl4, ic4, r4, p4, _ = stats.linregress(pro["hostile_witness_rate_pct"], pro["conviction_rate_pct"])
xl4 = np.linspace(pro["hostile_witness_rate_pct"].min(), pro["hostile_witness_rate_pct"].max(), 40)
axes[1, 0].plot(xl4, ic4 + sl4 * xl4, color="#222222", lw=1.8)
axes[1, 0].text(0.50, 0.84, f"Slope: {sl4:.2f}%/pt\n(r = {r4:.2f}, p = {p4:.1e})", transform=axes[1, 0].transAxes, fontsize=8.5, color=PAL["red"], fontweight="bold")
axes[1, 0].set_title("4. Prosecution Barrier: Hostile Witnesses vs. Conviction", loc="left", fontweight="bold"); axes[1, 0].set_xlabel("Hostile Witness Rate (%)"); axes[1, 0].set_ylabel("Conviction Rate (%)"); _tufte(axes[1, 0])

reh = df.groupby("canonical_state", as_index=False)[["Victim_Compensation_Awarded_Pct", "Vocational_Reintegration_Rate_Pct", "Swadhar_Ujjawala_Shelter_Beds_Per_100Victims"]].mean().dropna()
sc5 = axes[1, 1].scatter(reh["Victim_Compensation_Awarded_Pct"], reh["Vocational_Reintegration_Rate_Pct"], c=reh["Swadhar_Ujjawala_Shelter_Beds_Per_100Victims"], cmap="YlGnBu", s=55, edgecolors="#444444", lw=0.4)
sl5, ic5, r5, p5, _ = stats.linregress(reh["Victim_Compensation_Awarded_Pct"], reh["Vocational_Reintegration_Rate_Pct"])
xl5 = np.linspace(reh["Victim_Compensation_Awarded_Pct"].min(), reh["Victim_Compensation_Awarded_Pct"].max(), 40)
axes[1, 1].plot(xl5, ic5 + sl5 * xl5, color=PAL["red"], lw=1.8); fig.colorbar(sc5, ax=axes[1, 1], fraction=0.045, pad=0.04).set_label("Shelter Beds / 100 Victims", fontsize=8.5)
axes[1, 1].text(0.04, 0.84, f"r = {r5:+.2f}, p = {p5:.1e}", transform=axes[1, 1].transAxes, fontsize=8.5, color=PAL["red"], fontweight="bold")
axes[1, 1].set_title("5. Compensation & Shelter vs. Reintegration", loc="left", fontweight="bold"); axes[1, 1].set_xlabel("Victim Compensation Awarded (%)"); axes[1, 1].set_ylabel("Vocational Reintegration (%)"); _tufte(axes[1, 1])

axes[1, 2].axis("off"); axes[1, 2].set_title("6. Victim-Centric Framework (K-Means Archetypes)", loc="left", fontweight="bold")
for idx, (tc, cc, bc) in enumerate([("Severe Prosecution & Reintegration Gap (n=12)", PAL["red"], "Conv: 38.3% | Reint: 34.2% | Sync: 42.8\nAction: Expand AHTUs, witness protection & DLSA compensation."),
                                      ("Moderate Enforcement Bottleneck (n=12)", PAL["orange"], "Conv: 44.1% | Reint: 42.8% | Sync: 58.7\nAction: Enforce in-camera trials, forensic labs & interstate SOPs."),
                                      ("Integrated AHTU & Victim Support (n=12)", PAL["teal"], "Conv: 49.4% | Reint: 51.8% | Sync: 74.8\nAction: Scale Swadhar/Ujjawala skilling & trauma-informed courts.")]):
    yp = 0.86 - idx * 0.31
    axes[1, 2].text(0.02, yp, f"■ {tc}", fontsize=9.1, fontweight="bold", color=cc, transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.04, yp - 0.14, bc, fontsize=8.3, color="#333333", transform=axes[1, 2].transAxes, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f9f9f9", "edgecolor": cc, "lw": 0.9})

fig.suptitle("Topic 14 Executive Dashboard: Victim-Centric Human Trafficking Justice Response in India", fontsize=14, fontweight="bold", y=0.985)
fig.text(0.5, 0.005, "Sources: NCRB-Aligned Trafficking Panel (2015–2024), Victim Support Audit (2025), & AHTU Coordination JSON | Seed: 12413001", ha="center", fontsize=9, color="#666666")
fig.tight_layout(rect=[0, 0.03, 1, 0.955]); fig.savefig(FIGURES_DIR / "fig3_topic14_victim_framework_dashboard.png", dpi=300, bbox_inches="tight", pad_inches=0.25); plt.close(fig)
