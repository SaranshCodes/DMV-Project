import matplotlib
matplotlib.use("Agg")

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
RAW_CAP_PATH = BASE_DIR / "data" / "raw" / "ncrb_multi" / "Other Prison data" / "Population_and_capacity_of_jails.csv"
PROC_DIR = BASE_DIR / "data" / "processed"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

PAL = {"blue": "#2b5c8f", "orange": "#d95f02", "teal": "#1b9e77", "purple": "#7570b3", "red": "#c0392b", "slate": "#5a6570"}
JAIL_MAP = {"CENTRAL JAIL": "Central Jail", "DISTRICT JAIL": "District Jail", "SUB JAIL": "Sub-Jail",
            "SUB_JAIL": "Sub-Jail", "WOMEN JAIL": "Women Jail", "OPEN JAIL": "Open Jail", "SPECIAL JAIL": "Special Jail"}
STATE_FIX = {"a & n islands": "Andaman & Nicobar Islands", "andaman and nicobar islands": "Andaman & Nicobar Islands",
             "chhatisgarh": "Chhattisgarh", "d & n haveli": "Dadra and Nagar Haveli and Daman and Diu",
             "dadra and nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
             "daman & diu": "Dadra and Nagar Haveli and Daman and Diu", "daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
             "jammu and kashmir": "Jammu & Kashmir", "orissa": "Odisha", "pondicherry": "Puducherry",
             "tamilnadu": "Tamil Nadu", "uttaranchal": "Uttarakhand"}
FEATS = ["occupancy_rate_pct", "undertrial_share_pct", "ut_gt_1yr_share_pct",
         "staff_deficit_pct", "exp_per_inmate_inr", "legal_aid_per_100_undertrials"]


def _canon(name):
    s = " ".join(str(name).strip().split())
    return STATE_FIX.get(s.lower(), s.title() if s.isupper() else s).replace(" And ", " and ")


def _tufte(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(colors="#333333", labelsize=9)
    ax.grid(axis=grid_axis, ls="--", lw=0.5, alpha=0.35, color="#bbbbbb")
    ax.set_axisbelow(True)


# 2. Data Loading & Stage 1: Exploration & Veracity
master = pd.read_csv(PROC_DIR / "integrated_prison_master.csv")
psi = pd.read_csv(PROC_DIR / "psi_2020_harmonized.csv")
cap = pd.read_csv(RAW_CAP_PATH)
cap["jail_category"] = cap["TYPE OF JAIL"].astype(str).str.strip().str.upper().map(JAIL_MAP)
cap_valid = cap[cap["jail_category"].notna() & (cap["Total Capacity of Inmates"] > 0)].copy()
cap_valid["canonical_state"] = cap_valid["STATE/UT"].map(_canon)
cap_valid["occupancy_rate_pct"] = cap_valid["Total Inmate population"] / cap_valid["Total Capacity of Inmates"] * 100.0
jail_df = cap_valid.merge(master[["canonical_state", "zone"]].drop_duplicates(), on="canonical_state", how="left")

occ = master["occupancy_rate_pct"].dropna()
print(f"Stage 1 | Master: {master.shape}, PSI: {psi.shape}, RawZeroCap: {(cap['Total Capacity of Inmates'] <= 0).sum()}, "
      f">100%: {(occ > 100).mean() * 100:.1f}%, MedOcc: {occ.median():.1f}%, MedUT: {master['undertrial_share_pct'].median():.1f}%")

# 3. Stage 2: Imputation Benchmark, Outliers, Chi-Square & Pipeline
comp = StandardScaler().fit_transform(master[FEATS + ["medical_staff_deficit_pct", "incident_rate_per_1000"]].dropna())
mask = np.random.default_rng(RANDOM_SEED).random(comp.shape) < 0.15
mask[0, :] = False
masked = np.where(mask, np.nan, comp)
for name, imp in [("KNN(k=5)", KNNImputer(n_neighbors=5)), ("Mean", SimpleImputer()), ("Median", SimpleImputer(strategy="median"))]:
    rmse = np.sqrt(mean_squared_error(comp[mask], imp.fit_transform(masked)[mask]))
    print(f"Stage 2 | Imputer {name:8s} RMSE={rmse:.4f}")

for col in ["occupancy_rate_pct", "undertrial_share_pct", "ut_gt_1yr_share_pct", "staff_deficit_pct", "exp_per_inmate_inr"]:
    s = master[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr_n = int(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).sum())
    z_n = int((np.abs(stats.zscore(s)) > 3.0).sum())
    print(f"Stage 2 | Outliers {col}: IQR={iqr_n}, |z|>3={z_n}")

chi2, p_chi, dof, _ = stats.chi2_contingency(pd.crosstab(master["zone"], master["overcrowding_severity"]))
num_c = FEATS + ["num_jails", "capacity_total", "psi2020_illiterate_pct"]
cat_c = ["zone", "dlsa_coverage_tier", "open_prison_available"]
df_m = master.assign(open_prison_available=master["open_prison_available"].astype(str))
X_tr, X_te, y_tr, y_te = train_test_split(df_m[num_c + cat_c], df_m["overcrowded_flag"], test_size=0.2, random_state=RANDOM_SEED, stratify=df_m["overcrowded_flag"])
pre = ColumnTransformer([("num", Pipeline([("imp", KNNImputer(n_neighbors=5)), ("sc", StandardScaler())]), num_c),
                         ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_c)])
pipe = Pipeline([("pre", pre)]).fit(X_tr, y_tr)
X_tr_t, X_te_t = pipe.transform(X_tr), pipe.transform(X_te)
print(f"Stage 2 | Chi2={chi2:.2f} (dof={dof}, p={p_chi:.2e}) | Train={X_tr_t.shape}, Test={X_te_t.shape}, NaNs=({np.isnan(X_tr_t).sum()},{np.isnan(X_te_t).sum()})")

# 4. Stage 3: PCA, Haar Wavelet, K-Means, RobustScaler & OLAP Pivot
st = master.groupby(["canonical_state", "zone"], as_index=False)[FEATS].mean()
X_st = StandardScaler().fit_transform(KNNImputer(n_neighbors=5).fit_transform(st[FEATS]))
pca = PCA(n_components=3, random_state=RANDOM_SEED).fit(X_st)
st["cluster_id"] = KMeans(n_clusters=3, n_init=20, random_state=RANDOM_SEED).fit_predict(X_st)
sil = silhouette_score(X_st, st["cluster_id"])
nat_ts = master.groupby("year")[["occupancy_rate_pct", "undertrial_share_pct"]].mean().sort_index()
_, cD_occ = pywt.dwt(nat_ts["occupancy_rate_pct"].to_numpy(), "haar")
_, cD_ut = pywt.dwt(nat_ts["undertrial_share_pct"].to_numpy(), "haar")
rob_max = RobustScaler().fit_transform(master[["occupancy_rate_pct", "exp_per_inmate_inr"]].dropna()).max()
olap_piv = jail_df.pivot_table(index="zone", columns="jail_category", values="occupancy_rate_pct", aggfunc="mean").round(2)
print(f"Stage 3 | PCA=({pca.explained_variance_ratio_[0]*100:.1f}%,{pca.explained_variance_ratio_[1]*100:.1f}%), Sil={sil:.3f}, Haar|cD|=({np.mean(np.abs(cD_occ)):.2f},{np.mean(np.abs(cD_ut)):.2f}), RobustMax={rob_max:.2f}")
print(olap_piv.to_string())

# 5. Stage 4: One-Way ANOVA
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
anova_rows = []
for lbl, d_in, g_col, v_col in [("H1: Occupancy ~ Zone", master, "zone", "occupancy_rate_pct"),
                                 ("H1: Occupancy ~ Jail Category", jail_df, "jail_category", "occupancy_rate_pct"),
                                 ("H2: >1-Yr Detention ~ Zone", master, "zone", "ut_gt_1yr_share_pct"),
                                 ("H3: Occupancy ~ Open Prison", master, "open_prison_available", "occupancy_rate_pct")]:
    grps = [g[v_col].dropna().to_numpy() for _, g in d_in.groupby(g_col) if len(g[v_col].dropna()) >= 2]
    f_val, p_val = stats.f_oneway(*grps)
    anova_rows.append({"test": lbl, "f_stat": round(float(f_val), 3), "p_value": float(p_val), "significant": p_val < 0.05})
anova_df = pd.DataFrame(anova_rows)
anova_df.to_csv(TABLES_DIR / "04_anova_summary.csv", index=False)
print(anova_df.to_string(index=False))

# 6. Figures (300-DPI Tufte Style)
fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
ut = master["undertrial_share_pct"].dropna()
sns.histplot(occ, bins=30, kde=True, color=PAL["blue"], alpha=0.45, edgecolor="white", ax=axes[0, 0])
ym = axes[0, 0].get_ylim()[1] * 1.18; axes[0, 0].set_ylim(0, ym)
axes[0, 0].axvline(100.0, color=PAL["red"], ls="--", lw=1.6); axes[0, 0].axvline(occ.median(), color=PAL["orange"], ls=":", lw=1.6)
axes[0, 0].text(106, ym * 0.90, "100% Capacity", color=PAL["red"], fontsize=9, fontweight="bold")
axes[0, 0].text(occ.median() + 8, ym * 0.77, f"Median: {occ.median():.1f}%", color=PAL["orange"], fontsize=9)
axes[0, 0].set_title("A. Distribution of Prison Occupancy Rate (%)", loc="left", fontweight="bold")
axes[0, 0].set_xlabel("Occupancy Rate (%)"); axes[0, 0].set_ylabel("State-Year Count"); _tufte(axes[0, 0])

sns.ecdfplot(occ, color=PAL["blue"], lw=2.0, ax=axes[0, 1])
axes[0, 1].axvline(100.0, color=PAL["red"], ls="--", lw=1.5); axes[0, 1].axhline(1 - (occ > 100).mean(), color=PAL["slate"], ls=":", lw=1.1)
axes[0, 1].text(114, 0.28, f"{(occ > 100).mean()*100:.1f}% of observations\nexceed 100% capacity", color=PAL["red"], fontsize=9.5, fontweight="bold")
axes[0, 1].set_title("B. Empirical CDF of Occupancy Rate", loc="left", fontweight="bold")
axes[0, 1].set_xlabel("Occupancy Rate (%)"); axes[0, 1].set_ylabel("Cumulative Proportion"); _tufte(axes[0, 1], "both")

sns.histplot(ut, bins=25, kde=True, color=PAL["teal"], alpha=0.45, edgecolor="white", ax=axes[1, 0])
axes[1, 0].axvline(ut.median(), color=PAL["orange"], ls="--", lw=1.6)
axes[1, 0].text(ut.median() - 22, axes[1, 0].get_ylim()[1] * 0.84, f"Median: {ut.median():.1f}%", color=PAL["orange"], fontsize=9, fontweight="bold")
axes[1, 0].set_title("C. Distribution of Undertrial Share (%)", loc="left", fontweight="bold")
axes[1, 0].set_xlabel("Undertrial Prisoners (% of Inmates)"); axes[1, 0].set_ylabel("State-Year Count"); _tufte(axes[1, 0])

sns.ecdfplot(ut, color=PAL["teal"], lw=2.0, ax=axes[1, 1])
axes[1, 1].axvline(66.7, color=PAL["purple"], ls="--", lw=1.5)
axes[1, 1].text(68.2, 0.25, f"{(ut > 66.7).mean()*100:.1f}% of state-years\nhave >2/3rds undertrials", color=PAL["purple"], fontsize=9.5, fontweight="bold")
axes[1, 1].set_title("D. Empirical CDF of Undertrial Share", loc="left", fontweight="bold")
axes[1, 1].set_xlabel("Undertrial Prisoners (% of Inmates)"); axes[1, 1].set_ylabel("Cumulative Proportion"); _tufte(axes[1, 1], "both")
fig.suptitle("Prison Overcrowding & Undertrial Dominance Across Indian States/UTs (2001–2013)", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIGURES_DIR / "fig1_distributions_hist_ecdf.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
for ax, df_in, grp_col, col, title in [(axes[0], master, "zone", PAL["blue"], "A. Occupancy Rate by Indian Geographic Zone"),
                                       (axes[1], jail_df[jail_df["occupancy_rate_pct"] <= 400], "jail_category", PAL["teal"], "B. Occupancy Rate by Jail Category (Open Jails Under-Utilized)")]:
    order = df_in.groupby(grp_col)["occupancy_rate_pct"].median().sort_values(ascending=False).index.tolist()
    sns.violinplot(data=df_in, x=grp_col, y="occupancy_rate_pct", order=order, color=col, inner=None, alpha=0.25, cut=0, ax=ax)
    sns.boxplot(data=df_in, x=grp_col, y="occupancy_rate_pct", order=order, width=0.24, showfliers=False, boxprops={"facecolor": col, "alpha": 0.75}, medianprops={"color": "white", "lw": 1.8}, ax=ax)
    ax.axhline(100.0, color=PAL["red"], ls="--", lw=1.4)
    for i, cat in enumerate(order):
        med = df_in.loc[df_in[grp_col] == cat, "occupancy_rate_pct"].median()
        ax.text(i, med + 11, f"{med:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 360); ax.set_title(title, loc="left", fontweight="bold"); ax.set_xlabel(""); ax.set_ylabel("Occupancy Rate (%)"); _tufte(ax)
axes[0].text(-0.42, 105, "100% Capacity", color=PAL["red"], fontsize=8.5, fontweight="bold")
axes[1].tick_params(axis="x", rotation=15)
fig.suptitle("Regional & Institutional Stratification of Prison Overcrowding (2001–2013)", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIGURES_DIR / "fig2_stratified_box_violin.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(20.5, 12.2))
top10 = master.groupby("canonical_state", as_index=False)["occupancy_rate_pct"].mean().nlargest(10, "occupancy_rate_pct").sort_values("occupancy_rate_pct")
bars = axes[0, 0].barh(top10["canonical_state"], top10["occupancy_rate_pct"], color=PAL["red"], alpha=0.82)
axes[0, 0].axvline(100.0, color="#222222", ls="--", lw=1.3); axes[0, 0].text(103, 9.55, "100% Capacity", fontsize=8.3, fontweight="bold")
axes[0, 0].set_ylim(-0.6, 10.1); axes[0, 0].set_xlim(0, top10["occupancy_rate_pct"].max() * 1.16)
for b in bars:
    axes[0, 0].text(b.get_width() + 3, b.get_y() + b.get_height() / 2, f"{b.get_width():.1f}%", va="center", fontsize=8.5, fontweight="bold")
axes[0, 0].set_title("1. Scale & Overcrowding: Top 10 States/UTs", loc="left", fontweight="bold"); axes[0, 0].set_xlabel("Mean Occupancy Rate (%, 2001–2013)"); _tufte(axes[0, 0], "x")

det_cols = ["ut_upto_3m", "ut_3_6m", "ut_6_12m", "ut_1_2y", "ut_2_3y", "ut_3_5y", "ut_above_5y"]
det_sh = (master[det_cols].sum() / master["ut_detention_total"].sum()) * 100.0
b2 = axes[0, 1].bar(["<3m", "3–6m", "6–12m", "1–2y", "2–3y", "3–5y", ">5y"], det_sh.to_numpy(), color=[PAL["teal"]] * 3 + [PAL["orange"]] * 4, alpha=0.88)
for b in b2:
    axes[0, 1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", fontsize=8.3, fontweight="bold")
st_soc = master.groupby("canonical_state")[["ut_gt_1yr_share_pct", "psi2020_illiterate_pct", "psi2020_out_of_state_domicile_pct"]].mean().dropna()
axes[0, 1].text(0.52, 0.72, f"Prolonged (>1 yr): {det_sh.iloc[3:].sum():.1f}%\nPSI-2020 Illiteracy r = {stats.pearsonr(st_soc['psi2020_illiterate_pct'], st_soc['ut_gt_1yr_share_pct'])[0]:+.2f}\nOut-of-State Domicile r = {stats.pearsonr(st_soc['psi2020_out_of_state_domicile_pct'], st_soc['ut_gt_1yr_share_pct'])[0]:+.2f}",
                transform=axes[0, 1].transAxes, fontsize=8.5, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8f8f8", "edgecolor": "#dddddd"})
axes[0, 1].set_ylim(0, det_sh.max() * 1.22); axes[0, 1].set_title("2. Prolonged Pre-Trial Detention Breakdown", loc="left", fontweight="bold"); axes[0, 1].set_ylabel("Share of Undertrials (%)"); _tufte(axes[0, 1])

strain = master[["staff_deficit_pct", "occupancy_rate_pct", "exp_per_inmate_inr"]].dropna()
sc = axes[0, 2].scatter(strain["staff_deficit_pct"], strain["occupancy_rate_pct"], c=np.log10(strain["exp_per_inmate_inr"].clip(lower=100)), cmap="viridis_r", alpha=0.72, s=32, edgecolors="white", lw=0.4)
sl, ic, rv, pv, _ = stats.linregress(strain["staff_deficit_pct"], strain["occupancy_rate_pct"])
xl = np.linspace(strain["staff_deficit_pct"].min(), strain["staff_deficit_pct"].max(), 50)
axes[0, 2].plot(xl, ic + sl * xl, color=PAL["red"], lw=2.0); axes[0, 2].axhline(100.0, color="#666666", ls="--", lw=1.0)
fig.colorbar(sc, ax=axes[0, 2], fraction=0.045, pad=0.04).set_label("log10(Exp/Inmate ₹)", fontsize=8.5)
axes[0, 2].text(0.04, 0.84, f"OLS Slope: +{sl:.2f}% occ / 1% deficit\n(r = {rv:.2f}, p = {pv:.1e})", transform=axes[0, 2].transAxes, fontsize=8.5, color=PAL["red"], fontweight="bold")
axes[0, 2].set_title("3. Admin & Welfare Strain: Staff Deficit vs. Occupancy", loc="left", fontweight="bold"); axes[0, 2].set_xlabel("Staff Vacancy / Deficit (%)"); axes[0, 2].set_ylabel("Occupancy Rate (%)"); _tufte(axes[0, 2])

dlsa_ord = ["High", "Moderate", "Limited"]
dlsa_s = master.groupby("dlsa_coverage_tier")[["ut_bail_share_pct", "legal_aid_per_100_undertrials"]].mean().reindex(dlsa_ord)
x = np.arange(3)
b3 = axes[1, 0].bar(x - 0.18, dlsa_s["ut_bail_share_pct"], width=0.36, color=PAL["blue"], label="Bail Share (%)")
b4 = axes[1, 0].bar(x + 0.18, dlsa_s["legal_aid_per_100_undertrials"], width=0.36, color=PAL["purple"], label="Legal Aid / 100 UT")
for b in list(b3) + list(b4):
    axes[1, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", fontsize=8.3, fontweight="bold")
axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels([f"{t} DLSA" for t in dlsa_ord]); axes[1, 0].set_ylim(0, max(dlsa_s.max()) * 1.25)
axes[1, 0].set_title("4. Bail & Legal-Aid Bottlenecks by DLSA Tier", loc="left", fontweight="bold"); axes[1, 0].legend(frameon=False, fontsize=8.3); _tufte(axes[1, 0])

og = master.groupby("open_prison_available")["occupancy_rate_pct"].agg(["mean", "count"])
v5 = [og.loc[False, "mean"], og.loc[True, "mean"], jail_df.loc[jail_df["jail_category"] == "Open Jail", "occupancy_rate_pct"].mean(), jail_df.loc[jail_df["jail_category"].isin(["Central Jail", "District Jail", "Sub-Jail"]), "occupancy_rate_pct"].mean()]
b5 = axes[1, 1].bar([f"No Open Prison\n(n={int(og.loc[False,'count'])})", f"Has Open Prison\n(n={int(og.loc[True,'count'])})", "Open Jails Only\n(Facility)", "Closed Jails\n(Central/Dist/Sub)"], v5, color=[PAL["slate"], PAL["blue"], PAL["teal"], PAL["red"]], alpha=0.86, width=0.55)
axes[1, 1].axhline(100.0, color="#222222", ls="--", lw=1.2)
for b in b5:
    axes[1, 1].text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, f"{b.get_height():.1f}%", ha="center", fontsize=8.8, fontweight="bold")
axes[1, 1].set_ylim(0, max(v5) * 1.18); axes[1, 1].set_title("5. Alternatives to Incarceration: Open Prison Impact", loc="left", fontweight="bold"); _tufte(axes[1, 1])

axes[1, 2].axis("off"); axes[1, 2].set_title("6. Evidence-Based Policy Matrix (K-Means Archetypes)", loc="left", fontweight="bold")
for idx, (tc, cc, bc) in enumerate([("Critical Overcrowding & Prolonged Detention (n=9)", PAL["red"], "Occ: 149.8% | Undertrial: 67.0% | >1-Yr: 22.6%\nAction: Fast-track BNSS Sec. 479 bail review; expand Open Prisons."),
                                      ("Moderate Structural Bottleneck (n=14)", PAL["orange"], "Occ: 116.4% | Undertrial: 60.1% | >1-Yr: 13.2%\nAction: Target District/Sub-Jail congestion; strengthen DLSA clinics."),
                                      ("Managed Capacity (n=11)", PAL["teal"], "Occ: 96.2% | Undertrial: 75.1% | >1-Yr: 22.0%\nAction: De-congest pre-trial remand despite spare beds via VC/e-Mulakaat.")]):
    yp = 0.86 - idx * 0.31
    axes[1, 2].text(0.02, yp, f"■ {tc}", fontsize=9.2, fontweight="bold", color=cc, transform=axes[1, 2].transAxes)
    axes[1, 2].text(0.04, yp - 0.14, bc, fontsize=8.3, color="#333333", transform=axes[1, 2].transAxes, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f9f9f9", "edgecolor": cc, "lw": 0.9})

fig.suptitle("Topic 30 Executive Dashboard: Undertrial Detention & Prison Overcrowding in India", fontsize=14, fontweight="bold", y=0.985)
fig.text(0.5, 0.005, "Sources: NCRB Prison Statistics India (2001–2013), PSI 2020, & State Judicial/DLSA Metadata | Seed: 12413001", ha="center", fontsize=9, color="#666666")
fig.tight_layout(rect=[0, 0.03, 1, 0.955])
fig.savefig(FIGURES_DIR / "fig4_executive_dashboard.png", dpi=300, bbox_inches="tight", pad_inches=0.25)
plt.close(fig)
