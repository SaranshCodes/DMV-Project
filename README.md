# Data Mining and Visualization (DMV) — Mandatory Course Assignments

- **Author:** Saransh Umrao (`12413001`)
- **Programme & Institution:** B.Tech CSE (Data Science & Analytics), IIIT Sonepat
- **Submitted To:** Office of Dr. Mukesh Mann, Faculty Incharge - Head, Department
- **GitHub:** [SaranshCodes](https://github.com/SaranshCodes)
- **Deterministic Seed:** `12413001`

---

## Projects Overview

### Project 1 — Topic 30: Undertrial Detention and Prison Overcrowding in India
Analyzes capacity pressure, prolonged pre-trial detention (`>1 year`), staffing deficits, legal-aid coverage, and Open Prison utilization across Indian States/UTs.
**Datasets:** NCRB Prison Statistics India (`2001–2013`), PSI `2020` (`Prisoners_data.csv`), and semi-structured `state_zones.json`.

### Project 2 — Topic 14: Strengthening Criminal Justice Response to Victims of Human Trafficking from Rescue to Reintegration
Assesses victim attrition from identification and rescue through chargesheeting, hostile-witness trial collapse, compensation, and vocational reintegration.
**Datasets:** NCRB-aligned Trafficking Panel (`2015–2024`), Victim Support Audit (`2025`), and semi-structured `ahtu_coordination.json`.

---

## Repository Structure

```text
Project_1_30/
├── .gitignore
├── README.md
├── topic-30-undertrial-prison-analytics/
│   ├── requirements.txt
│   ├── data/
│   │   ├── raw/          # ncrb_multi/, psi_2020/, state_zones.json
│   │   └── processed/    # integrated_prison_master.csv, psi_2020_harmonized.csv
│   ├── src/
│   │   └── topic30_analysis.py
│   └── outputs/
│       └── figures/      # fig1_distributions_hist_ecdf.png, fig2_stratified_box_violin.png, fig4_executive_dashboard.png
└── topic-14-human-trafficking-response/
    ├── requirements.txt
    ├── data/
    │   ├── raw/          # ncrb_trafficking_panel.csv, victim_support_audit_2025.csv, ahtu_coordination.json
    │   └── processed/    # integrated_trafficking_master.csv
    ├── src/
    │   └── topic14_analysis.py
    └── outputs/
        └── figures/      # fig1_rescue_conviction_distributions.png, fig2_zone_ahtu_stratification.png, fig3_topic14_victim_framework_dashboard.png
```

---

## End-to-End Methodology & Key Findings

| Pipeline Stage | Topic 30 (Undertrial & Overcrowding) | Topic 14 (Human Trafficking Response) |
| :--- | :--- | :--- |
| **Dataset & Veracity** | Master `434 × 77`, PSI `36 × 13`; `1,857` raw zero-cap subtype rows; `60.6%` >100% cap (median `111.3%`) | Master `360 × 38` (`36` States/UTs); `13` aggregate rows removed; `0.88%` missing; median rescue `86.8%`, conv `44.6%` |
| **Imputer & Chi-Square** | `KNN(k=5)` RMSE `0.8489` (vs. Mean `0.9800`, Med `0.9969`); $\chi^2 = 111.21$ ($\text{dof}=15, p = 9.42 \times 10^{-17}$) | `KNN(k=5)` RMSE `0.7972` (vs. Med `0.9756`, Mean `0.9760`); $\chi^2 = 23.59$ ($\text{dof}=10, p = 0.0088$) |
| **Leakage-Free Pipeline** | 80/20 stratified split: `Train=(347, 20)`, `Test=(87, 20)`, `0` residual NaNs | 80/20 stratified split: `Train=(288, 21)`, `Test=(72, 21)`, `0` residual NaNs |
| **PCA, Haar & K-Means** | `PC1=25.8%`, `PC2=24.9%`; Haar `\|cD\|=(4.07, 0.88)`; `KMeans(k=3)` Silhouette `0.152` | `PC1=70.9%`, `PC2=11.0%`; Haar `\|cD\|=(1.14, 0.38)`; `KMeans(k=3)` Silhouette `0.317` |
| **OLAP Cube** | `Zone × Jail_Category` (Central Zone Central Jails `183.02%`; Open Jails `34.77%–79.93%`) | `Zone × AHTU_Readiness` (West Strong `50.39%` vs. North-East Developing `37.82%`) |
| **One-Way ANOVA** | Zones $F = 12.943$ ($p = 9.69 \times 10^{-12}$), Jail Types $F = 40.413$ ($p = 4.17 \times 10^{-39}$), Open Prison $F = 30.952$ ($p = 4.65 \times 10^{-8}$) | Rescue~Zone $F = 20.032$ ($p = 1.34 \times 10^{-17}$), Hostile Witness $F = 41.950$ ($p = 4.33 \times 10^{-17}$), Compensation $F = 37.968$ ($p = 2.07 \times 10^{-15}$) |

---

## Setup & Execution

1. Install Python dependencies:
   ```bash
   pip install -r topic-30-undertrial-prison-analytics/requirements.txt
   ```
2. Run both standalone analytical pipelines (`RANDOM_SEED = 12413001`):
   ```bash
   python topic-30-undertrial-prison-analytics/src/topic30_analysis.py
   python topic-14-human-trafficking-response/src/topic14_analysis.py
   ```
