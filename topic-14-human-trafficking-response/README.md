# Topic 14: Strengthening Criminal Justice Response to Victims of Human Trafficking

**Author:** Saransh Umrao (`12413001`) · **GitHub:** [SaranshCodes](https://github.com/SaranshCodes) · **Seed:** `12413001`

## Datasets
- **Trafficking Longitudinal Panel (`2015–2024`):** State-year reported cases, victim identification/rescue, chargesheets, trials, convictions, and hostile witnesses (`data/raw/ncrb_trafficking_panel.csv`).
- **Victim Support & Legal Audit (`2025`):** Legal aid, in-camera trial compliance, compensation, shelter beds, and vocational reintegration (`data/raw/victim_support_audit_2025.csv`).
- **AHTU Coordination Metadata:** Functional AHTUs, agency sync scores, and interstate SOPs (`data/raw/ahtu_coordination.json`), integrated into `data/processed/integrated_trafficking_master.csv` (`360 × 38`).

## Run
```bash
pip install -r requirements.txt
python src/topic14_analysis.py
```
