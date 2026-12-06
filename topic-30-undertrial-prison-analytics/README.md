# Topic 30: Undertrial Detention and Prison Overcrowding in India

**Author:** Saransh Umrao (`12413001`) · **GitHub:** [SaranshCodes](https://github.com/SaranshCodes) · **Seed:** `12413001`

## Datasets
- **NCRB Prison Statistics India (`2001–2013`):** Multi-table capacity, inmate composition, undertrial detention periods, staffing, expenditure, and releases (`data/raw/ncrb_multi/`).
- **PSI 2020 Cross-Sectional Profile:** Prisoner education, domicile, age, gender, and IPC offence categories across 36 States/UTs (`data/raw/psi_2020/Prisoners_data.csv`).
- **Regional Metadata:** Geographic zones, High Court benches, DLSA coverage, and Open Prison availability (`data/raw/state_zones.json`), integrated into `data/processed/integrated_prison_master.csv` (`434 × 77`).

## Run
```bash
pip install -r requirements.txt
python src/topic30_analysis.py
```
