# Repricing Simulation (Agent-Based Modeling per Mesa)

Agent-based simulation of a 6-month repricing campaign in a Wealth Management Bank.
This project models the complex trade-off between **Profit Uplift** (via fee increases) and **Customer Churn** (attrition due to price shocks).

## 1. Forschungsfrage & Aufbau

**Forschungsfrage:**  
*„Wie beeinflusst die zeitliche Streckung und strukturelle Intensität von Gebührenerhöhungen (Repricing) die kumulierte Churn-Rate und die resultierenden Erträge einer Wealth Management Bank über einen sechsmonatigen Simulationshorizont?“*

**Untersuchte Policies:**
- **Baseline:** Keine Eingriffe, historische Legacy-Preise bleiben bestehen (Kontrolle).
- **Hard Repricing:** Sofortige und vollständige Anpassung aller unterbepreisten Konten auf die Target-Fee-Marge (Schock).
- **Phased Repricing:** Graduelle Anpassung der Gebührenlücke (z.B. Faktor `Gamma = 0.7`), um Kunden nicht in die Abwanderung zu treiben.

**Erwartete Laufzeit:**  
Ca. 30–60 Sekunden je nach Anzahl der konfigurierten Monte-Carlo Iterationen (Standard: 50 Iterationen pro Policy).

## 2. Setup & Installation

Das Projekt verwendet `uv` zur Gewährleistung absoluter Reproduzierbarkeit mittels der beiliegenden `uv.lock`. Die Python-Version `3.14` ist gepinnt.

1. **Install uv** (falls noch nicht vorhanden):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. **Install Dependencies & Sync Virtual Environment**:
   ```bash
   uv sync
   ```

## 3. How to Run (Execution & CLI)

Alle Parameter können direkt als Flags über die CLI im `run_simulation.py` Runner definiert werden. Alternativ greifen die kalibrierten Basis-Standards.
Der Seed wird für deterministische Reproduktionsläufe als Konstante gesetzt (`--seed 42`). Die iterativen Simulationsläufe bauen deterministisch auf diesem Base-Seed auf (z.b. `range(42, 92)` für 50 Iterationen).

**Beispiel-Command (mit allen wesentlichen Flags):**
```bash
uv run run_simulation.py --policy Phased --gamma 0.7 --runs 50 --seed 42
```

**Erweiterte Kommandos (Analysen):**
- **Kalibrierung (Alpha)**: Kalibriert den Basis-Churn auf das realistische Marktniveau (1-3%).
  `uv run run_simulation.py --calibrate-alpha`
- **Sensitivitätsanalyse (OAT Sweep)**:
  `uv run run_simulation.py --oat-sweep`
- **Unit Tests**:
  `uv run pytest tests/`

## 4. Methodik & das Logit-Churn Modell

Die Abwanderungswahrscheinlichkeit basiert auf einer kalibrierten logistischen (Logit-)Funktion.
Die **Standard-Logit-Formel** ($p_0 = \frac{1}{1 + e^{-(\alpha + \beta \cdot \Delta fee)}}$) bildet nur generische Volatilität ab.
Um die im Wealth Management essenzielle Heterogenität abzubilden, wurde die Formel im Modell abgewandelt in:

$$P(Churn_i) = p_0 \cdot S_i \cdot (1 - R_i^2)$$

**Begründung der Abweichung:**
- $S_i$ (Price Sensitivity): Erlaubt, dass trotz gleicher Gebührenerhöhung Kunden höchst unterschiedlich reagieren (individuelle Kaufkraft).
- $(1 - R_i^2)$ (Relationship Strength Quadratic Mitigator): Im Private Banking federt eine jahrelange vertrauensvolle Beraterbeziehung ($R_i \to 1.0$) rationale Preisärgernisse stark ab. Der quadratische Schwund priorisiert dieses Vertrauen überproportional (Kunden verzeihen RMs).

## 5. Artefakte & Determinismus

- **Determinismus**: Belegt. Zwei aufeinanderfolgende Ausführungen mit identischem `--seed 42` (und gleichen Parameter-Flags) produzieren bit-genau denselben Output (verifiziert via Diff-Check).
- **Dateibaum** (ohne temporäre `.venv` / Caches):

```text
.
├── .DS_Store
├── .gitignore
├── .python-version
├── README.md
├── agents.py
├── analysis.ipynb
├── best_practices.md
├── media
│   ├── 1_churn_over_time.png
│   ├── 2_aum_over_time.png
│   ├── 3_revenue_comparison.png
│   ├── 4_oat_heatmap.png
│   └── churn_over_time.png
├── model.py
├── pyproject.toml
├── requirements.txt
├── results
│   └── sample_output.csv
├── run.sh
├── run_simulation.py
├── tests
│   └── test_utils.py
├── utils.py
├── uv.lock
├── verify_env.py
└── visualize_results.py
```
