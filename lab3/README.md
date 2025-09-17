# Red Sea Shipping Risk ETL

This project delivers an AI-enhanced ETL pipeline that fuses open-source
reporting with scraped maritime advisories to support Red Sea convoy wargames.
The workflow extracts, cleans, enriches, and simulates incidents to help
analysts gauge operational risk.

## Data Sources

- **GDELT Document API**: near-real-time global media coverage filtered for
  Red Sea maritime security themes.
- **UKMTO Incident Reports**: scraped advisories and incident bulletins from
  the United Kingdom Maritime Trade Operations website.
- **DeepSeek LLM**: provides categorisation, severity scoring, actor tagging,
  and theatre summaries for downstream simulation.

## Repository Layout

```
lab3/
|-- main.py
|-- deepseek_enrichment.py
|-- data/
|   |-- raw/
|   |-- enriched/
|-- examples/
|-- requirements.txt
|-- README.md
|-- DEEPSEEK_USAGE.md
|-- AI_USAGE.md
|-- .gitignore
```

## Getting Started

1. Create and activate a Python 3.12 virtual environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Export your DeepSeek key: `export DEEPSEEK_API_KEY=...` (PowerShell:
   `$Env:DEEPSEEK_API_KEY = '...'`).
4. Optional: store secrets in a `.env` file and load with your shell profile.

## Running the Pipeline

Fetch a 72-hour view bounded to the southern Red Sea and generate
artifacts plus the convoy brief:

```
python main.py --hours 72 --bbox 30,9,46,21 --summary-horizon 72h
```

Outputs include:

- `data/raw/`: raw GDELT pull, UKMTO scrape transcript, merged baseline.
- `data/enriched/`: DeepSeek-enriched incidents, grid risk aggregates,
  simulation runs.
- `examples/convoy_brief_72h.md`: plain-text brief for the selected horizon.

## Simulation Overview

`simulate_convoy_routes` runs a reproducible Monte Carlo model (seeded for
consistency) where higher risk scores elongate ETA distributions and raise
expected damage. Analysts can swap in bespoke logic or extend the simulation
for scenario testing.

## Notes on Compliance

- All AI interactions are isolated in `deepseek_enrichment.py`.
- Pipeline follows PEP 8 (79 columns, explicit docstrings, snake_case).
- Raw data stays in `data/raw/`; enriched and derived analytics in
  `data/enriched/`.
- Incidents use 0.5-degree grid bins encoded as `R{row}C{col}` for reproducibility.
- Documentation captures prompt engineering and AI usage audit trails.
