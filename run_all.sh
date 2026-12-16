#!/usr/bin/env bash
# Regenerates every data file, model and report, in dependency order. Run from the repository root.
set -euo pipefail
pip install -r requirements.txt
python src/generate_data.py          # data/raw (identical every run: seed 2604)
python -m src.data                   # Part A: audit + orders_clean.csv
python -m src.features               # Part A: orders_features.csv
python -m src.eda                    # Part A: eda_findings.md
python -m src.segments               # Part B: segments + orders_model.csv
python -m src.train                  # Part B: models, thresholds, modelling_report.md
python -m src.text                   # Part C: ticket classifiers, text_report.md
python -m src.llm                    # Part D: prompts/system_prompt.md
python -m src.rag                    # Part D: rag_report.md, sets MIN_SCORE
python -m src.run_scenarios          # Part E: agent_report.md
python -m src.api_log                # Part F: starts uvicorn locally, writes api_log.md
python -m src.make_readme            # Part F: fills README results + versions
python -m unittest discover -s tests -v
