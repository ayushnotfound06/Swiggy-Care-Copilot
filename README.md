# Swiggy Care Copilot

An AI-powered customer support decision-support system built with Python. The project combines refund-risk prediction, customer segmentation, support-ticket classification, policy retrieval using Retrieval-Augmented Generation (RAG), and a tool-using customer-care agent with conversational memory.

All datasets used in this project are synthetic. They imitate a food-delivery support operation and do not contain real Swiggy customer information.

---

## Overview

Swiggy Care Copilot is designed to demonstrate how machine learning and natural language processing can support food-delivery customer-care operations.

The system consists of six connected parts:

| Part | Component | Description |
|---|---|---|
| A | Data preparation | Generates, audits, cleans and transforms synthetic order and ticket data. |
| B | Refund-risk prediction | Segments customers and predicts the probability of an order resulting in a refund. |
| C | Ticket classification | Classifies customer-support messages into relevant categories. |
| D | Policy retrieval (RAG) | Retrieves relevant policy sections and generates answers using a deterministic mock LLM. |
| E | Care agent | Uses tools, conversation memory and decision rules to handle customer-care requests. |
| F | REST API | Exposes the system through a FastAPI application. |

### Key features

- Synthetic food-delivery dataset generation.
- Data cleaning, auditing and feature engineering.
- Customer segmentation using K-Means.
- Refund-risk prediction using machine learning.
- Ticket classification using TF-IDF and a PyTorch MLP.
- Policy retrieval using semantic similarity and keyword matching.
- Tool-using agent with conversational memory.
- FastAPI endpoints for predictions, ticket triage and customer queries.
- Reproducible processing and training pipeline.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python 3.12 |
| Data processing | NumPy, Pandas |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Natural language processing | TF-IDF, Sentence Transformers |
| Retrieval | Cosine similarity, semantic embeddings |
| Backend API | FastAPI, Uvicorn |
| Model persistence | Joblib, Pickle |
| Testing | Python unittest |
| Version control | Git and GitHub |

---

## Repository Structure

```text
Swiggy-Care-Copilot/
│
├── app.py
├── README.md
├── requirements.txt
├── run_all.sh
├── .gitignore
│
├── data/
│   ├── raw/
│   │   ├── orders.csv
│   │   ├── tickets.csv
│   │   └── policies.md
│   │
│   └── processed/
│       ├── orders_clean.csv
│       ├── orders_features.csv
│       ├── orders_model.csv
│       ├── customer_segments.csv
│       ├── policy_store.jsonl
│       └── results_*.json
│
├── models/
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   ├── segmenter.pkl
│   ├── ticket_tfidf_v1.pkl
│   ├── ticket_mlp_v1.pt
│   ├── ticket_labels.json
│   ├── ticket_router.json
│   ├── feature_columns.json
│   └── model_registry.md
│
├── src/
│   ├── generate_data.py
│   ├── data.py
│   ├── eda.py
│   ├── features.py
│   ├── segments.py
│   ├── train.py
│   ├── predict.py
│   ├── embeddings.py
│   ├── text.py
│   ├── rag.py
│   ├── llm.py
│   ├── tools.py
│   ├── memory.py
│   ├── agent.py
│   ├── run_scenarios.py
│   ├── api_log.py
│   └── make_readme.py
│
├── prompts/
│   └── system_prompt.md
│
├── docs/
│   ├── data_audit.md
│   ├── eda_findings.md
│   ├── modelling_report.md
│   ├── text_report.md
│   ├── rag_report.md
│   ├── agent_report.md
│   └── api_log.md
│
├── tests/
│
└── notebooks/
```

Generated files and model artefacts are included because they are required deliverables for this assignment.

---

## Setup

### Prerequisites

- Python 3.12
- Git
- Internet connection for the initial installation and sentence-embedding model download

### 1. Clone the repository

```bash
git clone https://github.com/ayushnotfound06/Swiggy-Care-Copilot.git
cd Swiggy-Care-Copilot
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The sentence-embedding model `all-MiniLM-L6-v2` is downloaded from the public Hugging Face model hub and cached locally when required.

---

## How to Reproduce

The project includes `run_all.sh`, which automates the data-generation, processing, model-training, evaluation, documentation and testing steps.

Run it from the repository root using Bash:

```bash
bash run_all.sh
```

Alternatively, run the individual Python modules in dependency order:

```bash
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.eda
python -m src.segments
python -m src.train
python -m src.text
python -m src.llm
python -m src.rag
python -m src.run_scenarios
python -m src.api_log
python -m src.make_readme
python -m unittest discover -s tests -v
```

The data generator uses a fixed random seed (`2604`) to make synthetic data generation repeatable.

**Note:** Running the pipeline regenerates outputs and may overwrite existing generated files. The committed models, datasets and reports are already provided in this repository.

---

## Running the API

Start the FastAPI server from the repository root:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

The API runs locally.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks API health. |
| POST | `/predict-risk` | Predicts refund risk for an order. |
| POST | `/triage` | Classifies a customer-support ticket. |
| POST | `/ask` | Sends a customer query to the care agent. |

API documentation is available through the FastAPI interactive documentation at `/docs` while the local server is running.

---

## Results Summary

The following results are recorded in the project's evaluation outputs and reports.

| Part | Evaluation | Result |
|---|---|---:|
| B | Refund-risk model | XGBoost (randomized) |
| B | Test ROC AUC | 0.796 |
| B | Test F1 at threshold 0.5 | 0.333 |
| B | Precision at selected risk threshold | 0.382 |
| B | Recall at selected risk threshold | 0.459 |
| B | F1 at selected risk threshold | 0.417 |
| B | Selected risk threshold | 0.20 |
| C | TF-IDF + Logistic Regression macro-F1 | 0.9665 |
| C | Embeddings + MLP macro-F1 | 0.9779 |
| C | Selected ticket-routing classifier | MLP |
| D | Section-based retrieval hit@1 / hit@3 | 10/12 / 11/12 |
| D | Fixed-size retrieval hit@1 / hit@3 | 9/12 / 12/12 |
| D | Keyword baseline hit@1 / hit@3 | 5/12 / 8/12 |
| D | Out-of-scope questions refused | 3/3 |
| E | Agent scenarios matching expected results | 8/8 |

Detailed evaluation results and methodology are documented in the `docs/` directory.

---

## Model Card

### Intended Use

The system is intended as a demonstration of machine-learning-assisted customer-care decision support.

It can help identify potentially high-risk refund orders, classify support tickets, retrieve relevant policies and assist with customer queries.

It is not designed to make final refund or account decisions without human review.

### Data

- All data is synthetic.
- The dataset is generated using `src/generate_data.py`.
- The generated dataset contains 4,000 unique orders, 1,048 customers and 900 tickets.
- The policy handbook contains 12 synthetic policy sections.
- No real Swiggy customer information is used.

### Performance

Model evaluation metrics are provided in the Results Summary and the detailed reports:

- `docs/modelling_report.md`
- `docs/text_report.md`
- `docs/rag_report.md`

### Fairness and Limitations

The refund-risk model includes a fairness evaluation comparing Metro and Tier-2 city groups.

The test-set fairness check found that the share of orders flagged as high risk was 0.110 for Metro customers and 0.193 for Tier-2 customers, a gap of 0.082. The recall gap was 0.052, while the precision gap was 0.147, which was above the report's 0.10 tolerance and is not clearly acceptable.

These results are indicative only because the Tier-2 test group contains just 18 positive refund cases. Further evaluation and threshold or training-weight adjustments would be needed before any real-world use.

Other limitations include:

- Synthetic data cannot represent the full complexity of real food-delivery operations.
- Model performance may change with different data distributions.
- The mock LLM is deterministic and does not have the capabilities of a general-purpose language model.
- Ticket classification is limited to the categories represented in the training dataset.
- Retrieval quality depends on the contents of the policy handbook.

### Human Oversight

High-risk orders should be reviewed by a human care manager before any refund rejection or other consequential decision.

The system is a decision-support tool, not an autonomous refund approval or rejection system.

---

## Monitoring and Retraining

The following signals can be monitored in a future production deployment:

| Signal | Monitoring approach | Example trigger |
|---|---|---|
| Refund rate | Weekly refund percentage | Moves outside 8–14% for two consecutive weeks. |
| Delivery delays | Mean and 90th percentile delay | Mean delay changes by more than 5 minutes. |
| Ticket category distribution | Weekly category proportions | Any category changes by more than 10 percentage points. |
| Model performance | ROC AUC and recall | ROC AUC falls below 0.70. |
| Policy changes | Changes to policy documents | Rebuild the retrieval index and repeat retrieval evaluation. |

These are proposed monitoring rules, not claims that a live monitoring service is currently running.

---

## Versioning

### Files maintained in Git

Git is used for source code, application code, tests, requirements, prompts, policy documents, README files and Markdown reports.

The small synthetic datasets, processed outputs and trained model artefacts are also committed to this repository because they are required for this academic submission and allow the project to be inspected and reproduced.

### Git versus data and model versioning

For a larger production project, DVC or a similar data-and-model versioning system would be more suitable for large raw datasets, frequently changing processed datasets and large model artefacts.

Git would retain the source code and DVC metadata, while the actual large files would be stored in configured remote storage.

A model cannot be reproduced from source code alone. Its result also depends on the exact dataset version, preprocessing steps, train/test split, random seed, library versions and hyperparameters. These must be tracked alongside the model.

---

## Responsible AI Checklist

| Requirement | Status | Evidence |
|---|---|---|
| Data representativeness | Not met | Synthetic data only; cannot represent real customers. |
| Missing data and outliers handled | Met | `docs/data_audit.md`, `src/data.py`. |
| Bias evaluated on all groups | Not met | City-tier evaluation only; other groups need further evaluation. |
| Stability under cross-validation | Met | Cross-validation results in `docs/modelling_report.md`. |
| Explainability | Met | Feature importance and model analysis in `docs/modelling_report.md`. |
| Privacy | Met | Synthetic data; no real customer information or secrets. |
| Human oversight for high-risk decisions | Met | Human-review requirement in the Model Card. |
| Continuous monitoring | Not met | Monitoring signals are proposed but no live monitoring job is implemented. |

---

## Project Scope

This project is an academic demonstration built using synthetic data and free, locally executable tools.

It does not connect to Swiggy's internal systems, process real customer orders or make actual refund decisions.

All machine-learning predictions and generated responses should be interpreted within the limitations of the synthetic dataset and evaluation setup.

---

## License

No separate open-source licence has been declared for this repository. Unless a licence is added, the default copyright rules apply.