# 📦 Vendor Invoice Intelligence System

> Freight cost prediction, suspicious invoice flagging and LLM-powered invoice analysis in a single Streamlit app.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-black)

---

## 📌 Overview

Manual invoice review is slow, and unusual charges are easy to miss. This project helps procurement and finance teams to:

- **Forecast freight cost** from the invoice value
- **Flag invoices** that need manual approval
- **Understand why** an invoice was flagged, in plain language
- **Extract data** from invoice PDFs
- **Query invoice data** in natural language

---

## ✨ Features

| Feature | What it does |
|---|---|
| 🚚 Freight Prediction | Estimates freight charge using a regression model |
| 🚨 Invoice Flagging | Classifies an invoice as safe or needing manual approval |
| 🧠 Explainable Flags | Combines PO lookup, a rule engine and the risk model; a Groq LLM explains the result |
| 📄 Upload Invoice | Extracts invoice fields from a PDF |
| 💬 Ask Your Data | Answers questions through Groq tool calling over a fixed set of safe analytics functions |

---

## 🏗️ How It Works

```mermaid
flowchart LR
    A[Invoice / PO number] --> B[PO lookup]
    B --> C[Rule engine]
    B --> D[Random Forest risk model]
    C --> E[Groq LLM explanation]
    D --> E
    E --> F[Streamlit UI]

    Q[Natural-language question] --> T[Groq tool calling]
    T --> S[Safe analytics functions]
    S --> F
```

---

## 📊 Results

Models were trained on about 1,109 records.

### Freight Cost Prediction (input: `Dollars`, target: `Freight`)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Linear Regression** ✅ | **24.11** | **124.72** | **96.99%** |
| Random Forest | 26.13 | 134.79 | 96.48% |
| Decision Tree | 32.97 | 150.31 | 95.63% |

### Invoice Flagging (Random Forest Classifier)

| Accuracy | Precision (flagged class) | F1-Score |
|---|---|---|
| 89% | 96% | 0.88 |

**Input features:** `invoice_quantity`, `invoice_dollars`, `Freight`, `total_item_quantity`, `total_item_dollars`  
**Target:** `flag_invoice` (0 = Normal, 1 = Flagged)

### PDF Extraction

| Test set (synthetic invoices) | Invoices | Layouts | Field accuracy |
|---|---|---|---|
| Clean layouts | 30 | 5 | 100% |
| Hard layouts | 30 | 5 | 100% |

> These results are on synthetic invoices. Accuracy on real-world or scanned invoices may be lower.

---

## 🛠️ Tech Stack

- **Language:** Python
- **ML:** scikit-learn, pandas, NumPy, joblib
- **LLM:** Groq API (explanations, tool calling)
- **App:** Streamlit, Plotly

---

## ⚙️ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ayushiagg24/intelligence-system.git
cd intelligence-system
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your Groq API key

Get a key from [console.groq.com](https://console.groq.com) and create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
```

Optional: `GROQ_MODEL` (default `llama-3.3-70b-versatile`).

### 5. Add the database

The SQLite database is not included in this repository. Place it at `data/inventory.db`. It needs the `purchases` and `vendor_invoice` tables. PO lookup and Ask Your Data also accept a custom path through the `INVENTORY_DB` environment variable.

### 6. Run the app

```bash
streamlit run app.py
```

---

## 🔮 Future Scope

- Evaluate PDF extraction on real and scanned invoices
- Add more freight features (weight, vendor location, shipping mode)
- Expose the models through a REST API
- Integrate with ERP systems

---

## 👥 Authors

**Ayushi Agrawal** & **Kanishka Dabas**  
B.Tech Information Technology, J.C. Bose University of Science and Technology, YMCA Faridabad

---

## 📜 License

Submitted as part of the B.Tech curriculum. For academic use only.
