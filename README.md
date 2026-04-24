# LexiScan Auto ⚖️
**Automated Legal Entity Extractor** | Infotact Solutions — Q4 2025

> Processes thousands of PDF contracts daily. Extracts Party Names, Effective Dates, Termination Dates, Monetary Amounts, and Jurisdiction using a custom NER model + OCR pipeline.

---

## Project Structure

```
lexiscan_auto/
├── data/
│   ├── raw_pdfs/               # Input PDF contracts (place here)
│   ├── processed_text/         # OCR output text files (auto-generated)
│   └── annotated/              # Doccano/Prodigy JSONL annotation files
├── models/
│   ├── spacy_ner/              # Trained spaCy NER model directory
│   └── bilstm_ner.keras        # (Optional) Bi-LSTM model
├── notebooks/                  # EDA only
├── src/
│   ├── ocr/
│   │   └── ocr_pipeline.py     # Week 1: PDF → Clean Text
│   ├── ner/
│   │   └── ner_model.py        # Week 2: NER Model Training (spaCy + Bi-LSTM)
│   ├── validation/
│   │   └── post_processor.py   # Week 3: Rules, Validation, Normalization
│   └── api/
│       └── app.py              # Week 4: Flask REST API
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd lexiscan_auto

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Download spaCy base model
python -m spacy download en_core_web_sm

# 5. Install Tesseract OCR (system-level)
# Ubuntu/Debian: sudo apt-get install tesseract-ocr
# macOS:         brew install tesseract
# Windows:       https://github.com/UB-Mannheim/tesseract/wiki
```

---

## Running the Pipeline

### Week 1 — OCR (PDF → Text)
```bash
# Place PDFs in data/raw_pdfs/, then:
python src/ocr/ocr_pipeline.py
# Output: data/processed_text/*.txt
```

### Week 2 — Train NER Model
```bash
# Requires annotated JSONL at data/annotated/contracts.jsonl
python src/ner/ner_model.py
# Output: models/spacy_ner/
```

### Week 3 — Post-Processing Smoke Test
```bash
python src/validation/post_processor.py
# Runs on built-in sample contract — shows extracted JSON
```

### Week 4 — Run API (local)
```bash
python src/api/app.py
# API at http://localhost:5001
```

### Week 4 — Run API (Docker)
```bash
docker-compose up --build
# API at http://localhost:5001
```

---

## API Usage

### Health Check
```bash
curl http://localhost:5001/health
```

### Extract Entities from PDF
```bash
curl -X POST http://localhost:5001/extract \
     -F "file=@my_contract.pdf"
```

### Extract from Raw Text (for testing)
```bash
curl -X POST http://localhost:5001/extract/text \
     -H "Content-Type: application/json" \
     -d '{"text": "This Agreement between Acme Corp and Beta Ltd...", "file_name": "test"}'
```

### Example Response
```json
{
  "file_name": "service_agreement.pdf",
  "parties": ["Acme Corporation", "Beta Technologies Ltd"],
  "effective_date": "2024-01-15",
  "termination_date": "2024-12-31",
  "other_dates": ["2024-03-01"],
  "monetary_amounts": ["USD 150,000.00", "$25,000.00"],
  "jurisdiction": "California",
  "validation_warnings": [],
  "processing": {
    "pages": 12,
    "ocr_avg_confidence": 96.8,
    "total_entities_found": 14,
    "text_length_chars": 18420
  }
}
```

---

## Annotation Guide (Week 1)

Use [Doccano](https://doccano.herokuapp.com/) or [Prodigy](https://prodi.gy/) to annotate contracts. Export as JSONL:

```json
{"text": "This Agreement is between Acme Corp and Beta Ltd...", "entities": [[29, 37, "PARTY"], [42, 50, "PARTY"]]}
```

**Labels to annotate:**

| Label | Example |
|---|---|
| `PARTY` | "Acme Corporation", "Beta Technologies Ltd" |
| `DATE` | "January 15, 2024", "2024-01-15" |
| `AMOUNT` | "$150,000.00", "USD 25,000" |
| `JURISDICTION` | "California", "New York", "England and Wales" |

---

## Key Concepts

| Concept | Why It Matters |
|---|---|
| **Hybrid OCR** | Uses fast native extraction first; falls back to Tesseract for scanned pages only |
| **IOB2 Tagging** | B-PARTY, I-PARTY = beginning/inside of entity span |
| **Bi-LSTM** | Reads context in both directions — crucial for multi-word legal entities |
| **Date Validation Rule** | Termination Date cannot precede Effective Date — catches OCR errors |
| **Regex Booster** | Safety net for structured entities (amounts, standard dates) the NER might miss |
| **Docker** | Bundles Tesseract + model + code — runs identically on any machine |
