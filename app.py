"""
LexiScan Auto - Week 4: Dockerized Flask API
---------------------------------------------
Accepts a PDF file → runs full pipeline → returns structured JSON.

POST /extract
  Input:  Multipart PDF file upload
  Output: JSON with all extracted legal entities

Run locally:  python src/api/app.py
Run in Docker: docker-compose up
"""

import json
import tempfile
import traceback
from pathlib import Path

import spacy
from flask import Flask, request, jsonify

# Import our pipeline modules
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from ocr_pipeline import OCRPipeline
from post_processor import PostProcessor, ExtractedEntity

app = Flask(__name__)

# ── Model Loading ─────────────────────────────────────────────────────────────
SPACY_MODEL_PATH = "models/spacy_ner"

try:
    nlp_ner = spacy.load(SPACY_MODEL_PATH)
    print(f"[API] spaCy NER model loaded from {SPACY_MODEL_PATH}")
except Exception as e:
    print(f"[API] Warning: Could not load NER model ({e}). Using regex-only mode.")
    nlp_ner = None

ocr_pipeline = OCRPipeline(dpi=300)
post_processor = PostProcessor()
print("[API] LexiScan Auto is ready.")


# ── Helpers ───────────────────────────────────────────────────────────────────

def run_ner(text: str) -> list[ExtractedEntity]:
    """Run spaCy NER on text and return ExtractedEntity objects."""
    if nlp_ner is None:
        return []

    entities = []
    doc = nlp_ner(text[:100000])  # Limit to 100k chars to avoid memory issues
    for ent in doc.ents:
        entities.append(ExtractedEntity(
            label=ent.label_,
            text=ent.text,
            normalized=ent.text.strip(),
            source="ner",
            confidence=0.9,
            start_char=ent.start_char,
            end_char=ent.end_char
        ))
    return entities


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "LexiScan Auto v1.0",
        "ner_model": "loaded" if nlp_ner else "not loaded (regex-only mode)"
    }), 200


@app.route("/extract", methods=["POST"])
def extract():
    """
    Main extraction endpoint.

    Usage:
      curl -X POST http://localhost:5001/extract \
           -F "file=@contract.pdf"

    Returns:
    {
      "file_name": "contract.pdf",
      "parties": ["Acme Corp", "Beta Ltd"],
      "effective_date": "2024-01-15",
      "termination_date": "2024-12-31",
      "monetary_amounts": ["USD 150,000.00"],
      "jurisdiction": "California",
      "validation_warnings": [],
      "processing": {
        "pages": 5,
        "ocr_confidence": 97.4,
        "entities_found": 8
      }
    }
    """
    # 1. Validate upload
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Use multipart form with 'file' field."}), 400

    uploaded_file = request.files["file"]
    if not uploaded_file.filename:
        return jsonify({"error": "Empty filename."}), 400
    if not uploaded_file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are accepted."}), 415

    # 2. Save to temp file and process
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        uploaded_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        # Step 1: OCR
        doc_result = ocr_pipeline.process_pdf(tmp_path)
        full_text = doc_result.full_text

        if not full_text.strip():
            return jsonify({"error": "Could not extract text from PDF. File may be corrupted."}), 422

        # Step 2: NER
        ner_entities = run_ner(full_text)

        # Step 3: Post-processing + validation
        contract = post_processor.process(
            file_name=uploaded_file.filename,
            text=full_text,
            ner_entities=ner_entities
        )

        # Build response
        result = contract.to_dict()
        result["processing"] = {
            "pages": doc_result.total_pages,
            "ocr_avg_confidence": round(doc_result.avg_confidence, 1),
            "total_entities_found": len(ner_entities),
            "text_length_chars": len(full_text)
        }

        return jsonify(result), 200

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500

    finally:
        Path(tmp_path).unlink(missing_ok=True)  # Clean up temp file


@app.route("/extract/text", methods=["POST"])
def extract_from_text():
    """
    Alternative endpoint: accepts raw text instead of a PDF.
    Useful for testing the NER + validation pipeline directly.

    Body: {"text": "This Agreement is between...", "file_name": "test.pdf"}
    """
    body = request.get_json(force=True)
    if not body or "text" not in body:
        return jsonify({"error": "Request body must contain 'text' field."}), 400

    text = body["text"]
    file_name = body.get("file_name", "direct_input.txt")

    ner_entities = run_ner(text)
    contract = post_processor.process(
        file_name=file_name,
        text=text,
        ner_entities=ner_entities
    )

    return jsonify(contract.to_dict()), 200


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
