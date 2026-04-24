"""
LexiScan Auto - Week 3: Rule-Based Validation & Post-Processing
----------------------------------------------------------------
Maximizes precision after NER extraction by applying:
  1. Entity normalization   — standardize formats (dates → ISO 8601)
  2. Heuristic constraints  — logical sanity checks
  3. Regex boosters         — catch entities the NER model missed
  4. Conflict resolution    — handle overlapping or contradictory extractions

Key validation rule:
  "The Termination Date cannot precede the Effective Date"

This layer is critical: NER gives us candidates, rules make them trustworthy.
"""

import re
from datetime import datetime, date
from dataclasses import dataclass, field
from typing import Optional
from dateutil import parser as dateutil_parser


# ── Entity Data Classes ───────────────────────────────────────────────────────

@dataclass
class ExtractedEntity:
    """A single extracted entity from a legal document."""
    label: str           # PARTY, DATE, AMOUNT, JURISDICTION
    text: str            # Raw extracted text
    normalized: str      # Cleaned/standardized version
    source: str          # "ner", "regex", or "heuristic"
    confidence: float    # 0.0 – 1.0
    start_char: int = -1
    end_char: int = -1


@dataclass
class ContractEntities:
    """
    Structured container for all entities extracted from one contract.
    This is the final JSON-serializable output of the pipeline.
    """
    file_name: str
    parties: list[str] = field(default_factory=list)
    effective_date: Optional[str] = None      # ISO 8601
    termination_date: Optional[str] = None    # ISO 8601
    other_dates: list[str] = field(default_factory=list)
    amounts: list[str] = field(default_factory=list)
    jurisdiction: Optional[str] = None
    validation_warnings: list[str] = field(default_factory=list)
    raw_entities: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "file_name": self.file_name,
            "parties": self.parties,
            "effective_date": self.effective_date,
            "termination_date": self.termination_date,
            "other_dates": self.other_dates,
            "monetary_amounts": self.amounts,
            "jurisdiction": self.jurisdiction,
            "validation_warnings": self.validation_warnings,
        }


# ── Regex Booster ─────────────────────────────────────────────────────────────

class RegexEntityBooster:
    """
    Catches structured entities using patterns — a safety net
    for anything the NER model missed.

    Especially useful for:
    - Highly formatted monetary amounts ($1,234,567.89)
    - Standard date formats (January 1, 2024 / 01/01/2024)
    - Jurisdiction mentions ("governed by the laws of...")
    """

    PATTERNS = {
        "AMOUNT": [
            # $1,234,567.89 or USD 1,234,567
            r"\$\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?",
            r"USD\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?",
            r"\d{1,3}(?:,\d{3})*(?:\.\d{2})?\s?(?:USD|EUR|GBP|INR)",
        ],
        "DATE": [
            # January 1, 2024
            r"\b(?:January|February|March|April|May|June|July|August|"
            r"September|October|November|December)\s+\d{1,2},?\s+\d{4}\b",
            # 01/01/2024 or 2024-01-01
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
            r"\b\d{4}-\d{2}-\d{2}\b",
        ],
        "JURISDICTION": [
            r"(?:governed by|subject to|in accordance with) the laws? of "
            r"(?:the )?([A-Z][a-zA-Z\s]+?)(?:\.|,|;)",
            r"courts? of (?:the )?([A-Z][a-zA-Z\s]+?)(?:\.|,|;)",
        ]
    }

    def extract(self, text: str) -> list[ExtractedEntity]:
        entities = []
        for label, pattern_list in self.PATTERNS.items():
            for pattern in pattern_list:
                for match in re.finditer(pattern, text):
                    entities.append(ExtractedEntity(
                        label=label,
                        text=match.group(0),
                        normalized=match.group(0).strip(),
                        source="regex",
                        confidence=0.85,
                        start_char=match.start(),
                        end_char=match.end()
                    ))
        return entities


# ── Date Normalizer ───────────────────────────────────────────────────────────

class DateNormalizer:
    """
    Converts all extracted date strings to ISO 8601 (YYYY-MM-DD).
    Handles ambiguous formats using context (e.g., prefers MDY for US legal docs).
    """

    def normalize(self, date_text: str) -> Optional[str]:
        """
        Attempt to parse and normalize a date string.
        Returns ISO 8601 string or None if unparseable.
        """
        date_text = date_text.strip()
        if not date_text:
            return None

        try:
            # dateutil is very tolerant of varied formats
            parsed: datetime = dateutil_parser.parse(
                date_text, dayfirst=False, yearfirst=False
            )
            return parsed.strftime("%Y-%m-%d")
        except (ValueError, OverflowError):
            return None

    def to_date(self, iso_string: str) -> Optional[date]:
        """Convert ISO 8601 string to date object for comparison."""
        try:
            return datetime.strptime(iso_string, "%Y-%m-%d").date()
        except (ValueError, TypeError):
            return None


# ── Entity Validator ──────────────────────────────────────────────────────────

class EntityValidator:
    """
    Week 3 core: applies heuristic constraints and logical rules
    to catch illogical extractions.

    Rules:
    1. Termination Date must be AFTER Effective Date
    2. Monetary amounts must be positive
    3. Jurisdiction must be a recognizable legal entity
    4. Duplicate party names should be deduplicated
    """

    KNOWN_JURISDICTIONS = {
        "california", "new york", "texas", "florida", "delaware",
        "england", "wales", "scotland", "singapore", "hong kong",
        "india", "australia", "canada", "germany", "france",
        "united states", "united kingdom", "european union"
    }

    def __init__(self):
        self.date_normalizer = DateNormalizer()

    def validate(self, contract: ContractEntities) -> ContractEntities:
        """Apply all validation rules to a ContractEntities object."""
        self._validate_dates(contract)
        self._validate_amounts(contract)
        self._validate_jurisdiction(contract)
        self._deduplicate_parties(contract)
        return contract

    def _validate_dates(self, contract: ContractEntities) -> None:
        """Rule: Termination Date cannot precede Effective Date."""
        if not (contract.effective_date and contract.termination_date):
            return

        eff = self.date_normalizer.to_date(contract.effective_date)
        term = self.date_normalizer.to_date(contract.termination_date)

        if eff and term:
            if term < eff:
                warning = (
                    f"DATE CONFLICT: Termination date ({contract.termination_date}) "
                    f"precedes Effective date ({contract.effective_date}). "
                    f"Manual review required."
                )
                contract.validation_warnings.append(warning)
                print(f"[Validator] ⚠️  {warning}")

            if eff == term:
                warning = (
                    f"DATE WARNING: Effective date and Termination date are identical "
                    f"({contract.effective_date}). Unusual — verify contract."
                )
                contract.validation_warnings.append(warning)

    def _validate_amounts(self, contract: ContractEntities) -> None:
        """Check for zero or negative monetary amounts — likely extraction errors."""
        cleaned_amounts = []
        for amount_str in contract.amounts:
            digits = re.sub(r"[^\d.]", "", amount_str)
            try:
                value = float(digits)
                if value <= 0:
                    contract.validation_warnings.append(
                        f"AMOUNT WARNING: Non-positive amount detected: '{amount_str}'"
                    )
                else:
                    cleaned_amounts.append(amount_str)
            except ValueError:
                cleaned_amounts.append(amount_str)  # Keep if can't parse
        contract.amounts = cleaned_amounts

    def _validate_jurisdiction(self, contract: ContractEntities) -> None:
        """Check if extracted jurisdiction is a recognizable legal entity."""
        if not contract.jurisdiction:
            return
        jur_lower = contract.jurisdiction.lower().strip()
        if not any(known in jur_lower for known in self.KNOWN_JURISDICTIONS):
            contract.validation_warnings.append(
                f"JURISDICTION WARNING: Unrecognized jurisdiction: '{contract.jurisdiction}'. "
                f"Manual verification recommended."
            )

    def _deduplicate_parties(self, contract: ContractEntities) -> None:
        """Remove duplicate party names (case-insensitive)."""
        seen = set()
        unique_parties = []
        for party in contract.parties:
            key = re.sub(r"\s+", " ", party.lower().strip())
            if key not in seen:
                seen.add(key)
                unique_parties.append(party)
        contract.parties = unique_parties


# ── Full Post-Processing Pipeline ─────────────────────────────────────────────

class PostProcessor:
    """
    Combines NER output + regex boosters + validation into
    a clean ContractEntities object.
    """

    EFFECTIVE_DATE_PATTERNS = [
        r"(?:effective|commencement|start)\s+date[:\s]+([A-Za-z0-9,\s/\-]+)",
        r"effective\s+as\s+of\s+([A-Za-z0-9,\s/\-]+)",
    ]
    TERMINATION_DATE_PATTERNS = [
        r"(?:termination|expiry|expiration|end)\s+date[:\s]+([A-Za-z0-9,\s/\-]+)",
        r"(?:terminate|expire)\s+on\s+([A-Za-z0-9,\s/\-]+)",
    ]

    def __init__(self):
        self.booster = RegexEntityBooster()
        self.normalizer = DateNormalizer()
        self.validator = EntityValidator()

    def process(
        self,
        file_name: str,
        text: str,
        ner_entities: list[ExtractedEntity]
    ) -> ContractEntities:
        """
        Full post-processing pipeline.
        Merges NER + regex results → validates → returns structured output.
        """
        # 1. Boost with regex
        regex_entities = self.booster.extract(text)

        # 2. Merge all entities
        all_entities = ner_entities + regex_entities

        # 3. Build structured contract object
        contract = ContractEntities(file_name=file_name)

        for ent in all_entities:
            if ent.label == "PARTY":
                contract.parties.append(ent.text)

            elif ent.label == "DATE":
                # Try to classify date type using context
                normalized = self.normalizer.normalize(ent.text)
                if not normalized:
                    continue

                # Check surrounding text for date type hints
                context = text[max(0, ent.start_char-50):ent.start_char].lower()
                if any(kw in context for kw in ["effective", "commence", "start"]):
                    contract.effective_date = normalized
                elif any(kw in context for kw in ["terminat", "expir", "end"]):
                    contract.termination_date = normalized
                else:
                    contract.other_dates.append(normalized)

            elif ent.label == "AMOUNT":
                contract.amounts.append(ent.normalized)

            elif ent.label == "JURISDICTION":
                contract.jurisdiction = ent.text

        # 4. Try regex fallback for effective/termination dates
        if not contract.effective_date:
            contract.effective_date = self._regex_date(text, self.EFFECTIVE_DATE_PATTERNS)
        if not contract.termination_date:
            contract.termination_date = self._regex_date(text, self.TERMINATION_DATE_PATTERNS)

        # 5. Validate all extracted data
        self.validator.validate(contract)

        return contract

    def _regex_date(self, text: str, patterns: list[str]) -> Optional[str]:
        """Extract and normalize a date using regex patterns."""
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                normalized = self.normalizer.normalize(match.group(1).strip())
                if normalized:
                    return normalized
        return None


if __name__ == "__main__":
    # Quick smoke test
    sample_text = """
    SERVICE AGREEMENT

    This Agreement is entered into as of January 15, 2024 ("Effective Date"),
    by and between Acme Corporation ("Party A") and Beta Technologies Ltd ("Party B").

    The total value of services is USD 150,000.00.
    This agreement shall terminate on December 31, 2024.
    This Agreement shall be governed by the laws of California.
    """

    processor = PostProcessor()
    result = processor.process(
        file_name="sample_contract.pdf",
        text=sample_text,
        ner_entities=[]  # NER model output would go here
    )

    import json
    print("\n[Result] Extracted Entities:")
    print(json.dumps(result.to_dict(), indent=2))
