"""
pii_file_redactor.py
====================
File-level PII redaction layer — sits on top of the text-level
detection/anonymization pipeline and writes back a clean, structurally
intact output file for every supported format.
"""

from __future__ import annotations

import logging
import shutil
import re
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import fitz                          # PyMuPDF
import numpy as np
import pdfplumber
import spacy
import torch
from bs4 import BeautifulSoup
from docx import Document
from openpyxl import load_workbook
from PIL import Image
from pptx import Presentation
from gliner import GLiNER
from paddleocr import PaddleOCR
import easyocr

from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, EntityRecognizer, RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Verhoeff / Checksum Tables
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {
    ".txt", ".html", ".docx", ".pptx",
    ".xlsx", ".pdf",
    ".png", ".jpg", ".jpeg", ".bmp", ".tiff",
}

ALL_ENTITIES = [
    "AADHAAR_NUMBER",
    "PAN_NUMBER",
    "PASSPORT",
    "DL",
    "PHONE_NUMBER",
    "PERSON",
    "LOCATION",
    "ORGANIZATION",
    "EMAIL_ADDRESS",
    "DATE_OF_BIRTH",
    "CREDIT_CARD",
    "IFSC_NUMBER",
    "BANK_ACCOUNT_NUMBER",
    "IN_PINCODE",
    "VOTER_ID",
    "PASSWORD",
    "UPI_ID",
    "GST_NUMBER",
    "VEHICLE_NUMBER"
]

VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
]

VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]
]

def validate_verhoeff(num_str: str) -> bool:
    """Validate Verhoeff checksum (used for Aadhaar)."""
    try:
        clean_num = re.sub(r"[\s-]", "", num_str)
        if not clean_num.isdigit() or len(clean_num) != 12:
            return False
        if clean_num[0] in ['0', '1']:
            return False
        c = 0
        for i, item in enumerate(reversed(clean_num)):
            c = VERHOEFF_D[c][VERHOEFF_P[i % 8][int(item)]]
        return c == 0
    except Exception:
        return False

# --- Custom Presidio Recognizers for Checksums & Validators ---

class AadhaarRecognizer(EntityRecognizer):
    def __init__(self):
        super().__init__(
            supported_entities=["AADHAAR_NUMBER"],
            name="AadhaarRecognizer",
            supported_language="en"
        )
        self.regex = re.compile(r"\b[2-9][0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b")

    def load(self) -> None:
        pass

    def analyze(self, text: str, entities: List[str], nlp_artifacts=None) -> List[RecognizerResult]:
        results = []
        if "AADHAAR_NUMBER" not in entities:
            return results
        
        for match in self.regex.finditer(text):
            val = match.group()
            passes_checksum = validate_verhoeff(val)
            
            # Context check (makes sure we don't miss mock Aadhaar numbers in tests)
            context_window = text[max(0, match.start() - 45):min(len(text), match.end() + 45)].lower()
            has_context = any(kw in context_window for kw in ["aadhaar", "aadhar", "uidai", "card", "proof", "identity", "number"])
            
            if passes_checksum or has_context:
                results.append(
                    RecognizerResult(
                        entity_type="AADHAAR_NUMBER",
                        start=match.start(),
                        end=match.end(),
                        score=0.95 if passes_checksum else 0.75
                    )
                )
        return results

class PanRecognizer(EntityRecognizer):
    def __init__(self):
        super().__init__(
            supported_entities=["PAN_NUMBER"],
            name="PanRecognizer",
            supported_language="en"
        )
        self.regex = re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b")

    def load(self) -> None:
        pass

    def analyze(self, text: str, entities: List[str], nlp_artifacts=None) -> List[RecognizerResult]:
        results = []
        if "PAN_NUMBER" not in entities:
            return results
            
        for match in self.regex.finditer(text):
            val = match.group().upper()
            valid_holder_types = {'P', 'C', 'H', 'F', 'A', 'T', 'B', 'L', 'J', 'G'}
            is_valid_structure = val[3] in valid_holder_types
            
            context_window = text[max(0, match.start() - 45):min(len(text), match.end() + 45)].lower()
            has_context = any(kw in context_window for kw in ["pan", "income tax", "permanent account", "card", "number"])
            
            if is_valid_structure or has_context:
                results.append(
                    RecognizerResult(
                        entity_type="PAN_NUMBER",
                        start=match.start(),
                        end=match.end(),
                        score=0.95 if is_valid_structure else 0.75
                    )
                )
        return results

# ---------------------------------------------------------------------------
# Data transfer objects
# ---------------------------------------------------------------------------
@dataclass
class RedactionReport:
    """Summary of what was redacted from a single file."""
    input_path: str
    output_path: str
    total_redactions: int = 0
    entity_counts: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def record(self, entity_type: str) -> None:
        self.total_redactions += 1
        self.entity_counts[entity_type] = self.entity_counts.get(entity_type, 0) + 1

    def __str__(self) -> str:
        lines = [
            f"Input  : {self.input_path}",
            f"Output : {self.output_path}",
            f"Total  : {self.total_redactions} redaction(s)",
        ]
        for entity, count in sorted(self.entity_counts.items()):
            lines.append(f"  {entity:<25} {count}")
        if self.warnings:
            lines.append("Warnings:")
            for w in self.warnings:
                lines.append(f"  ⚠  {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# PII detection + anonymisation engine (singleton wrapper)
# ---------------------------------------------------------------------------
class PresidioEngine:
    """
    Wraps Presidio Analyzer + Anonymizer with GLiNER, Spacy, and India-specific custom
    recognizers pre-registered.
    """

    def __init__(self) -> None:
        self._analyzer = AnalyzerEngine()
        self._anonymizer = AnonymizerEngine()
        self._spacy = spacy.load("en_core_web_lg")
        
        # Determine GPU/CPU device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize GLiNER on GPU/CPU
        logger.info(f"Loading GLiNER-medium-v2.1 on {self.device}...")
        self._gliner = GLiNER.from_pretrained("urchade/gliner_medium-v2.1").to(self.device)
        
        # Remove default SpacyRecognizer to prevent conflicts and NER duplication
        self._analyzer.registry.remove_recognizer("SpacyRecognizer")
        self._register_custom_recognizers()
        self._operators = self._build_operators()

    def _analyze_gliner(self, text: str) -> List[RecognizerResult]:
        """Runs GLiNER for high-accuracy Person, Location, and Organization detection."""
        gliner_labels = ["person name", "location", "organization", "address"]
        results = []
        try:
            entities = self._gliner.predict_entities(text, gliner_labels, threshold=0.55)
            label_map = {
                "person name": "PERSON",
                "location": "LOCATION",
                "address": "LOCATION",
                "organization": "ORGANIZATION"
            }
            
            for ent in entities:
                start = ent["start"]
                end = ent["end"]
                word = ent["text"].strip()
                label = ent["label"]
                
                # Check constraints to reject numeric artifacts as name
                if label == "person name":
                    if len(word) < 2 or any(c.isdigit() for c in word):
                        continue
                        
                etype = label_map.get(label)
                if etype:
                    results.append(
                        RecognizerResult(
                            entity_type=etype,
                            start=start,
                            end=end,
                            score=float(ent.get("score", 0.85))
                        )
                    )
        except Exception as e:
            logger.error(f"GLiNER inference error: {e}")
        return results

    def _analyze_spacy(self, text: str) -> List[RecognizerResult]:
        """Runs spaCy as a secondary fallback for locations and organizations."""
        doc = self._spacy(text)
        results = []
        for ent in doc.ents:
            if ent.label_ in ["GPE", "LOC"]:
                results.append(
                    RecognizerResult(
                        entity_type="LOCATION",
                        start=ent.start_char,
                        end=ent.end_char,
                        score=0.75
                    )
                )
            elif ent.label_ == "ORG":
                results.append(
                    RecognizerResult(
                        entity_type="ORGANIZATION",
                        start=ent.start_char,
                        end=ent.end_char,
                        score=0.75
                    )
                )
        return results

    def analyze(self, text: str) -> list:
        clean = self._normalize_ocr_artifacts(text)
        results = self._run_analysis(clean)
        return self._deduplicate_results(results)

    def anonymize(self, text: str) -> Tuple[str, list]:
        """Returns (redacted_text, list[RecognizerResult])."""
        clean = self._normalize_ocr_artifacts(text)
        results = self._run_analysis(clean)
        results = self._deduplicate_results(results)
        if not results:
            return clean, []
        anonymized = self._anonymizer.anonymize(
            text=clean,
            analyzer_results=results,
            operators=self._operators,
        )
        return anonymized.text, results

    def _run_analysis(self, clean: str) -> list:
        # Title case clean copy for better name matching
        cased = clean.title()

        # 1. Presidio pattern-based and custom recognizers
        presidio_results = self._analyzer.analyze(
            text=cased,
            entities=ALL_ENTITIES,
            language="en",
            score_threshold=0.3
        )

        # 2. GLiNER NER (Primary)
        gliner_results = self._analyze_gliner(cased)

        # 3. spaCy NER (Fallback for LOCATION / ORGANIZATION)
        spacy_results = self._analyze_spacy(cased)

        # Merge results together for overlap deduplication
        return presidio_results + gliner_results + spacy_results

    @staticmethod
    def _normalize_ocr_artifacts(text: str) -> str:
        """Fix common OCR mis-reads that break pattern matching."""
        OCR_FIXES = {
            "D0B": "DOB",
            "D08": "DOB",
            "A4DHAAR": "AADHAAR",
            "AADH4AR": "AADHAAR",
            "1FSC": "IFSC",
            "1F5C": "IFSC",
            "P1NCODE": "PINCODE",
            "P1N": "PIN"
        }
        for wrong, right in OCR_FIXES.items():
            text = text.replace(wrong, right)
        return text

    @staticmethod
    def _deduplicate_results(results: list) -> list:
        """Enforces priority conflict resolution over overlapping PII spans."""
        PRIORITY = {
            "AADHAAR_NUMBER":    1, "PAN_NUMBER":       1, "PASSPORT":         1,
            "DL":                1, "VOTER_ID":         1, "IFSC_NUMBER":       1,
            "GST_NUMBER":        1, "VEHICLE_NUMBER":   1, "UPI_ID":            1,
            "BANK_ACCOUNT_NUMBER": 1, "PASSWORD":       1,
            "PHONE_NUMBER":      2, "EMAIL_ADDRESS":    2, "CREDIT_CARD":       2,
            "DATE_OF_BIRTH":     2,
            "IN_PINCODE":        3,
            "PERSON":            4, "LOCATION":         4, "ORGANIZATION":      4,
        }

        def sort_key(r):
            # Sort by: priority tier ASC, then span length DESC, then score DESC
            span_len = r.end - r.start
            return (PRIORITY.get(r.entity_type, 3), -span_len, -r.score)

        if not results:
            return results

        sorted_results = sorted(results, key=sort_key)
        kept = []
        for candidate in sorted_results:
            overlaps = any(
                candidate.start < k.end and candidate.end > k.start
                for k in kept
            )
            if not overlaps:
                kept.append(candidate)
        return kept

    def _register_custom_recognizers(self) -> None:
        # Add Custom class recognizers
        self._analyzer.registry.add_recognizer(AadhaarRecognizer())
        self._analyzer.registry.add_recognizer(PanRecognizer())
        
        recognizers = [
            # ---- Driving License ----------------------------------------
            PatternRecognizer(
                supported_entity="DL",
                patterns=[Pattern(
                    "dl_pattern",
                    r"\b[A-Za-z]{2}[ -]?[0-9]{2}[ -]?[0-9]{4}[ -]?[0-9]{7}\b",
                    0.85,
                )],
                context=["driving license", "dl id", "license no"],
                supported_language="en",
            ),
            # ---- Passport -----------------------------------------------
            PatternRecognizer(
                supported_entity="PASSPORT",
                patterns=[Pattern(
                    "passport_pattern",
                    r"\b[a-pr-wy-zA-PR-WY-Z][1-9][0-9]{6}\b",
                    0.85,
                )],
                context=["passport number", "passport", "passport id"],
                supported_language="en",
            ),
            # ---- IFSC ---------------------------------------------------
            PatternRecognizer(
                supported_entity="IFSC_NUMBER",
                patterns=[Pattern(
                    "ifsc_pattern",
                    r"(?<![A-Z0-9])[A-Z]{4}[0O][A-Z0-9]{6}(?![A-Z0-9])",
                    0.9,
                )],
                context=["ifsc code", "ifsc number", "ifsc"],
                supported_language="en",
            ),
            # ---- Bank Account Number ------------------------------------
            PatternRecognizer(
                supported_entity="BANK_ACCOUNT_NUMBER",
                patterns=[Pattern(
                    "bank_account_pattern",
                    r"\b[0-9]{11,18}\b",
                    0.05,
                )],
                context=[
                    "bank account", "savings account", "current account",
                    "account number", "a/c number", "acct",
                ],
                supported_language="en",
            ),
            # ---- Indian PIN Code ----------------------------------------
            PatternRecognizer(
                supported_entity="IN_PINCODE",
                patterns=[Pattern(
                    "pincode_pattern",
                    r"\b[1-9][0-9]{5}\b",
                    0.4,
                )],
                context=[
                    "pin code", "pincode", "pin", "postal code",
                    "zip code", "zip", "post office",
                    "address", "city", "state", "district",
                ],
                supported_language="en",
            ),
            # ---- Voter ID -----------------------------------------------
            PatternRecognizer(
                supported_entity="VOTER_ID",
                patterns=[Pattern(
                    "voterid_pattern",
                    r"\b[A-Za-z]{3}[0-9]{7}\b",
                    0.85,
                )],
                context=["voter id", "voter number", "epic"],
                supported_language="en",
            ),
            # ---- Date of Birth ------------------------------------------
            PatternRecognizer(
                supported_entity="DATE_OF_BIRTH",
                patterns=[
                    Pattern(
                        "dob_inline",
                        r"(?i)(?:DOB|D\.O\.B\.?|Date\s+of\s+Birth|Birth\s+Date)"
                        r"[\s:–\-/]{0,10}\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b",
                        0.9,
                    ),
                    Pattern(
                        "dob_next_line",
                        r"(?i)(?:DOB|D\.O\.B\.?|Date\s+of\s+Birth|Birth\s+Date)"
                        r"[\s\S]{0,30}\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b",
                        0.85,
                    ),
                    Pattern(
                        "dob_standalone",
                        r"\b(?:0?[1-9]|[12][0-9]|3[01])[/\-.](?:0?[1-9]|1[0-2])[/\-.](?:19|20)\d{2}\b",
                        0.2,
                    ),
                ],
                context=["date of birth", "dob", "birth date", "born", "birth",
                         "pirathanaal", "pirantha", "janmadin", "janam", "birthdate"],
                supported_language="en",
            ),
            # ---- Phone Number (Indian mobile/landline) -------------------
            PatternRecognizer(
                supported_entity="PHONE_NUMBER",
                patterns=[
                    Pattern(
                        "indian_phone_with_code",
                        r"\b(?:\+?91|0)?[ -]?[6-9]\d{4}[ -]?\d{5}\b",
                        0.85,
                    ),
                    Pattern(
                        "indian_phone_raw",
                        r"\b[6-9]\d{9}\b",
                        0.7,
                    )
                ],
                context=["phone", "mobile", "contact", "tel", "telephone", "call", "whatsapp", "mob", "no"],
                supported_language="en"
            ),
            # ---- Password -----------------------------------------------
            PatternRecognizer(
                supported_entity="PASSWORD",
                patterns=[Pattern(
                    "password_pattern",
                    r"(?i)(?:password|passwd|pwd|passcode)\s*[:=]\s*\S+",
                    0.85,
                )],
                context=["password", "passcode"],
                supported_language="en",
            ),
            # ---- UPI ID ---------------------------------------------------
            PatternRecognizer(
                supported_entity="UPI_ID",
                patterns=[Pattern(
                    "upiid_pattern",
                    r"\b[a-zA-Z0-9._-]+@[a-zA-Z]+(?!\.[a-zA-Z]{2,})\b",
                    0.85
                )],
                context=["upi id","upi number","upi","upi no"],
                supported_language="en"
            ),
            # ---- GST NUMBER ------------------------------------------------
            PatternRecognizer(
                supported_entity="GST_NUMBER",
                patterns=[Pattern(
                    "gst_number_pattern",
                    r"\b\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z]\w\b",
                    0.85
                )],
                
                context=["gst number","gst no","gst id"],
                supported_language="en"
            ),
            # ---- Tamil / Devanagari script name recognizer -----------------
            PatternRecognizer(
                supported_entity="PERSON",
                patterns=[Pattern(
                    "indian_script_name",
                    r"[\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF"
                    r"\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF"
                    r"\u0D00-\u0D7F]{2,}"
                    r"(?:\s+[\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF"
                    r"\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF"
                    r"\u0D00-\u0D7F]{2,}){0,5}",
                    0.80,
                )],
                supported_language="en",
            ),
            PatternRecognizer(
                supported_entity="VEHICLE_NUMBER",
                patterns=[Pattern(
                    "vehicle_number_pattern",
                    r"\b[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}\b",
                    0.85
                )],
                context=["vehicle registration number","vehicle registration no",
                          "vrn","v.r.n"],
                supported_language="en"
            )
        ]
        for r in recognizers:
            self._analyzer.registry.add_recognizer(r)

    @staticmethod
    def _build_operators() -> Dict[str, OperatorConfig]:
        return {
            "AADHAAR_NUMBER": OperatorConfig(
                "mask", {"masking_char": "X", "chars_to_mask": 8, "from_end": False}
            ),
            "PHONE_NUMBER": OperatorConfig(
                "mask", {"masking_char": "X", "chars_to_mask": 7, "from_end": True}
            ),
            "BANK_ACCOUNT_NUMBER": OperatorConfig(
                "mask", {"masking_char": "X", "chars_to_mask": 12, "from_end": False}
            ),
            "IN_PINCODE": OperatorConfig("replace"),
            "DEFAULT": OperatorConfig("replace"),
        }


# ---------------------------------------------------------------------------
# Base redactor class
# ---------------------------------------------------------------------------
class BaseRedactor:
    def __init__(self, engine: PresidioEngine) -> None:
        self.engine = engine

    def redact(self, input_path: str, output_path: str) -> RedactionReport:
        raise NotImplementedError

    def _redact_text(self, text: str, report: RedactionReport) -> str:
        if not text or not text.strip():
            return text
        redacted, results = self.engine.anonymize(text)
        for r in results:
            report.record(r.entity_type)
        return redacted


# ---------------------------------------------------------------------------
# .txt redactor
# ---------------------------------------------------------------------------
class TxtRedactor(BaseRedactor):
    def redact(self, input_path: str, output_path: str) -> RedactionReport:
        report = RedactionReport(input_path=input_path, output_path=output_path)
        with open(input_path, "r", encoding="utf-8") as fh:
            original = fh.read()
        redacted, results = self.engine.anonymize(original)
        for r in results:
            report.record(r.entity_type)
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(redacted)
        return report


# ---------------------------------------------------------------------------
# .html redactor
# ---------------------------------------------------------------------------
class HtmlRedactor(BaseRedactor):
    def redact(self, input_path: str, output_path: str) -> RedactionReport:
        from bs4 import NavigableString

        report = RedactionReport(input_path=input_path, output_path=output_path)
        with open(input_path, "r", encoding="utf-8") as fh:
            html = fh.read()

        soup = BeautifulSoup(html, "html.parser")
        for node in soup.find_all(string=True):
            if not isinstance(node, NavigableString):
                continue
            original_text = str(node)
            if not original_text.strip():
                continue
            redacted_text, results = self.engine.anonymize(original_text)
            for r in results:
                report.record(r.entity_type)
            if redacted_text != original_text:
                node.replace_with(redacted_text)

        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(str(soup))
        return report


# ---------------------------------------------------------------------------
# .docx redactor
# ---------------------------------------------------------------------------
class DocxRedactor(BaseRedactor):
    def redact(self, input_path: str, output_path: str) -> RedactionReport:
        report = RedactionReport(input_path=input_path, output_path=output_path)
        doc = Document(input_path)

        paragraphs = list(doc.paragraphs)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    paragraphs.extend(cell.paragraphs)

        for para in paragraphs:
            self._redact_paragraph(para, report)

        doc.save(output_path)
        return report

    def _redact_paragraph(self, para, report: RedactionReport) -> None:
        if not para.runs:
            return

        full_text = ""
        run_spans: List[Tuple[int, int]] = []
        for run in para.runs:
            start = len(full_text)
            full_text += run.text
            run_spans.append((start, len(full_text)))

        if not full_text.strip():
            return

        redacted_text, results = self.engine.anonymize(full_text)
        if not results:
            return

        for r in results:
            report.record(r.entity_type)

        if len(redacted_text) == len(full_text):
            for i, run in enumerate(para.runs):
                start, end = run_spans[i]
                run.text = redacted_text[start:end]
        else:
            para.runs[0].text = redacted_text
            for run in para.runs[1:]:
                run.text = ""


# ---------------------------------------------------------------------------
# .pptx redactor
# ---------------------------------------------------------------------------
class PptxRedactor(BaseRedactor):
    def redact(self, input_path: str, output_path: str) -> RedactionReport:
        report = RedactionReport(input_path=input_path, output_path=output_path)
        prs = Presentation(input_path)

        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        self._redact_paragraph_runs(para, report)
                if shape.has_table:
                    for row in shape.table.rows:
                        for cell in row.cells:
                            for para in cell.text_frame.paragraphs:
                                self._redact_paragraph_runs(para, report)

        prs.save(output_path)
        return report

    def _redact_paragraph_runs(self, para, report: RedactionReport) -> None:
        if not para.runs:
            return

        full_text = ""
        run_spans: List[Tuple[int, int]] = []
        for run in para.runs:
            start = len(full_text)
            full_text += run.text
            run_spans.append((start, len(full_text)))

        if not full_text.strip():
            return

        redacted_text, results = self.engine.anonymize(full_text)
        if not results:
            return

        for r in results:
            report.record(r.entity_type)

        if len(redacted_text) == len(full_text):
            for i, run in enumerate(para.runs):
                start, end = run_spans[i]
                run.text = redacted_text[start:end]
        else:
            para.runs[0].text = redacted_text
            for run in para.runs[1:]:
                run.text = ""


# ---------------------------------------------------------------------------
# .xlsx redactor
# ---------------------------------------------------------------------------
class ExcelRedactor(BaseRedactor):
    def redact(self, input_path: str, output_path: str) -> RedactionReport:
        report = RedactionReport(input_path=input_path, output_path=output_path)
        wb = load_workbook(input_path)

        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for cell in row:
                    if cell.value is None:
                        continue
                    cell_value = str(cell.value)
                    if cell_value.startswith("="):
                        continue
                    redacted, results = self.engine.anonymize(cell_value)
                    if results:
                        for r in results:
                            report.record(r.entity_type)
                        cell.value = redacted

        wb.save(output_path)
        return report


# ---------------------------------------------------------------------------
# .pdf redactor
# ---------------------------------------------------------------------------
class PdfRedactor(BaseRedactor):
    def __init__(self, engine: PresidioEngine, ocr_runner) -> None:
        super().__init__(engine)
        self._ocr_runner = ocr_runner

    def redact(self, input_path: str, output_path: str) -> RedactionReport:
        report = RedactionReport(input_path=input_path, output_path=output_path)
        doc_fitz = fitz.open(input_path)

        with pdfplumber.open(input_path) as pdf_plumber:
            for page_num, plumber_page in enumerate(pdf_plumber.pages):
                try:
                    has_native_text = bool(
                        plumber_page.extract_text()
                        and plumber_page.extract_text().strip()
                    )
                    fitz_page = doc_fitz[page_num]

                    if has_native_text:
                        self._redact_native_page(fitz_page, report)
                    else:
                        self._redact_scanned_page(
                            doc_fitz, fitz_page, page_num, report
                        )
                except Exception as exc:
                    msg = f"Page {page_num}: {exc}"
                    logger.warning("PDF redaction warning — %s", msg)
                    report.warnings.append(msg)

        doc_fitz.save(output_path, garbage=4, deflate=True)
        doc_fitz.close()
        return report

    def _redact_native_page(self, page: fitz.Page, report: RedactionReport) -> None:
        blocks = page.get_text("blocks")
        if not blocks:
            return

        line_texts: List[str] = []
        for block in blocks:
            block_text = block[4]
            for line in block_text.splitlines():
                stripped = line.strip()
                if stripped:
                    line_texts.append(stripped)

        full_page_text = " ".join(line_texts)
        if not full_page_text.strip():
            return

        results = self.engine.analyze(full_page_text)
        if not results:
            return

        for result in results:
            report.record(result.entity_type)
            pii_text = full_page_text[result.start:result.end].strip()
            if not pii_text:
                continue

            hit_rects = page.search_for(pii_text)

            if not hit_rects:
                for word in pii_text.split():
                    if len(word) >= 4:
                        for rect in page.search_for(word):
                            page.add_redact_annot(rect, fill=(0, 0, 0))
            else:
                for rect in hit_rects:
                    page.add_redact_annot(rect, fill=(0, 0, 0))
        page.apply_redactions()

    def _redact_scanned_page(
        self,
        doc: fitz.Document,
        page: fitz.Page,
        page_num: int,
        report: RedactionReport,
    ) -> None:
        mat = fitz.Matrix(1.5, 1.5)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")

        nparr = np.frombuffer(img_bytes, np.uint8)
        img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        ocr_results = self._ocr_runner(img_cv)

        full_text, token_char_offsets = _build_ocr_text_with_offsets(ocr_results)
        if not full_text.strip():
            return

        pii_results = self.engine.analyze(full_text)
        if not pii_results:
            return

        for r in pii_results:
            report.record(r.entity_type)

        img_cv = _blackout_pii_boxes(img_cv, ocr_results, pii_results, token_char_offsets)

        _, buf = cv2.imencode(".png", img_cv)
        redacted_img_bytes = buf.tobytes()

        orig_rect = page.rect
        new_page = doc.new_page(
            pno=page_num,
            width=orig_rect.width,
            height=orig_rect.height,
        )
        new_page.insert_image(orig_rect, stream=redacted_img_bytes)
        if page.rotation:
            new_page.set_rotation(page.rotation)
        doc.delete_page(page_num + 1)


# ---------------------------------------------------------------------------
# Image redactor
# ---------------------------------------------------------------------------
class ImageRedactor(BaseRedactor):
    def __init__(self, engine: PresidioEngine, ocr_runner) -> None:
        super().__init__(engine)
        self._ocr_runner = ocr_runner

    def redact(self, input_path: str, output_path: str) -> RedactionReport:
        report = RedactionReport(input_path=input_path, output_path=output_path)

        image = Image.open(input_path).convert("RGB")
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        ocr_results = self._ocr_runner(img_cv)
        if not ocr_results:
            shutil.copy2(input_path, output_path)
            return report

        full_text, token_char_offsets = _build_ocr_text_with_offsets(ocr_results)
        if not full_text.strip():
            shutil.copy2(input_path, output_path)
            return report

        pii_results = self.engine.analyze(full_text)
        if not pii_results:
            shutil.copy2(input_path, output_path)
            return report

        for r in pii_results:
            report.record(r.entity_type)

        img_cv = _blackout_pii_boxes(img_cv, ocr_results, pii_results, token_char_offsets)
        cv2.imwrite(output_path, img_cv)
        return report


# ---------------------------------------------------------------------------
# Shared OCR helpers — correct bbox matching via char-offset overlap
# ---------------------------------------------------------------------------
def _build_ocr_text_with_offsets(
    ocr_results: list,
    min_confidence: float = 0.3,
) -> Tuple[str, List[Tuple[int, int]]]:
    full_text = ""
    token_char_offsets: List[Optional[Tuple[int, int]]] = []

    for item in ocr_results:
        if len(item) < 3:
            continue

        bbox, word_text, confidence = item[:3]
        if confidence < min_confidence:
            token_char_offsets.append(None)
            continue
        start = len(full_text)
        full_text += word_text
        end = len(full_text)
        token_char_offsets.append((start, end))
        full_text += " "

    return full_text, token_char_offsets


def _blackout_pii_boxes(
    img_cv: np.ndarray,
    ocr_results: list,
    pii_results: list,
    token_char_offsets: List[Optional[Tuple[int, int]]],
) -> np.ndarray:
    img_out = img_cv.copy()

    pii_spans: List[Tuple[int, int]] = [
        (r.start, r.end) for r in pii_results
    ]

    for idx, (bbox, word_text, confidence) in enumerate(ocr_results):
        offsets = token_char_offsets[idx]
        if offsets is None:
            continue
        token_start, token_end = offsets

        hit = any(
            token_start < pii_end and token_end > pii_start
            for pii_start, pii_end in pii_spans
        )
        if hit:
            pts = np.array(bbox, dtype=np.int32)
            cv2.fillPoly(img_out, [pts], color=(0, 0, 0))

    return img_out


# ---------------------------------------------------------------------------
# Dispatcher — main public interface
# ---------------------------------------------------------------------------
class PIIFileRedactor:
    """
    Unified entry point. Detects file type, delegates to the appropriate
    redactor, and returns a RedactionReport.
    """

    def __init__(self, ocr_reader=None, languages: Optional[List[str]] = None) -> None:
        import easyocr as _easyocr
        import torch

        # Setup GPU/CPU detection
        self.use_gpu = torch.cuda.is_available()
        logger.info(f"PIIFileRedactor initialized with GPU={self.use_gpu}")

        self._engine = PresidioEngine()
        
        # Default to English + major Indian regional languages
        self.languages = languages or ['en', 'hi', 'ta', 'te', 'kn', 'ml', 'bn', 'mr', 'gu', 'pa']
        
        try:
            self._easy_ocr = ocr_reader or _easyocr.Reader(self.languages, gpu=self.use_gpu)
        except Exception as e:
            logger.warning(f"EasyOCR reader initialization failed with languages={self.languages}: {e}. Retrying with ['en'] only.")
            self._easy_ocr = ocr_reader or _easyocr.Reader(['en'], gpu=self.use_gpu)
            
        try:
            self._paddle_ocr = PaddleOCR(use_textline_orientation=True, lang='en', enable_mkldnn=False, use_gpu=self.use_gpu)
        except TypeError:
            try:
                self._paddle_ocr = PaddleOCR(use_textline_orientation=True, lang='en', enable_mkldnn=False)
            except Exception as e:
                logger.error(f"Failed to initialize PaddleOCR: {e}")
                self._paddle_ocr = None
        except Exception as e:
            logger.error(f"Failed to initialize PaddleOCR: {e}")
            self._paddle_ocr = None
            
        self._redactors = self._build_redactor_map()

    def _run_ocr_ensemble(self, img_cv: np.ndarray) -> list:
        """Runs both EasyOCR and PaddleOCR and returns a combined list of (bbox, text, confidence)."""
        ocr_results = []
        
        # 1. EasyOCR
        try:
            easy_res = self._easy_ocr.readtext(img_cv)
            for item in easy_res:
                if len(item) >= 3:
                    ocr_results.append((item[0], item[1], item[2]))
        except Exception as e:
            logger.warning(f"EasyOCR run failed: {e}")
            
        # 2. PaddleOCR
        try:
            paddle_res = self._paddle_ocr.ocr(img_cv)
            if paddle_res and paddle_res[0]:
                for line in paddle_res[0]:
                    if isinstance(line, (list, tuple)) and len(line) == 2:
                        box, (text, conf) = line
                        if text.strip():
                            ocr_results.append((box, text, conf))
        except Exception as e:
            logger.warning(f"PaddleOCR run failed: {e}")
            
        return ocr_results

    def redact(
        self, input_path: str, output_path: Optional[str] = None
    ) -> RedactionReport:
        src = Path(input_path)
        if not src.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        ext = src.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported extension '{ext}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        if output_path is None:
            output_path = str(src.with_stem(src.stem + "_redacted"))

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        redactor = self._redactors[ext]
        logger.info("Redacting %s  →  %s", input_path, output_path)
        report = redactor.redact(input_path, output_path)
        logger.info("Done. %d redaction(s) applied.", report.total_redactions)
        return report

    def redact_directory(
        self,
        input_dir: str,
        output_dir: str,
        recursive: bool = False,
    ) -> List[RedactionReport]:
        src_dir = Path(input_dir)
        pattern = "**/*" if recursive else "*"

        reports: List[RedactionReport] = []
        for src_file in src_dir.glob(pattern):
            if not src_file.is_file():
                continue
            if src_file.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            relative = src_file.relative_to(src_dir)
            dst_file = (
                Path(output_dir) / relative.with_stem(relative.stem + "_redacted")
            )
            try:
                report = self.redact(str(src_file), str(dst_file))
                reports.append(report)
            except Exception as exc:
                logger.error("Failed to redact %s: %s", src_file, exc)
                reports.append(
                    RedactionReport(
                        input_path=str(src_file),
                        output_path=str(dst_file),
                        warnings=[str(exc)],
                    )
                )
        return reports

    def _build_redactor_map(self) -> Dict[str, BaseRedactor]:
        txt_r  = TxtRedactor(self._engine)
        html_r = HtmlRedactor(self._engine)
        docx_r = DocxRedactor(self._engine)
        pptx_r = PptxRedactor(self._engine)
        xlsx_r = ExcelRedactor(self._engine)
        pdf_r  = PdfRedactor(self._engine, self._run_ocr_ensemble)
        img_r  = ImageRedactor(self._engine, self._run_ocr_ensemble)

        return {
            ".txt":  txt_r,
            ".html": html_r,
            ".docx": docx_r,
            ".pptx": pptx_r,
            ".xlsx": xlsx_r,
            ".pdf":  pdf_r,
            ".png":  img_r,
            ".jpg":  img_r,
            ".jpeg": img_r,
            ".bmp":  img_r,
            ".tiff": img_r,
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Redact PII from a file or directory of files."
    )
    parser.add_argument("input",  help="Input file or directory")
    parser.add_argument("output", nargs="?", help="Output file or directory (optional)")
    parser.add_argument(
        "--recursive", "-r", action="store_true",
        help="Recurse into sub-directories (only valid when input is a directory)",
    )
    args = parser.parse_args()

    redactor = PIIFileRedactor()

    if Path(args.input).is_dir():
        output_dir = args.output or (args.input.rstrip("/\\") + "_redacted")
        reports = redactor.redact_directory(
            args.input, output_dir, recursive=args.recursive
        )
        for r in reports:
            print("\n" + str(r))
        total = sum(r.total_redactions for r in reports)
        print(f"\n{'='*50}")
        print(f"Files processed : {len(reports)}")
        print(f"Total redactions: {total}")
    else:
        report = redactor.redact(args.input, args.output)
        print(report)
