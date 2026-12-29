# MLOps Governance & Privacy: Regex + Luhn detection, redaction/masking/tokenization, and audit reporting

import hashlib
import json
import re
from collections import Counter
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

class ScrubAction(Enum):
    REDACT = "REDACT"
    MASK = "MASK"
    TOKENIZE = "TOKENIZE"

def passes_luhn_check(number_str: str) -> bool:
    """Validates candidate payment card numbers using the Luhn mod-10 checksum."""
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False

    checksum = 0
    parity = len(digits) % 2
    for idx, digit in enumerate(digits):
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0

class PIIPrivacyScrubber:
    """
    Scans free-text and nested JSON-like MLOps records for PII and secrets,
    applying policy-driven redaction, masking, or salted SHA-256 tokenization.
    """
    def __init__(self, tokenization_salt: str = "mlops-privacy-salt-v1"):
        if not tokenization_salt:
            raise ValueError("tokenization_salt must be a non-empty string.")
        self._salt = tokenization_salt
        self._rules: List[Tuple[str, re.Pattern[str], ScrubAction, Optional[Callable[[str], bool]]]] = [
            ("API_KEY", re.compile(r"\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{12,}\b"), ScrubAction.REDACT, None),
            ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]?){13,18}\d\b"), ScrubAction.MASK, passes_luhn_check),
            ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), ScrubAction.TOKENIZE, None),
            ("PHONE", re.compile(r"\+?\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}\b"), ScrubAction.MASK, None),
            ("IPV4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), ScrubAction.REDACT, None),
        ]

    def _tokenize(self, entity_type: str, value: str) -> str:
        digest = hashlib.sha256(f"{self._salt}:{entity_type}:{value}".encode("utf-8")).hexdigest()[:12]
        return f"<TOK_{entity_type}_{digest}>"

    @staticmethod
    def _mask(entity_type: str, value: str) -> str:
        digits = [ch for ch in value if ch.isdigit()]
        if entity_type == "CREDIT_CARD" and len(digits) >= 4:
            return f"****-****-****-{''.join(digits[-4:])}"
        if entity_type == "PHONE" and len(digits) >= 4:
            return f"***-***-{''.join(digits[-4:])}"
        return f"[MASKED_{entity_type}]"

    def _apply_action(self, entity_type: str, value: str, action: ScrubAction) -> str:
        if action == ScrubAction.REDACT:
            return f"[REDACTED_{entity_type}]"
        if action == ScrubAction.MASK:
            return self._mask(entity_type, value)
        return self._tokenize(entity_type, value)

    def scrub_text(self, text: str) -> Tuple[str, Counter]:
        """Scans and sanitizes a single text string, returning (clean_text, findings_counter)."""
        findings: Counter = Counter()
        sanitized = text

        for entity_type, pattern, action, validator in self._rules:
            def _replace(match: re.Match[str], etype: str = entity_type, act: ScrubAction = action, val_fn=validator) -> str:
                matched_text = match.group(0)
                if val_fn is not None and not val_fn(matched_text):
                    return matched_text
                findings[etype] += 1
                return self._apply_action(etype, matched_text, act)

            sanitized = pattern.sub(_replace, sanitized)

        return sanitized, findings

    def _scrub_value(self, value: Any, findings: Counter) -> Any:
        if isinstance(value, str):
            clean, found = self.scrub_text(value)
            findings.update(found)
            return clean
        if isinstance(value, list):
            return [self._scrub_value(item, findings) for item in value]
        if isinstance(value, dict):
            return {k: self._scrub_value(v, findings) for k, v in value.items()}
        return value

    def scrub_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively scrubs a structured record and returns sanitized data with an audit report."""
        findings: Counter = Counter()
        sanitized_record = self._scrub_value(record, findings)
        total_entities = sum(findings.values())

        return {
            "status": "SANITIZED_PII_REMOVED" if total_entities > 0 else "CLEAN_NO_PII_FOUND",
            "total_entities_scrubbed": total_entities,
            "entity_counts": dict(sorted(findings.items())),
            "sanitized_record": sanitized_record
        }

if __name__ == "__main__":
    print("--- MLOps Privacy Governance: PII Detection & Tokenization Scrubber ---\n")

    scrubber = PIIPrivacyScrubber(tokenization_salt="portfolio-day055-salt")
    sample_records = [
        {
            "event_id": "evt_101",
            "customer_email": "alice.tanaka@example.jp",
            "support_note": (
                "Charge failed on card 4532-0151-1283-0366 from IP 192.168.14.22. "
                "Callback requested at +81-90-1234-5678. Debug key sk_test_9988776655443322."
            ),
            "order_reference": "1234567890123456",  
            "tags": ["billing", "retry"]
        },
        {
            "event_id": "evt_102",
            "customer_email": "alice.tanaka@example.jp", 
            "support_note": "Customer confirmed resolution with no further sensitive data.",
            "tags": ["resolved"]
        }
    ]

    print("Step 1: Scrubbing nested records (verifying redaction, masking, Luhn check, and deterministic tokens):")
    for rec in sample_records:
        report = scrubber.scrub_record(rec)
        print(json.dumps(report, indent=2))
        print()