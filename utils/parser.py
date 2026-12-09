import re
from datetime import datetime
from typing import Dict, Optional


PATTERNS = {
    "transaction_id": [
        r"(?:txn|transaction)\s*(?:id|no|number)\s*[:\-]?\s*([A-Z0-9]{8,30})",
        r"utr\s*[:\-]?\s*([A-Z0-9]{8,20})",
        r"upi\s*ref\.?\s*no\.?\s*[:\-]?\s*([0-9 ]{8,30})",
        r"\b([A-Z]\d{12,30})\b",
    ],
    "upi_id": [r"([a-zA-Z0-9._-]{2,}@[a-zA-Z]{2,})"],
    "amount": [
        r"(?:rs\.?|inr|\u20b9)\s*([0-9]+(?:\.[0-9]{1,2})?)",
        r"([0-9]+(?:\.[0-9]{1,2})?)\s*(?:rs\.?|inr)",
        r"amount\s*[:\-]?\s*([0-9]+(?:\.[0-9]{1,2})?)",
        r"(?:received\s+from|paid\s+to|credited\s+to|debited\s+from)[^\n\r]{0,40}?([0-9]+(?:\.[0-9]{1,2})?)",
    ],
    "payment_status": [
        r"\b(successful|success|failed|pending|paid|completed|credited)\b",
        r"transaction\s+(successful|failed|pending|completed)",
    ],
    "receiver_name": [
        r"(?:paid\s+to|to|received\s+from)\s*[:\-]?\s*([A-Za-z ]{3,40})",
    ],
}


NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


DATE_PATTERNS = [
    r"(\d{2}[-/]\d{2}[-/]\d{4}\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM)?)",
    r"(\d{4}-\d{2}-\d{2}\s+\d{1,2}:\d{2}(?::\d{2})?)",
    r"(\d{2}\s+[A-Za-z]{3,9}\s+\d{4}\s+\d{1,2}:\d{2})",
    r"(\d{1,2}:\d{2}\s*(?:AM|PM)\s+on\s+\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
    r"(\d{1,2}:\d{2}\s*(?:AM|PM)\s+\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
    r"(\d{1,2}:\d{2}\s*(?:AM|PM)[\s\-,:]*\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
]


def _first_match(patterns, text: str) -> Optional[str]:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return None


def _parse_datetime(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None

    normalized = re.sub(r"\s+on\s+", " ", raw, flags=re.IGNORECASE).strip()

    fmts = [
        "%d/%m/%Y %I:%M %p",
        "%d-%m-%Y %I:%M %p",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%d %b %Y %H:%M",
        "%d %B %Y %H:%M",
        "%I:%M %p %d %b %Y",
        "%I:%M %p %d %B %Y",
    ]

    for fmt in fmts:
        try:
            return datetime.strptime(normalized, fmt).isoformat()
        except ValueError:
            continue
    return raw


def _words_to_number(text: str) -> Optional[float]:
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return None

    total = 0
    current = 0
    seen = False

    for word in words:
        if word in NUMBER_WORDS:
            current += NUMBER_WORDS[word]
            seen = True
            continue

        if word == "hundred":
            current = (current or 1) * 100
            seen = True
            continue

        if word == "thousand":
            total += (current or 1) * 1000
            current = 0
            seen = True
            continue

        if word == "lakh":
            total += (current or 1) * 100000
            current = 0
            seen = True
            continue

        if word in {"and", "only", "rupees", "rupee"}:
            continue

    if not seen:
        return None
    return float(total + current)


def _extract_receiver(raw_text: str, normalized_text: str) -> Optional[str]:
    def _clean_receiver(name: str) -> str:
        name = re.sub(r"\b(paytm|payments?|bank|upi|wallet)\b", "", name, flags=re.IGNORECASE)
        name = re.sub(r"\s+", " ", name).strip()
        return name

    for line in (raw_text or "").splitlines():
        clean = line.strip()
        match = re.search(r"^(?:to|paid\s+to|received\s+from)\s*[:\-]\s*([A-Za-z ]{2,40})$", clean, flags=re.IGNORECASE)
        if match:
            return _clean_receiver(match.group(1))

    receiver = _first_match(PATTERNS["receiver_name"], normalized_text)
    if receiver:
        receiver = _clean_receiver(receiver)
    return receiver or None


def _extract_transaction_id(raw_text: str, normalized_text: str) -> Optional[str]:
    for line in (raw_text or "").splitlines():
        clean = line.strip()
        match = re.search(r"upi\s*ref\.?\s*no\.?\s*[:\-]?\s*([0-9 ]{8,30})", clean, flags=re.IGNORECASE)
        if match:
            return re.sub(r"\s+", "", match.group(1))

    transaction_id = _first_match(PATTERNS["transaction_id"], normalized_text)
    if not transaction_id:
        return None
    transaction_id = re.sub(r"\s+", "", transaction_id)
    return transaction_id


def _extract_amount(cleaned_text: str, raw_text: str) -> float:
    amount_text = _first_match(PATTERNS["amount"], cleaned_text)
    if amount_text:
        try:
            return float(amount_text)
        except ValueError:
            pass

    worded = re.search(r"rupees?\s+([a-z\s-]+?)\s+only", raw_text or "", flags=re.IGNORECASE)
    if worded:
        converted = _words_to_number(worded.group(1))
        if converted is not None:
            return converted

    # Fallback: ignore long IDs/phone-like numbers and pick the most likely rupee amount.
    candidates = re.findall(r"\b\d{1,6}(?:\.\d{1,2})?\b", cleaned_text)
    filtered = []
    for token in candidates:
        if len(token.replace(".", "")) >= 8:
            continue
        value = float(token)
        if 10 <= value <= 200000:
            filtered.append(value)

    if not filtered:
        return 0.0

    # Most UPI receipts repeat amount; use the most frequent candidate first.
    freq = {}
    for val in filtered:
        freq[val] = freq.get(val, 0) + 1
    best = sorted(freq.items(), key=lambda item: (-item[1], -item[0]))[0][0]
    return float(best)


def parse_ocr_text(raw_text: str) -> Dict[str, Optional[str]]:
    raw_text = raw_text or ""
    cleaned_text = re.sub(r"\s+", " ", raw_text).strip()
    normalized_text = re.sub(r"[(),]", " ", cleaned_text)
    normalized_text = re.sub(r"\s+", " ", normalized_text).strip()

    transaction_id = _extract_transaction_id(raw_text, normalized_text)
    upi_id = _first_match(PATTERNS["upi_id"], normalized_text)

    amount = _extract_amount(normalized_text, raw_text)

    payment_status = _first_match(PATTERNS["payment_status"], normalized_text)
    if payment_status:
        payment_status = payment_status.capitalize()

    receiver_name = _extract_receiver(raw_text, normalized_text)

    date_candidate = None
    for pattern in DATE_PATTERNS:
        match = re.search(pattern, normalized_text, flags=re.IGNORECASE)
        if match:
            date_candidate = match.group(1)
            break

    transaction_time = _parse_datetime(date_candidate)

    return {
        "transaction_id": transaction_id,
        "upi_id": upi_id,
        "amount": amount,
        "transaction_time": transaction_time,
        "payment_status": payment_status,
        "receiver_name": receiver_name,
        "raw_text": raw_text,
    }
