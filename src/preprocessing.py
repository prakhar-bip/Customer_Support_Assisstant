"""
Preprocessing and Text Normalization Module for Customer Support Messages.

Provides clean_customer_message() to sanitize incoming customer queries
prior to intent classification, semantic retrieval, and response generation.
"""

import re
import unicodedata
from typing import Optional

def clean_customer_message(text: Optional[str]) -> str:
    """
    Sanitize and normalize an incoming customer message.

    Operations performed:
      1. Handles null, empty, or non-string inputs safely.
      2. Unicode normalization (NFKC) to resolve special/accented characters.
      3. Strips non-printable and invisible control characters.
      4. Collapses repetitive whitespace, tabs, and newlines into single spaces.
      5. Preserves essential punctuation, emojis, and case nuance (important for sentiment).

    Args:
        text (str, optional): Raw incoming customer query.

    Returns:
        str: Cleaned, normalized message string.
    """
    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    # 1. Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # 2. Remove invisible control characters (except standard whitespace like space, tab, newline)
    text = "".join(ch for ch in text if ch.isspace() or not unicodedata.category(ch).startswith("C"))

    # 3. Normalize multiple spaces / tabs / newlines to single space
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


_URL_RE = re.compile(r'https?://\S+', re.IGNORECASE)
_LEADING_HANDLE_RE = re.compile(r'^(?:@\w+\s*,?\s*)+')
_ANY_SIGNOFF_RE = re.compile(r'(?:\s*\^[A-Za-z]{1,4}\b)')
_ANY_TWITTER_HANDLE_RE = re.compile(r'@(?!AmazonHelp\b)\w+\b', re.IGNORECASE)
_LEADING_NAME_GREETING_RE = re.compile(
    r'^(Hey|Hi|Hello|Sorry)\s*,?\s+[A-Z][a-z]{1,15}(?:\s*[,!.-]+)?\s*'
)
_COMMA_NAME_BEFORE_PUNCT_RE = re.compile(
    r'^([^.!?]{3,45}),\s+[A-Z][a-z]{1,15}([!.?])'
)


def extract_urls(text: Optional[str]) -> list[str]:
    """Extract ordered, deduplicated HTTP/HTTPS URLs from support text."""
    if not text or not isinstance(text, str):
        return []
    seen = set()
    urls = []
    for match in _URL_RE.findall(text):
        cleaned = match.rstrip(".,;:!?)")
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    return urls


def sanitize_brand_response(text: Optional[str]) -> str:
    """
    Sanitize a historical @AmazonHelp brand reply for safe reuse without LLMs.

    Removes:
      - Anonymized Twitter recipient handles (e.g. '@326241')
      - Historical customer first names in greetings (e.g. 'Hey, Emily!', 'Sorry for the wait, Natalie!')
      - Internal agent initials sign-offs (e.g. '^BL', '^TR')
    """
    if not text or not isinstance(text, str):
        return ""

    cleaned = clean_customer_message(text)
    cleaned = _LEADING_HANDLE_RE.sub("", cleaned)
    cleaned = _ANY_SIGNOFF_RE.sub("", cleaned)
    cleaned = _ANY_TWITTER_HANDLE_RE.sub("", cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    # Strip personalized historical customer name greetings safely
    match = _LEADING_NAME_GREETING_RE.match(cleaned)
    if match:
        greeting_word = match.group(1)
        remainder = cleaned[match.end():].lstrip()
        if remainder:
            if greeting_word.lower() == "sorry":
                cleaned = "Sorry about that — " + remainder[0].lower() + remainder[1:] if len(remainder) > 1 else remainder
            else:
                cleaned = remainder[0].upper() + remainder[1:] if len(remainder) > 1 else remainder

    # Strip trailing ", Name!" in opening clause (e.g., "Sorry for the wait, Natalie!")
    cleaned = _COMMA_NAME_BEFORE_PUNCT_RE.sub(r'\1\2', cleaned)
    cleaned = re.sub(r'\s+([,.!?])', r'\1', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

if __name__ == "__main__":
    test_cases = [
        "   Hello   @AmazonHelp!   Where is my package???   ",
        "Account hacked!!\n\nSomeone drained my funds \x00\x08",
        None,
        "Ordered on 22nd Sept... still not delivered 📦😡"
    ]
    for tc in test_cases:
        print(f"Original: {repr(tc)}")
        print(f"Cleaned:  {repr(clean_customer_message(tc))}\n")
