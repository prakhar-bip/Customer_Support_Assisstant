"""
Unit Tests for Preprocessing Module (src/preprocessing.py).
"""

import pytest
from src.preprocessing import clean_customer_message, sanitize_brand_response, extract_urls

def test_clean_customer_message_basic():
    text = "   Hello @AmazonHelp! Where is my package???   "
    cleaned = clean_customer_message(text)
    assert cleaned == "Hello @AmazonHelp! Where is my package???"

def test_clean_customer_message_whitespace_and_newlines():
    text = "Line 1\n\nLine 2\t\twith   tabs   and   spaces"
    cleaned = clean_customer_message(text)
    assert cleaned == "Line 1 Line 2 with tabs and spaces"

def test_clean_customer_message_null_and_empty():
    assert clean_customer_message(None) == ""
    assert clean_customer_message("") == ""
    assert clean_customer_message("   ") == ""

def test_clean_customer_message_control_chars():
    text = "Account compromised \x00\x08\x1b"
    cleaned = clean_customer_message(text)
    assert cleaned == "Account compromised"

def test_clean_customer_message_preserves_emojis_and_casing():
    text = "DELIVERY FAILED! 😡📦 Please help ASAP"
    cleaned = clean_customer_message(text)
    assert "😡📦" in cleaned
    assert "DELIVERY FAILED!" in cleaned


def test_sanitize_brand_response_strips_handles_names_and_signoffs():
    raw = "@326241 Hey, Emily! Parcels can be delivered until 21:00. Track here: https://t.co/abc123 ^BL"
    sanitized = sanitize_brand_response(raw)
    assert "@326241" not in sanitized
    assert "Emily" not in sanitized
    assert "^BL" not in sanitized
    assert "https://t.co/abc123" in sanitized

    raw2 = "Sorry for the wait, Natalie! Most couriers deliver until 21:00. ^JJ more text"
    sanitized2 = sanitize_brand_response(raw2)
    assert "Natalie" not in sanitized2
    assert "^JJ" not in sanitized2
    assert sanitized2.startswith("Sorry for the wait!")


def test_extract_urls():
    urls = extract_urls("Visit https://t.co/one, or https://t.co/two. Repeat: https://t.co/one")
    assert urls == ["https://t.co/one", "https://t.co/two"]
