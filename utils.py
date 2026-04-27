"""
utils.py - Feature extraction utilities for DNS Tunneling & Botnet Detection
"""

import math
import re
import string


def calculate_entropy(domain: str) -> float:
    """
    Calculate Shannon entropy of a string.
    High entropy often indicates encoded/tunneled data in DNS queries.
    """
    if not domain:
        return 0.0
    prob = [domain.count(c) / len(domain) for c in set(domain)]
    return -sum(p * math.log2(p) for p in prob if p > 0)


def count_subdomains(domain: str) -> int:
    """
    Count the number of subdomain levels in a domain.
    e.g., a.b.c.example.com → 3 subdomains above the root
    """
    parts = domain.strip().split('.')
    # At minimum a domain has 2 parts (name + tld)
    return max(0, len(parts) - 2)


def get_domain_length(domain: str) -> int:
    """Return the total character length of the domain string."""
    return len(domain.strip())


def count_digits(domain: str) -> int:
    """Count numeric digits in the domain — high counts can signal encoded payloads."""
    return sum(c.isdigit() for c in domain)


def count_special_chars(domain: str) -> int:
    """Count non-alphanumeric, non-dot characters (hyphens, underscores, etc.)."""
    return sum(1 for c in domain if c not in string.ascii_letters + string.digits + '.-')


def get_longest_label(domain: str) -> int:
    """
    Return the length of the longest label (segment between dots).
    DNS tunneling often uses very long labels to carry data.
    """
    parts = domain.strip().split('.')
    return max((len(p) for p in parts), default=0)


def extract_features(domain: str, query_frequency: float = 1.0) -> dict:
    """
    Extract all ML features from a domain name.

    Parameters
    ----------
    domain         : raw domain string (e.g., 'data123.evil.com')
    query_frequency: how many times per second this domain is queried
                     (default 1.0 when doing single predictions via UI)

    Returns
    -------
    dict with keys matching the training feature columns
    """
    domain = domain.lower().strip()

    return {
        "domain_length":     get_domain_length(domain),
        "num_subdomains":    count_subdomains(domain),
        "entropy":           round(calculate_entropy(domain), 4),
        "query_frequency":   query_frequency,
        "digit_count":       count_digits(domain),
        "special_char_count": count_special_chars(domain),
        "longest_label_len": get_longest_label(domain),
    }
