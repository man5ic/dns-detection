"""
generate_dataset.py
Generates a synthetic DNS traffic dataset for training and evaluation.
Normal traffic has low entropy, short domains, low query frequency.
Malicious traffic (tunneling/botnet) has high entropy, long subdomains, high frequency.
"""

import numpy as np
import pandas as pd
import os

SEED = 42
np.random.seed(SEED)

N_SAMPLES = 2000  # 1000 normal + 1000 malicious


def generate_normal_samples(n: int) -> pd.DataFrame:
    """Simulate typical legitimate DNS queries."""
    return pd.DataFrame({
        "domain_length":      np.random.randint(8, 30, n),
        "num_subdomains":     np.random.randint(0, 3, n),
        "entropy":            np.random.uniform(1.5, 3.2, n).round(4),
        "query_frequency":    np.random.uniform(0.01, 2.0, n).round(4),
        "digit_count":        np.random.randint(0, 4, n),
        "special_char_count": np.random.randint(0, 2, n),
        "longest_label_len":  np.random.randint(3, 15, n),
        "label":              0,
    })


def generate_malicious_samples(n: int) -> pd.DataFrame:
    """
    Simulate DNS tunneling & botnet queries:
    - Very long domains (data encoded in subdomain)
    - High Shannon entropy (random/encoded payloads)
    - High query frequency (C2 beaconing)
    - Many digits and special chars
    """
    return pd.DataFrame({
        "domain_length":      np.random.randint(40, 120, n),
        "num_subdomains":     np.random.randint(3, 8, n),
        "entropy":            np.random.uniform(3.5, 5.0, n).round(4),
        "query_frequency":    np.random.uniform(5.0, 50.0, n).round(4),
        "digit_count":        np.random.randint(5, 20, n),
        "special_char_count": np.random.randint(1, 6, n),
        "longest_label_len":  np.random.randint(20, 63, n),
        "label":              1,
    })


def create_dataset(output_path: str = "dataset/dns_data.csv") -> pd.DataFrame:
    half = N_SAMPLES // 2
    df = pd.concat([
        generate_normal_samples(half),
        generate_malicious_samples(half),
    ], ignore_index=True)

    # Shuffle
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[✓] Dataset saved → {output_path}  ({len(df)} rows)")
    return df


if __name__ == "__main__":
    create_dataset()
