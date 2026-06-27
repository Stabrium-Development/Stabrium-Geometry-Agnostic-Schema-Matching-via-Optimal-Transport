"""Quickstart: match two schemas where columns are renamed and values are rescaled.
Run:  python examples/quickstart.py   (works from the repo root, no install needed)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from stabrium import StabriumMatcher

rng = np.random.default_rng(0)

# Source schema
source = {
    "age":    rng.integers(18, 90, 300).tolist(),
    "salary": rng.lognormal(10, 0.5, 300).tolist(),
    "city":   list(rng.choice(["NY", "LA", "SF", "CHI", "BOS"], 300)),
    "rating": rng.normal(0, 1, 300).tolist(),
}

# Target schema: same columns, but renamed to opaque tokens and (for numerics) affinely
# rescaled to different units/offset — the regime where name- and overlap-based matchers fail.
salary, rating = source["salary"], source["rating"]
target = {
    "f_001": source["age"],                       # = age, renamed
    "f_002": [v * 1000.0 + 7.0 for v in salary],  # = salary, rescaled (units + offset)
    "town":  source["city"],                      # = city, renamed
    "f_003": [v * 2.0 - 5.0 for v in rating],     # = rating, rescaled
}

matcher = StabriumMatcher(alpha=0.5, operating_point="mutual_top")
print(f"{'source':10s} {'target':8s} score")
for s, t, score in matcher.match(source, target):
    print(f"{s:10s} {t:8s} {score:.3f}")

# Expected: age->f_001, salary->f_002, city->town, rating->f_003
# salary/rating are recovered from distribution shape (skewness/kurtosis), invariant to the
# affine rescaling; age/city are recovered despite uninformative target names.
