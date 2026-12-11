"""Generate a SYNTHETIC demo dataset so the project can be run end to end.

This is only a stand-in for real data. Reviews are built from templates,
so scores on it will be higher than on genuine customer reviews.

    python scripts/make_sample_data.py --rows 6000 --out data/sample_reviews.csv
"""
import argparse
import random
from pathlib import Path

import pandas as pd

COMPANIES = {  # fictional companies with different underlying reputations
    "Nova Telecom": 0.35, "BrightBank": 0.70, "SwiftShip Logistics": 0.50,
    "GreenLeaf Grocers": 0.80, "Atlas Airlines": 0.30, "Pixel Electronics": 0.60,
    "Harbor Insurance": 0.45, "Zenith Hotels": 0.75,
}
ASPECTS = ["customer service", "delivery", "price", "staff", "app", "product quality",
           "support team", "refund process", "website", "checkout", "billing", "booking"]
POS = ["excellent", "fantastic", "great", "helpful", "fast", "reliable", "friendly",
       "amazing", "smooth", "professional", "outstanding", "impressive"]
NEG = ["terrible", "awful", "slow", "rude", "useless", "disappointing", "horrible",
       "unreliable", "frustrating", "poor", "broken", "overpriced"]
POS_TEMPLATES = [
    "The {a} was {p}, I would definitely recommend {c}.",
    "Really {p} {a}! {c} exceeded my expectations.",
    "I love {c}. Their {a} is {p} and {p2}.",
    "Five stars for the {p} {a}. Will buy again.",
    "{c} never disappoints, the {a} is always {p}.",
    "Not bad at all, the {a} was actually {p}.",
    "Honestly the {a} was {p}, no complaints from me.",
    "Very happy with {c}, {p} {a} and {p2} experience overall.",
]
NEG_TEMPLATES = [
    "The {a} was {n}, I will never use {c} again.",
    "Really {n} {a}. {c} wasted my time and money.",
    "I regret choosing {c}. Their {a} is {n} and {n2}.",
    "One star. The {a} was {n} and nobody helped me.",
    "Avoid {c}! The {a} is {n}.",
    "Not good at all, the {a} was {n}.",
    "The {a} wasn't {p} as advertised, it was {n}.",
    "Extremely unhappy with {c}, {n} {a} and {n2} experience overall.",
]


def make_review(company: str, positive: bool, rng: random.Random) -> str:
    tpl = rng.choice(POS_TEMPLATES if positive else NEG_TEMPLATES)
    p, p2 = rng.sample(POS, 2)
    n, n2 = rng.sample(NEG, 2)
    return tpl.format(a=rng.choice(ASPECTS), p=p, p2=p2, n=n, n2=n2, c=company)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=6000)
    ap.add_argument("--noise", type=float, default=0.06, help="Share of flipped labels")
    ap.add_argument("--out", default="data/sample_reviews.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for _ in range(args.rows):
        company = rng.choice(list(COMPANIES))
        positive = rng.random() < COMPANIES[company]
        text = make_review(company, positive, rng)
        label = 1 if positive else -1
        if rng.random() < args.noise:  # label noise, like real-world annotation errors
            label = -label
        rows.append({"company": company, "review": text, "sentiment": label})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows):,} synthetic reviews to {out}")


if __name__ == "__main__":
    main()
