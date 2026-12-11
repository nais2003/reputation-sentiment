"""Inspect a dataset before training: structure, columns, labels, lengths.

    python -m src.inspect_data --data data/reviews.csv
"""
import argparse

from .data_loader import load_dataset, save_profile


def main():
    ap = argparse.ArgumentParser(description="Inspect the review dataset.")
    ap.add_argument("--data", required=True)
    ap.add_argument("--text-col")
    ap.add_argument("--label-col")
    ap.add_argument("--company-col")
    args = ap.parse_args()
    _, profile = load_dataset(args.data, args.text_col, args.label_col, args.company_col)
    save_profile(profile)
    print("\nProfile saved to reports/data_profile.json")


if __name__ == "__main__":
    main()
