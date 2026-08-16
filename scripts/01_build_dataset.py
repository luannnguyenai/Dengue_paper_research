#!/usr/bin/env python3
from __future__ import annotations

import argparse

from dengue_forecasting.data_pipeline import build_dataset


def main():
    parser = argparse.ArgumentParser(description="Build the leakage-controlled patient-day landmark dataset.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--converted-dir", default="data/converted")
    parser.add_argument("--work-dir", default="artifacts")
    args = parser.parse_args()

    build_dataset(
        raw_dir=args.raw_dir,
        converted_dir=args.converted_dir,
        work_dir=args.work_dir,
    )


if __name__ == "__main__":
    main()
