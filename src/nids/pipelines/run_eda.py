"""CLI pipeline for dataset acquisition and Exploratory Data Analysis (Phase 2)."""

from __future__ import annotations

import argparse
import json
import logging

from nids.data.downloader import download_cicids2017, download_nsl_kdd
from nids.data.eda import run_cicids_eda, run_nsl_kdd_eda

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets and run EDA.")
    parser.add_argument(
        "--dataset",
        choices=["nsl_kdd", "cicids2017", "all"],
        default="all",
        help="Which dataset to process.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading and run EDA on existing local files.",
    )
    args = parser.parse_args()

    if args.dataset in ("nsl_kdd", "all"):
        if not args.skip_download:
            download_nsl_kdd()
        nsl_report = run_nsl_kdd_eda()
        print("=== NSL-KDD EDA SUMMARY ===")
        print(
            json.dumps(
                {
                    "train_rows": nsl_report["train"]["n_rows"],
                    "test_rows": nsl_report["test"]["n_rows"],
                    "train_multiclass": nsl_report["train"]["multiclass_distribution"],
                    "test_multiclass": nsl_report["test"]["multiclass_distribution"],
                    "unseen_test_subtypes_count": len(nsl_report["unseen_test_attack_subtypes"]),
                },
                indent=2,
            )
        )

    if args.dataset in ("cicids2017", "all"):
        if not args.skip_download:
            download_cicids2017()
        cicids_report = run_cicids_eda()
        print("=== CICIDS2017 EDA SUMMARY ===")
        print(
            json.dumps(
                {
                    "total_rows": cicids_report["total_rows"],
                    "feature_count": cicids_report["feature_count"],
                    "multiclass_distribution": cicids_report["multiclass_distribution"],
                    "total_missing_cells": cicids_report["total_missing_cells"],
                    "total_infinite_cells": cicids_report["total_infinite_cells"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
