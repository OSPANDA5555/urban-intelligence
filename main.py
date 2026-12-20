"""CLI entrypoint for Urban Intelligence (Phase 1)."""

import argparse

from src.data.acquisition import acquire_datasets
from src.data.loader import list_available_datasets
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Urban Intelligence — Phase 1 Foundation CLI"
    )
    parser.add_argument(
        "command",
        choices=("status", "acquire"),
        default="status",
        nargs="?",
        help="Check dataset presence ('status') or run acquisition ('acquire').",
    )
    args = parser.parse_args()

    config = load_config()
    if args.command == "acquire":
        summary = acquire_datasets(config=config)
        print("Acquisition complete.")
        for key, info in summary["datasets"].items():
            print(f"  dataset {key}: {info['status']}")
        for name, info in summary["sensor_metadata"].items():
            print(f"  metadata {name}: {info['status']}")
        if summary["manual_required"]:
            print("\nManual download required for:")
            for item in summary["manual_required"]:
                print(
                    f"  - {item['filename']} -> {item['target_dir']} "
                    f"(from {item['source_url']})"
                )
    else:
        status = list_available_datasets(config=config)
        print(f"Project: {config['project']['name']} (Phase {config['project']['phase']})")
        for key, info in status.items():
            state = "PRESENT" if info["exists"] else "MISSING"
            print(f"  [{state}] {info['name']}: {info['path']} ({info['size_bytes']} bytes)")


if __name__ == "__main__":
    main()
