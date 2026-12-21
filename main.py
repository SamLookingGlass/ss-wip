"""CLI entry point for the SnapShare support investigation assistant.

Usage (PowerShell):
    python main.py
    python main.py --scenario revoked_member
    python main.py --fixture valid_desktop
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent import CONFIG, InvestigationAgent
from tools import CaseTools

ROOT = Path(__file__).parent


def make_client() -> OpenAI:
    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Configure OPENAI_API_KEY in .env first.")
    return OpenAI()


def main() -> None:
    parser = argparse.ArgumentParser(description="SnapShare Support Investigation Assistant")
    parser.add_argument(
        "--scenario", default="device_session", choices=["device_session", "revoked_member"]
    )
    parser.add_argument(
        "--fixture",
        choices=["valid_desktop"],
        help="Change only the desktop session flags. Use with the desktop reply.",
    )
    parser.add_argument("--model", default=CONFIG["model"])
    args = parser.parse_args()
    if args.fixture and args.scenario != "device_session":
        parser.error("--fixture applies to device_session only.")

    tools = CaseTools(ROOT / "data" / "case.json", args.scenario, args.fixture)
    agent = InvestigationAgent(tools, make_client(), args.model)
    try:
        agent.run()
    except Exception as exc:
        print(f"\n[investigation failed] {exc}\nRecorded evidence:")
        print(json.dumps([item.model_dump() for item in agent.state.evidence], indent=2))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
