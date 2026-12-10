"""
Run this periodically (e.g. once a day, or manually whenever you want)
to distill recent episodic memories into durable semantic facts.

Usage: python consolidate_memory.py
"""
import memory as mem
from llm import get_llm

def main():
    llm = get_llm()

    print("Stats before consolidation:", mem.get_stats())

    saved = mem.consolidate(llm, lookback_hours=24)

    if not saved:
        print("No new semantic facts extracted (no recent episodic memory, or nothing durable found).")
    else:
        print(f"Extracted {len(saved)} new semantic fact(s):")
        for key in saved:
            print(f"  - {key}")

    print("Stats after consolidation:", mem.get_stats())


if __name__ == "__main__":
    main()
