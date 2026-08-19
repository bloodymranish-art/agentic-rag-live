"""
Run this periodically (e.g. once a day, or manually whenever you want)
to distill recent episodic memories into durable semantic facts.

Usage: python consolidate_memory.py
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import memory as mem

load_dotenv()

def main():
    llm = ChatGoogleGenerativeAI(model="gemini-3.6-flash", temperature=0)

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
