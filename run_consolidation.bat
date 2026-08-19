@echo off
cd /d C:\Users\DELL\Desktop\agentic-rag-live
uv run python consolidate_memory.py >> consolidation_log.txt 2>&1
