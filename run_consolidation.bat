@echo off
rem Nightly memory consolidation (Windows Task Scheduler entry point).
cd /d "%~dp0"
uv run python consolidate_memory.py >> consolidation_log.txt 2>&1
