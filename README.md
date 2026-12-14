# Structured Output AI Assistant (Student Service Desk Router)

## Overview
A Python message-routing assistant for a fictional student service desk that routes incoming messages into four allowed categories (`laboratory`, `exams`, `library`, `general_support`), validates structured JSON responses, enforces input/output guardrails, and records expected vs. actual test results.

## Dependencies
- Python 3.9+ (uses only standard library modules: `json`, `re`, `typing`).

## Setup & Execution Commands
1. Place `router_assistant.py`, `test_messages.json`, and `held_out_test_messages.json` in the same folder.
2. Run the primary evaluation suite:
   ```bash
   python router_assistant.py