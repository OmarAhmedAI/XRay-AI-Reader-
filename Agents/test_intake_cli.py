"""
Interactive CLI testing script for the Intake Agent.

Run locally to test bilingual (Arabic / English / Mixed) multi-turn
conversations before integrating with LangGraph or FastAPI.

Usage:
    py test_intake_cli.py
"""

from __future__ import annotations

import json
import sys

from intake_agent import IntakeAgent, IntakeResult, PatientContext


def _configure_utf8_io() -> None:
    """Ensure UTF-8 input/output on Windows consoles for Arabic text."""
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def _print_result(result: IntakeResult, show_json: bool = False) -> None:
    """Pretty-print all key fields of an IntakeResult."""
    print("\n" + "=" * 60)
    print(f"Status              : {result.status.value}")
    print(f"Detected Language   : {result.detected_language}")
    print(f"Ready for Prediction: {result.is_ready_for_prediction}")

    # Extracted patient context (non-empty clinical fields)
    ctx_data = result.patient_context.model_dump(mode="json", exclude_none=True)
    # Remove empty lists for cleaner display
    cleaned_ctx = {k: v for k, v in ctx_data.items() if v != []}
    print("\nExtracted Patient Info:")
    print(json.dumps(cleaned_ctx, indent=2, ensure_ascii=False))

    # Validation errors
    if result.validation_errors:
        print("\nValidation Errors:")
        for err in result.validation_errors:
            print(f"  - [{err.field}] {err.message} (value={err.value!r})")
    else:
        print("\nValidation Errors   : None")

    # Safety flags
    if result.safety_flags:
        print("\nSafety Flags:")
        for flag in result.safety_flags:
            msg = flag.message_ar if result.detected_language in ("ar", "mixed") else flag.message_en
            print(f"  - [{flag.level.value.upper()} | {flag.code}] {msg}")
    else:
        print("Safety Flags        : None")

    # Missing fields
    print(f"\nMissing Fields      : {', '.join(result.missing_fields) if result.missing_fields else 'None'}")

    # Follow-up question
    if result.follow_up_question:
        print(f"\nFollow-up Question  : {result.follow_up_question}")

    if show_json:
        print("\nRaw IntakeResult JSON:")
        print(result.model_dump_json(indent=2))

    print("=" * 60 + "\n")


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  /reset   - Clear current PatientContext and start a new conversation\n"
        "  /json    - Toggle printing full raw IntakeResult JSON each turn\n"
        "  /samples - Show sample Arabic, English, and Mixed test inputs\n"
        "  /help    - Show this help message\n"
        "  /quit    - Exit the CLI (also: exit, quit)\n"
    )


def _print_samples() -> None:
    print(
        "\nSample Test Inputs:\n"
        "  1. English (partial -> multi-turn):\n"
        "     Turn 1: I have a cough and fever for 3 days\n"
        "     Turn 2: I am 45 years old, male, chest x-ray\n"
        "  2. Arabic:\n"
        "     أنا عمري 40 سنة، ذكر، عندي كحة وسخونية من 3 أيام وعملت أشعة صدر\n"
        "  3. Mixed Arabic-English:\n"
        "     عندي cough و fever بقالي 3 days\n"
        "  4. Emergency escalation:\n"
        "     I have severe chest pain and difficulty breathing\n"
        "  5. Negated emergency (should NOT escalate):\n"
        "     I have cough and fever, no chest pain, no shortness of breath\n"
    )


def main() -> None:
    _configure_utf8_io()
    agent = IntakeAgent()
    context: PatientContext | None = None
    show_json = False

    print("Intake Agent Interactive CLI")
    print("Type a patient message in Arabic or English, or /help for commands.\n")

    while True:
        try:
            user_input = input("Patient > ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        cmd = user_input.strip().lower()
        if cmd in ("/quit", "/exit", "quit", "exit"):
            print("Exiting.")
            break
        if cmd == "/reset":
            context = None
            print("\n[Conversation reset. Starting fresh PatientContext.]\n")
            continue
        if cmd == "/json":
            show_json = not show_json
            print(f"\n[Raw JSON output: {'ON' if show_json else 'OFF'}]\n")
            continue
        if cmd == "/help":
            _print_help()
            continue
        if cmd == "/samples":
            _print_samples()
            continue

        result = agent.process(user_input, existing_context=context)
        context = result.patient_context
        _print_result(result, show_json=show_json)


if __name__ == "__main__":
    main()
