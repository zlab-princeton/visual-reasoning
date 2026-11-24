"""Credentials for an OpenAI-compatible chat completions endpoint."""

import os


def auth_headers():
    token = os.environ["JUDGE_API_KEY"]
    header = os.environ.get("JUDGE_AUTH_HEADER", "Authorization")
    return {header: f"Bearer {token}" if header.lower() == "authorization" else token}
