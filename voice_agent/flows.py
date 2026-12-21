"""Guided support flows and contextual follow-up builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class FlowField:
    """A single step/input inside a guided support flow."""

    key: str
    label: str
    kind: Literal["segmented", "text"]
    options: tuple[str, ...] = ()
    placeholder: str = ""
    required: bool = True


@dataclass(frozen=True)
class GuidedFlow:
    """Structured multi-step support diagnostic or onboarding workflow."""

    id: str
    title: str
    icon: str
    description: str
    fields: tuple[FlowField, ...]


GUIDED_FLOWS: tuple[GuidedFlow, ...] = (
    GuidedFlow(
        id="quickstart",
        title="Onboarding & setup",
        icon=":material/rocket_launch:",
        description="Get a tailored installation and first-run checklist from the docs.",
        fields=(
            FlowField(
                key="environment",
                label="Target environment",
                kind="segmented",
                options=("Python SDK", "REST / HTTP", "CLI", "Docker / Cloud"),
            ),
            FlowField(
                key="goal",
                label="What are you trying to set up?",
                kind="text",
                placeholder="e.g., Authenticate and make my first API request",
            ),
        ),
    ),
    GuidedFlow(
        id="troubleshoot",
        title="Troubleshoot an error",
        icon=":material/troubleshoot:",
        description="Diagnose an error message or unexpected behavior step by step.",
        fields=(
            FlowField(
                key="stage",
                label="Where does the issue happen?",
                kind="segmented",
                options=("Auth / Keys", "SDK / Code", "Rate Limits", "Deployment"),
            ),
            FlowField(
                key="symptom",
                label="Error message or symptom",
                kind="text",
                placeholder="e.g., 401 Unauthorized when calling /v1/crawl",
            ),
            FlowField(
                key="tried",
                label="What have you checked already? (optional)",
                kind="text",
                placeholder="e.g., Verified API key in .env",
                required=False,
            ),
        ),
    ),
    GuidedFlow(
        id="auth_config",
        title="Auth & configuration check",
        icon=":material/verified_user:",
        description="Verify required keys, permissions, and environment configuration.",
        fields=(
            FlowField(
                key="scope",
                label="Configuration area",
                kind="segmented",
                options=("API Keys & Tokens", "Webhooks", "Quotas & Limits", "SDK Options"),
            ),
            FlowField(
                key="question",
                label="Specific config question",
                kind="text",
                placeholder="e.g., Which scopes or headers are required?",
            ),
        ),
    ),
    GuidedFlow(
        id="walkthrough",
        title="Feature walkthrough",
        icon=":material/menu_book:",
        description="Walk through how a feature works, with a spoken summary and examples.",
        fields=(
            FlowField(
                key="depth",
                label="Explanation depth",
                kind="segmented",
                options=("Quick overview", "Step-by-step guide", "Production best practices"),
            ),
            FlowField(
                key="topic",
                label="Feature or concept",
                kind="text",
                placeholder="e.g., Batch indexing, filtering, or pagination",
            ),
        ),
    ),
)

FLOWS_BY_ID: dict[str, GuidedFlow] = {flow.id: flow for flow in GUIDED_FLOWS}

STARTER_SUGGESTIONS: dict[str, str] = {
    ":material/key: Authentication setup": "How do I authenticate API requests?",
    ":material/bolt: Quickstart guide": "Give me a concise quickstart checklist from the documentation.",
    ":material/troubleshoot: Common errors": "What are the most common errors and how do I fix them?",
}


def build_flow_prompts(flow_id: str, values: dict[str, str]) -> tuple[str, str]:
    """Build ``(user_display_prompt, rag_search_query)`` for a completed guided flow."""
    flow = FLOWS_BY_ID[flow_id]
    parts: list[str] = []
    search_terms: list[str] = []

    for field in flow.fields:
        val = (values.get(field.key) or "").strip()
        if not val:
            continue
        parts.append(f"- **{field.label}:** {val}")
        search_terms.append(val)

    details = "\n".join(parts)
    display_prompt = (
        f"**Guided flow — {flow.title}**\n{details}\n\n"
        "Please provide a structured resolution and step-by-step checklist grounded in the docs."
    )
    search_query = f"{flow.title}: " + " | ".join(search_terms)
    return display_prompt, search_query


def build_followup_map(followups: list[str]) -> dict[str, str]:
    """Create pill label -> prompt mapping with Material icons."""
    icons = (":material/arrow_forward:", ":material/build:", ":material/checklist:")
    result: dict[str, str] = {}
    for idx, text in enumerate(followups[:3]):
        clean = text.strip()
        if not clean:
            continue
        icon = icons[idx % len(icons)]
        label = f"{icon} {clean}"
        result[label] = clean
    return result
