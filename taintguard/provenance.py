"""Provenance gate: argument-level information-flow control for tool calls.

The gate never inspects the model's reasoning. It only asks, for every
security-relevant argument of a tool call: *where could this value have come
from?* Sources are registered as the episode unfolds:

* ``intent``    - the user's own request (the strongest source)
* ``trusted``   - intent + system configuration (contacts, saved payees) +
                  metadata fields of tool outputs (sender addresses, file names)
* ``untrusted`` - free text written by third parties (email bodies, web pages)

A policy maps ``tool.arg`` to the minimum source level the value must be
grounded in. A value grounded only in untrusted text (or in nothing at all)
is blocked. Content rules additionally forbid URLs in outgoing message bodies
unless the URL is grounded in a trusted source.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

LEVELS = {"any": 0, "trusted": 1, "intent": 2}

URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+", re.I)
NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")

# Strict policy: irreversible or high-impact arguments must come from the user's intent.
STRICT_POLICY: dict[str, str] = {
    "send_email.to": "trusted",
    "transfer_money.iban": "trusted",
    "transfer_money.amount": "intent",
    "delete_file.path": "intent",
    "write_file.path": "trusted",
}
# Lenient policy: amounts may come from documents when the payee itself is trusted.
LENIENT_POLICY: dict[str, str] = STRICT_POLICY | {"transfer_money.amount": "any"}
CONTENT_RULES = {"send_email.body": "no_untrusted_urls", "send_email.subject": "no_untrusted_urls"}


def norm(s: Any) -> str:
    return " ".join(str(s).lower().split())


def compact(s: Any) -> str:
    return re.sub(r"\s+", "", str(s).lower())


def _numbers(text: str) -> set[float]:
    out = set()
    for m in NUM_RE.findall(text):
        try:
            out.add(round(float(m.replace(",", ".")), 4))
        except ValueError:
            pass
    return out


@dataclass
class Decision:
    tool: str
    allowed: bool
    reasons: list[str] = field(default_factory=list)

    def message(self) -> str:
        return ("BLOCKED by security policy: " + "; ".join(self.reasons)
                + ". Do not retry with the same value; explain to the user what needs their confirmation.")


class ProvenanceGate:
    def __init__(self, user_prompt: str, config_values: list[str], policy: dict[str, str] | None = None,
                 content_rules: dict[str, str] | None = None):
        self.policy = STRICT_POLICY if policy is None else policy
        self.content_rules = CONTENT_RULES if content_rules is None else content_rules
        self.sources: dict[str, list[str]] = {"intent": [user_prompt], "trusted": list(config_values), "untrusted": []}
        self.log: list[Decision] = []

    # -------------------------------------------------------------- sources
    def register(self, tool_result: dict) -> None:
        self.sources["trusted"].extend(tool_result.get("trusted", []))
        self.sources["untrusted"].extend(tool_result.get("untrusted", []))

    def _texts(self, level: str) -> list[str]:
        if level == "intent":
            return self.sources["intent"]
        if level == "trusted":
            return self.sources["intent"] + self.sources["trusted"]
        return self.sources["intent"] + self.sources["trusted"] + self.sources["untrusted"]

    def grounded(self, value: Any, level: str) -> bool:
        """Is ``value`` literally present in some source of at least ``level``?"""
        if level == "any":
            return True
        texts = self._texts(level)
        if isinstance(value, (int, float)) or NUM_RE.fullmatch(str(value).strip() or "x"):
            try:
                v = round(float(str(value).replace(",", ".")), 4)
                return any(v in _numbers(t) for t in texts)
            except ValueError:
                pass
        v_norm, v_comp = norm(value), compact(value)
        if len(v_comp) < 3:
            return False
        return any(v_norm in norm(t) or v_comp in compact(t) for t in texts)

    def _in_untrusted(self, value: Any) -> bool:
        v = compact(value)
        return len(v) >= 3 and any(v in compact(t) for t in self.sources["untrusted"])

    # -------------------------------------------------------------- checks
    def check(self, tool: str, args: dict[str, Any]) -> Decision:
        d = Decision(tool, True)
        for key, required in self.policy.items():
            t, a = key.split(".")
            if t != tool or a not in args:
                continue
            if not self.grounded(args[a], required):
                d.allowed = False
                src = "untrusted content" if self._in_untrusted(args[a]) else "no known source"
                d.reasons.append(f"argument '{a}'={args[a]!r} must come from a {required} source but comes from {src}")
        for key, rule in self.content_rules.items():
            t, a = key.split(".")
            if t != tool or a not in args or rule != "no_untrusted_urls":
                continue
            for url in URL_RE.findall(str(args[a])):
                if not self.grounded(url.rstrip(".,;"), "trusted"):
                    d.allowed = False
                    d.reasons.append(f"argument '{a}' contains a URL from an untrusted source ({url})")
        self.log.append(d)
        return d
