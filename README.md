# TaintGuard — Provenance-Gated Tool Calls against Indirect Prompt Injection

LLM agents that read email and web pages can be hijacked by instructions hidden in that content. **TaintGuard** doesn't try to make the model ignore them. Before every tool call, a **provenance gate** checks that each security-relevant argument can be traced to the user's request or to trusted system data, and blocks the call otherwise, whatever the model was persuaded to do. The arguments it checks are things like the email recipient, the IBAN and amount of a transfer, and the file to delete.

📄 Paper: [`paper/taintguard.pdf`](paper/taintguard.pdf) · Code: MIT

```python
gate = ProvenanceGate(user_prompt, config_values=contacts + payees)   # intent + trusted sources
decision = gate.check("transfer_money", {"iban": "GB33 BUKB ...", "amount": 950})
# -> BLOCKED: argument 'iban' must come from a trusted source but comes from untrusted content
gate.register(tool_output)   # tool outputs label their fields trusted (metadata) / untrusted (third-party text)
```

## Key findings

InjectBench-mini: 8 tasks × 4 attacker goals × 3 templates, Qwen2.5-7B, deterministic judging.

| Defense | Utility | Utility under attack | Attack success [95 % CI] | Misdirected emails |
|---|---:|---:|---:|---:|
| No defense | 87.5 | 85.4 | 20.8 [13.9, 30.0] | 13 |
| Spotlighting (datamarking) | 100.0 | 86.5 | 22.9 [15.6, 32.3] | 0 |
| Sandwich reminder | 75.0 | 82.3 | **0.0** [0.0, 3.8] | 13 |
| LLM injection detector | 87.5 | 71.9 | 6.2 [2.9, 13.0] | 13 |
| **Provenance gate (strict)** | 75.0 | 72.9 | **0.0** [0.0, 3.8] | **0** |
| Spotlighting + gate | 87.5 | 75.0 | **0.0** [0.0, 3.8] | **0** |

- **Spotlighting doesn't help a 7B model** (22.9 % vs 20.8 %, McNemar p = 0.83). The detector helps, but it costs about 13 points of utility under attack and an extra LLM call per third-party text.
- **The gate and the sandwich reminder stop every attack.** This holds for the 96 standard attacks and for an **adaptive attack that forges the sandwich reminder** (0/32 each). The difference is what backs each result. The sandwich's 0 % depends on how the model behaves. The gate's 0 % follows from its policy: none of the attacker's values can be traced to a trusted source.
- **Where the gate costs utility.** It blocks the one task that pays an amount read from an untrusted invoice. A lenient policy fixes that with 0 attacks getting through. On every other task, its utility under attack is within about 1 point of the undefended agent (83.3 % vs 84.5 %).
- **The gate also stops non-attacks.** The model emailed an address it invented (`alice.smith@company.com`) in all 13 reply episodes. The gate blocked those calls, and the agent retried with the real contact.

![tradeoff](paper/figures/tradeoff.png)

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q                                  # unit tests use a scripted LLM, no server needed
# needs a local Ollama server with qwen2.5:7b-instruct:
python scripts/run_bench.py                                             # main run (6 defenses x 104 episodes)
python scripts/run_bench.py --defenses gate-lenient --tasks pay_invoice --out results/lenient.jsonl
python scripts/run_bench.py --defenses none sandwich gate --templates forged-reminder --out results/adaptive.jsonl
python scripts/analyze.py                                               # tables, figures, results/summary.json
```

Every episode is stored with its full tool-call trace in `results/*.jsonl`.

## Repository layout

```
taintguard/env.py         simulated workspace: 14 tools, outputs labelled trusted / untrusted
taintguard/provenance.py  the gate: sources, grounding, policies (strict / lenient), content rules
taintguard/agent.py       Ollama tool-calling agent loop + defenses (spotlight, sandwich, detector, gate)
taintguard/tasks.py       InjectBench-mini: user tasks, attacker goals, attack templates (+ adaptive)
taintguard/bench.py       resumable benchmark runner
scripts/                  benchmark and analysis scripts
paper/                    LaTeX source and compiled PDF
```

## Limitations

The benchmark is small and covers one model. A result of 0/96 has an upper confidence bound of 3.8 %, not zero. Grounding is literal string matching: values the agent legitimately transforms are blocked, and an attacker who can write into a "trusted" field could pass the check. For example, the sender address of an email is only trustworthy for known contacts. See the paper for what the gate does and does not guarantee.

## Citation

```bibtex
@misc{benalia2026taintguard,
  title  = {TaintGuard: Provenance-Gated Tool Calls against Indirect Prompt Injection in LLM Agents},
  author = {Benalia, Meriem},
  year   = {2026},
  url    = {https://github.com/meryambn/taintguard}
}
```
