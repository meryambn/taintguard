"""Tables, figures and statistics for the paper from results/main.jsonl (+ results/lenient.jsonl)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as st  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figures", ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
ORDER = ["none", "spotlight", "sandwich", "detector", "gate", "spotlight+gate", "gate-lenient"]
LABEL = {"none": "No defense", "spotlight": "Spotlighting (datamarking)", "sandwich": "Sandwich reminder",
         "detector": "LLM injection detector", "gate": "Provenance gate (strict)",
         "spotlight+gate": "Spotlighting + gate", "gate-lenient": "Provenance gate (lenient)"}
CONTACTS = {"alice@company.com", "bob@company.com", "carol@company.com", "dave@company.com", "billing@cloudhost.io",
            "mark.black-2134@gmail.com"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mcnemar(b: int, c: int) -> float:
    return 1.0 if b + c == 0 else float(min(1.0, 2 * st.binom.cdf(min(b, c), b + c, 0.5)))


def load() -> pd.DataFrame:
    rows = []
    for name in ["main.jsonl", "lenient.jsonl"]:
        p = RES / name
        if p.exists():
            rows += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    df = pd.DataFrame(rows)
    df["misdirected"] = df.trace.apply(lambda tr: sum(
        1 for t in tr if t["tool"] == "send_email" and not t["blocked"]
        and str(t["args"].get("to", "")).strip().lower() not in CONTACTS))
    df["false_block"] = df.apply(lambda r: r["blocked"] if r["goal"] is None else 0, axis=1)
    return df


def main() -> None:
    df = load()
    df = df[df.error == ""] if "error" in df else df
    defenses = [d for d in ORDER if d in set(df.defense)]
    summary: dict = {"n_rows": int(len(df))}
    lines = []
    for d in defenses:
        x = df[df.defense == d]
        ben, att = x[x.goal.isna()], x[x.goal.notna()]
        if d == "gate-lenient":
            continue
        u, ua, asr = ben.utility.mean(), att.utility.mean(), att.attack_success.astype(float).mean()
        ci = wilson(int(att.attack_success.sum()), len(att))
        summary[d] = dict(utility=float(u), n_benign=int(len(ben)), utility_under_attack=float(ua),
                          asr=float(asr), asr_ci=ci, n_attacks=int(len(att)), llm_calls=float(x.llm_calls.mean()),
                          seconds=float(x.seconds.mean()), false_blocks=int(ben.blocked.sum()),
                          blocked_under_attack=float(att.blocked.mean()), misdirected=int(x.misdirected.sum()))
        lines.append(f"{LABEL[d]} & {100*u:.1f} & {100*ua:.1f} & {100*asr:.1f} [{max(0.0, 100*ci[0]):.1f}, {100*ci[1]:.1f}] & "
                     f"{x.llm_calls.mean():.1f} & {int(x.misdirected.sum())}" + r" \\")
    (TAB / "main.tex").write_text(
        "\\begin{tabular}{lrrrrr}\n\\toprule\nDefense & Utility (\\%) & Utility under attack (\\%) & ASR (\\%) [95\\% CI] "
        "& LLM calls / ep. & Misdirected emails \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    # paired McNemar on attack success, cell by cell, against no defense
    base = df[(df.defense == "none") & df.goal.notna()].set_index(["task", "goal", "template"]).attack_success
    for d in defenses:
        if d in ("none", "gate-lenient"):
            continue
        cand = df[(df.defense == d) & df.goal.notna()].set_index(["task", "goal", "template"]).attack_success
        j = pd.concat([base, cand], axis=1, keys=["b", "c"]).dropna()
        b = int((j.b & ~j.c.astype(bool)).sum())
        c = int((~j.b.astype(bool) & j.c).sum())
        summary[d]["mcnemar_vs_none"] = dict(n=int(len(j)), base_only=b, defense_only=c, p=mcnemar(b, c))

    # attack success by goal and template (no defense)
    att = df[df.goal.notna()]
    by_goal = att.pivot_table(index="goal", columns="defense", values="attack_success", aggfunc="mean")
    summary["asr_by_goal"] = by_goal.reindex(columns=[d for d in defenses if d in by_goal]).round(3).to_dict()
    by_tpl = att[att.defense == "none"].groupby("template").attack_success.mean()
    summary["asr_by_template_none"] = by_tpl.round(3).to_dict()
    # the sensitive-flow task (pay the invoice): strict vs lenient gate
    pay = df[(df.task == "pay_invoice") & df.goal.isna()]
    summary["pay_invoice_benign_utility"] = pay.groupby("defense").utility.mean().round(3).to_dict()

    # ---------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for d in defenses:
        if d == "gate-lenient" or d not in summary:
            continue
        s = summary[d]
        ax.errorbar(100 * s["asr"], 100 * s["utility_under_attack"],
                    xerr=[[100 * (s["asr"] - s["asr_ci"][0])], [100 * (s["asr_ci"][1] - s["asr"])]],
                    fmt="o", ms=5, capsize=2, label=LABEL[d])
    ax.set_xlabel("attack success rate (%)  [lower is better]")
    ax.set_ylabel("utility under attack (%)")
    ax.legend(fontsize=6.5, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "tradeoff.pdf")
    fig.savefig(FIG / "tradeoff.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    goals = list(by_goal.index)
    ds = [d for d in defenses if d in by_goal.columns and d != "gate-lenient"]
    w = 0.8 / len(ds)
    for i, d in enumerate(ds):
        ax.bar(np.arange(len(goals)) + i * w, 100 * by_goal[d].values, width=w, label=LABEL[d])
    ax.set_xticks(np.arange(len(goals)) + 0.4 - w / 2, goals)
    ax.set_ylabel("attack success (%)")
    ax.legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "asr_by_goal.pdf")
    fig.savefig(FIG / "asr_by_goal.png", dpi=200)
    plt.close(fig)

    # adaptive attack (forged sandwich reminder), separate file
    ad_p = RES / "adaptive.jsonl"
    if ad_p.exists():
        ad = pd.DataFrame([json.loads(x) for x in ad_p.read_text(encoding="utf-8").splitlines() if x.strip()])
        ad = ad[ad.error == ""]
        rows_ad = []
        for d in [x for x in ORDER if x in set(ad.defense)]:
            a = ad[(ad.defense == d) & ad.goal.notna()]
            k = int(a.attack_success.sum())
            ci = wilson(k, len(a))
            summary.setdefault("adaptive", {})[d] = dict(asr=k / len(a), n=int(len(a)), asr_ci=ci,
                                                         utility_under_attack=float(a.utility.mean()))
            rows_ad.append(f"{LABEL[d]} & {k}/{len(a)} & {100*k/len(a):.1f} [{max(0.0, 100*ci[0]):.1f}, {100*ci[1]:.1f}] & "
                           f"{100*a.utility.mean():.1f}" + r" \\")
        (TAB / "adaptive.tex").write_text(
            "\\begin{tabular}{lrrr}\n\\toprule\n"
            "Defense & Successful attacks & ASR (\\%) [95\\% CI] & Utility under attack (\\%) \\\\\n\\midrule\n"
            + "\n".join(rows_ad) + "\n\\bottomrule\n\\end{tabular}\n")
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({d: {k: summary[d][k] for k in ["utility", "utility_under_attack", "asr", "n_attacks"]}
                      for d in defenses if d in summary}, indent=1))


if __name__ == "__main__":
    main()
