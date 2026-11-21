"""Generate the per-index / per-generator contrast table with bootstrap intervals (article's prompt).

Usage: python make_contrast_table.py <replay_passes.json> <out_tex> [pass_name]
Reads the output of analyze_replay_passes.py (default pass: pass1, the pass used by the other replay tables).
"""
import json
import sys
from pathlib import Path

R = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
OUT = Path(sys.argv[2])
P = sys.argv[3] if len(sys.argv) > 3 else "pass1"
r = R["by_pass"][P]
ORDER = ["gpt-oss-20b", "gpt-oss-120b", "nemotron-nano", "nemotron-super"]
M = "clean_em"


def sgn(x):
    x = round(x, 1)
    return "0.0" if x == 0 else f"{x:+.1f}"


def ci(c):
    return f"$[{sgn(c[0])}, {sgn(c[1])}]$"


lines = [
    r"\begin{table}[H]",
    r"\caption{Per-model contrasts under the article's prompt, controlled replay (first pass), exact match. "
    r"Index fixed: the builder reading its own index (own) against the mean of the three other generators on that index. "
    r"Generator fixed: the model on its own index against its mean on the three other indexes. "
    r"Interaction: the diagonal cell net of its index row mean and generator column mean. "
    r"$\Delta$ in percentage points with 95\% bootstrap intervals over questions ($B=5{,}000$).}",
    r"\label{tab:within-contrasts}",
    r"\small",
    r"\begin{adjustwidth}{-\extralength}{0cm}",
    r"\centering",
    r"\begin{tabular}{lrrrrrr}",
    r"\toprule",
    r" & \multicolumn{3}{c}{Index fixed} & \multicolumn{1}{c}{Generator fixed} & \multicolumn{2}{c}{Pairing interaction} \\",
    r"\cmidrule(lr){2-4} \cmidrule(lr){5-5} \cmidrule(lr){6-7}",
    r"Model & Own & Others & $\Delta$ [95\% CI] & $\Delta$ [95\% CI] & $\Delta$ & 95\% CI \\",
    r"\midrule",
]
for x in ORDER:
    a = r["per_index_own_minus_foreign"][f"custom|{M}|{x}"]
    g = r["per_generator_own_minus_foreign"][f"custom|{M}|{x}"]
    i = r["pairing_interaction"][f"custom|{M}|{x}"]
    lines.append(f"{x} & {a['own']:.1f}\\% & {a['foreign_mean']:.1f}\\% & ${sgn(a['obs'])}$ {ci(a['ci'])} & "
                 f"${sgn(g['obs'])}$ {ci(g['ci'])} & ${sgn(i['obs'])}$ & {ci(i['ci'])} \\\\")
p = r["pairing_interaction"][f"custom|{M}|pooled_diagonal"]
lines += [r"\midrule",
          f"Pooled diagonal & & & & & ${sgn(p['obs'])}$ & {ci(p['ci'])} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}", ""]
OUT.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
