"""Generate the LaTeX tables and figure of the revised ablation, prompt-fallback and taxonomy sections
directly from results/analysis/replay_analysis.json, so no number is transcribed by hand.

Usage: python make_replay_tables.py <replay_analysis.json> <out_dir>
"""
import json
import sys
from pathlib import Path

R = json.load(open(sys.argv[1], encoding="utf-8"))
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
ORDER = ["gpt-oss-20b", "gpt-oss-120b", "nemotron-nano", "nemotron-super"]
HEAD = r"Index $\backslash$ Generate & gpt-oss-20b & gpt-oss-120b & nemotron-nano & nemotron-super & Row mean \\"


def pct(x):
    return f"{x:.1f}\\%"


def signed(x):
    return "0.0" if round(x, 1) == 0 else f"{x:+.1f}"


def ci(b):
    return f"${signed(b['obs'])}$ & $[{b['ci'][0]:.1f}, {b['ci'][1]:.1f}]$"


def matrix(key, caption, label, bold_diag=True):
    m = R["matrices"][key]
    lines = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering", r"\begin{tabular}{lrrrrr}", r"\toprule", HEAD, r"\midrule"]
    for i in ORDER:
        cells = [(r"\textbf{" + pct(m[i][g]) + "}") if (g == i and bold_diag) else pct(m[i][g]) for g in ORDER]
        rm = sum(m[i][g] for g in ORDER) / 4
        lines.append(f"{i} & " + " & ".join(cells) + f" & {pct(rm)} \\\\")
    lines.append(r"\midrule")
    lines.append("Column mean & " + " & ".join(pct(sum(m[i][g] for i in ORDER) / 4) for g in ORDER) + r" & \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
    return "\n".join(lines) + "\n"


files = {}
files["gen_clean_em_matrix.tex"] = matrix(
    "custom|clean_em",
    "Exact match across the index/generation matrix under the article's prompt, controlled replay "
    "(200 questions per cell). Diagonal = matched. Raw and clean EM coincide under this prompt except for one "
    "answer, so a single matrix is shown.", "tab:clean-em-matrix")
files["gen_citation_matrix.tex"] = matrix(
    "default|citation",
    "Citation-marker rate across the index/generation matrix under GraphRAG's default prompt, controlled replay. "
    "Under the article's prompt the rate is 0.0\\% in every cell except nemotron-nano reading its own index (0.5\\%, one answer).",
    "tab:citation-matrix")

# within contrasts (custom)
wc = R["within_contrasts"]
L = [r"\begin{table}[H]", r"\centering",
     r"\caption{Within-index and within-generator contrasts under the article's prompt, controlled replay. ``Own'' is the matched cell; ``foreign'' is the mean of the three mismatched cells that share the model's index (left) or its generation role (right).}",
     r"\label{tab:within-contrasts}", r"\small", r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering",
     r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
     r" & \multicolumn{4}{c}{Index fixed, generator varied} & \multicolumn{4}{c}{Generator fixed, index varied} \\",
     r" & \multicolumn{2}{c}{EM} & \multicolumn{2}{c}{Cont.-gold} & \multicolumn{2}{c}{EM} & \multicolumn{2}{c}{Cont.-gold} \\",
     r"Model & Own & Foreign & Own & Foreign & Own & Foreign & Own & Foreign \\", r"\midrule"]
for x in ORDER:
    e, c = wc[f"custom|clean_em|{x}"], wc[f"custom|contains_gold|{x}"]
    L.append(f"{x} & {pct(e['own'])} & {pct(e['index_fixed_foreign_gen'])} & {pct(c['own'])} & {pct(c['index_fixed_foreign_gen'])} & "
             f"{pct(e['own'])} & {pct(e['gen_fixed_foreign_index'])} & {pct(c['own'])} & {pct(c['gen_fixed_foreign_index'])} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
files["gen_within_contrasts.tex"] = "\n".join(L) + "\n"

# matched vs mismatched under both prompts
gm, bm = R["group_means"], R["boot_mismatch_minus_match"]
names = [("raw_em", "Raw EM"), ("clean_em", "Clean EM"), ("f1", "Token F1"), ("contains_gold", "Cont.-gold"),
         ("citation", "Citation rate"), ("abstained", "Abstention")]
L = [r"\begin{table}[H]", r"\centering",
     r"\caption{Matched vs.\ mismatched pairings under each prompt, controlled replay (800 matched and 2,400 mismatched answers per prompt). $\Delta$ is mismatched minus matched in percentage points, with its 95\% bootstrap interval over questions ($B=5{,}000$, resamples applied jointly to all cells).}",
     r"\label{tab:matched-mismatched-bootstrap}", r"\small", r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering",
     r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
     r" & \multicolumn{4}{c}{Article's prompt} & \multicolumn{4}{c}{GraphRAG default prompt} \\",
     r"Metric & Matched & Mismatched & $\Delta$ & 95\% CI & Matched & Mismatched & $\Delta$ & 95\% CI \\", r"\midrule"]
for k, n in names:
    L.append(f"{n} & {pct(gm['custom|matched'][k])} & {pct(gm['custom|mismatched'][k])} & {ci(bm['custom'][k])} & "
             f"{pct(gm['default|matched'][k])} & {pct(gm['default|mismatched'][k])} & {ci(bm['default'][k])} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
files["gen_matched_mismatched.tex"] = "\n".join(L) + "\n"

# prompt effect pooled over all 16 cells
bd = R["boot_default_minus_custom"]["all"]
L = [r"\begin{table}[H]", r"\centering",
     r"\caption{Effect of the prompt, pooled over all sixteen cells (3,200 answers per prompt), controlled replay. $\Delta$ is default minus article's prompt in percentage points, with its 95\% bootstrap interval over questions ($B=5{,}000$).}",
     r"\label{tab:prompt-effect}", r"\small", r"\begin{tabular}{lrrrr}", r"\toprule",
     r"Metric & Article's prompt & Default prompt & $\Delta$ & 95\% CI \\", r"\midrule"]
for k, n in names:
    L.append(f"{n} & {pct(gm['custom|all'][k])} & {pct(gm['default|all'][k])} & {ci(bd[k])} \\\\")
L.append(f"Answers with markdown & {pct(R['markdown_rate']['custom'])} & {pct(R['markdown_rate']['default'])} & & \\\\")
L.append(f"Median answer length (words) & {R['answer_words_median']['custom']:.0f} & {R['answer_words_median']['default']:.0f} & & \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
files["gen_prompt_effect.tex"] = "\n".join(L) + "\n"

# taxonomy table
CATS = [("abstained", "Abstained", "Matches the abstention regex"),
        ("exact_match", "Exact match", "Raw EM $=1$"),
        ("citation_artefact", "Citation artefact", "Raw EM $=0$, but EM $=1$ once citation footers and markdown are stripped"),
        ("correct_verbose", "Correct, verbose", "Gold answer contained in a longer, non-exact answer"),
        ("retrieval_miss", "Retrieval miss", "Gold answer absent from the retrieved context"),
        ("generation_error", "Generation error", "Gold answer in context, no abstention, answer still wrong")]
T = R["taxonomy"]
cols = [("custom|matched", 800), ("custom|mismatched", 2400), ("default|matched", 800), ("default|mismatched", 2400)]
L = [r"\begin{table}[H]", r"\centering",
     r"\caption{Answer outcomes by prompt and pairing, controlled replay, with answer counts in parentheses. Categories are assigned in the listed priority order; percentages are rounded to one decimal.}",
     r"\label{tab:taxonomy}", r"\small", r"\begin{adjustwidth}{-\extralength}{0cm}", r"\centering",
     r"\begin{tabular}{l p{4.6cm} rrrr}", r"\toprule",
     r" & & \multicolumn{2}{c}{Article's prompt} & \multicolumn{2}{c}{Default prompt} \\",
     r"Category & Definition & Matched & Mismatched & Matched & Mismatched \\", r"\midrule"]
for k, n, d in CATS:
    vals = []
    for col, tot in cols:
        c = T[col].get(k, 0)
        vals.append(f"{100 * c / tot:.1f}\\% ({c:,})".replace(",", "{,}"))
    L.append(f"{n} & {d} & " + " & ".join(vals) + r" \\")
L += [r"\midrule", r"Total & & (800) & (2{,}400) & (800) & (2{,}400) \\", r"\bottomrule", r"\end{tabular}", r"\end{adjustwidth}", r"\end{table}"]
files["gen_taxonomy_table.tex"] = "\n".join(L) + "\n"

# taxonomy figure: two bars, pooled per prompt
COL = {"abstained": "tax1", "exact_match": "tax2", "citation_artefact": "tax3", "correct_verbose": "tax4",
       "retrieval_miss": "tax5", "generation_error": "tax6"}
WHITE = {"abstained", "generation_error"}
F = [r"\begin{figure}[t]", r"\centering",
     r"\definecolor{tax1}{HTML}{2A78D6}", r"\definecolor{tax2}{HTML}{EB6834}", r"\definecolor{tax3}{HTML}{1BAF7A}",
     r"\definecolor{tax4}{HTML}{EDA100}", r"\definecolor{tax5}{HTML}{E87BA4}", r"\definecolor{tax6}{HTML}{008300}",
     r"\begin{tikzpicture}[", r"  font=\scriptsize,", r"  seg/.style={draw=white, line width=0.6pt, fill=#1},",
     r"  key/.style={draw=white, fill=#1, minimum width=3mm, minimum height=3mm, inner sep=0pt}", r"]",
     r"% Segment widths: share of answers x 120mm, from results/analysis/replay_analysis.json"]
small = []
for row, (key, label) in enumerate((("custom|all", "Article's prompt"), ("default|all", "Default prompt"))):
    y0, y1 = -9 * row, -9 * row + 6
    x = 0.0
    for k, _, _ in CATS:
        share = T[key].get(k, 0) / 3200
        w = 120 * share
        if w > 0:
            F.append(rf"\path[seg={COL[k]}] ({x:.2f}mm,{y0}mm) rectangle ({x + w:.2f}mm,{y1}mm);")
            if share >= 0.05:
                F.append(rf"\node{'[text=white]' if k in WHITE else ''} at ({x + w / 2:.2f}mm,{y0 + 3}mm) {{{100 * share:.1f}\%}};")
            else:
                small.append(f"the {label.lower().replace(chr(39), chr(39))} {dict((a, b) for a, b, _ in CATS)[k].lower()} share is {100 * share:.1f}\\%")
        x += w
    F.append(rf"\node[anchor=east] at (-1.5mm,{y0 + 3}mm) {{{label}}};")
F += [r"\foreach \col/\lab [count=\i from 0] in {tax1/Abstained, tax2/Exact match, tax3/Citation artefact} {",
      r"  \node[key=\col] at (\i*40mm+2mm,-14mm) {};", r"  \node[anchor=west] at (\i*40mm+4mm,-14mm) {\lab};", r"}",
      r"\foreach \col/\lab [count=\i from 0] in {tax4/{Correct, verbose}, tax5/Retrieval miss, tax6/Generation error} {",
      r"  \node[key=\col] at (\i*40mm+2mm,-19mm) {};", r"  \node[anchor=west] at (\i*40mm+4mm,-19mm) {\lab};", r"}",
      r"\end{tikzpicture}",
      r"\caption{Answer outcomes under the article's prompt and under GraphRAG's default prompt, pooled over all sixteen cells (3,200 answers each), controlled replay, in the priority order of Table~\ref{tab:taxonomy} from left to right. Segments under 5\% are not labelled"
      + (": " + "; ".join(small) + "." if small else ".") + "}",
      r"\label{fig:taxonomy}", r"\end{figure}"]
files["gen_taxonomy_figure.tex"] = "\n".join(F) + "\n"

# appendix matrices (article's prompt, plus default-prompt clean EM and contains-gold)
app = [r"\section{Supplementary Ablation Results}", r"\label{app:ablation-matrices}", "",
       r"This appendix reports the remaining index-model/generation-model matrices of the controlled replay (Section~\ref{sec:experimental-setup}), "
       r"using the same $4\times4$ layout as Table~\ref{tab:clean-em-matrix}: rows are the index-building model, columns the generation model, diagonal the "
       r"matched (self-paired) condition. Tables~\ref{tab:f1-matrix}--\ref{tab:abstention-matrix} use the article's prompt, "
       r"Table~\ref{tab:gold-context-matrix} holds for both prompts, and Tables~\ref{tab:default-raw-em-matrix}--\ref{tab:default-cg-matrix} use "
       r"GraphRAG's default prompt. Latency is not reported for the replay, whose direct API calls do not include GraphRAG's retrieval step; "
       r"GraphRAG latencies for the matched cells are in Table~\ref{tab:main-results}.", ""]
app.append(matrix("custom|f1", "Token-level F1 under the article's prompt across the index/generation matrix, controlled replay.", "tab:f1-matrix"))
app.append(matrix("custom|contains_gold", "Answer-contains-gold under the article's prompt across the index/generation matrix, controlled replay.", "tab:contains-gold-matrix"))
app.append(matrix("custom|abstained", "Abstention rate under the article's prompt across the index/generation matrix, controlled replay.", "tab:abstention-matrix"))
app.append(matrix("custom|gold_in_context", "Gold-in-context across the index/generation matrix. Constant across each row because retrieval depends only on the index.", "tab:gold-context-matrix", bold_diag=False))
app.append(matrix("default|raw_em", "Raw exact match under GraphRAG's default prompt across the index/generation matrix, controlled replay.", "tab:default-raw-em-matrix"))
app.append(matrix("default|clean_em", "Clean exact match under GraphRAG's default prompt across the index/generation matrix, controlled replay.", "tab:default-clean-em-matrix"))
app.append(matrix("default|contains_gold", "Answer-contains-gold under GraphRAG's default prompt across the index/generation matrix, controlled replay.", "tab:default-cg-matrix"))
files["gen_appendix_matrices.tex"] = "\n".join(app) + "\n"

# risk profiles (discussion)
rp = R["risk_profiles_custom"]
prof = {"nemotron-nano": "Confidently wrong", "gpt-oss-20b": "Balanced", "gpt-oss-120b": "Conservative", "nemotron-super": "Confident, right"}
L = [r"\begin{table}[H]", r"\centering",
     r"\caption{Generation-model risk profile under the article's prompt, pooled over the four indexes (800 answers per model), controlled replay.}",
     r"\label{tab:risk-profiles}", r"\small", r"\begin{tabular}{lrrrrl}", r"\toprule",
     r"Model & EM & Cont.-gold & Abstain & Gen.\ err.\ & Profile \\", r"\midrule"]
for g in ORDER:
    L.append(f"{g} & {pct(rp[g]['clean_em'])} & {pct(rp[g]['contains_gold'])} & {pct(rp[g]['abstained'])} & {pct(rp[g]['generation_error'])} & {prof[g]} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
files["gen_risk_profiles.tex"] = "\n".join(L) + "\n"

for name, text in files.items():
    (OUT / name).write_text(text, encoding="utf-8")
    print("wrote", name)
