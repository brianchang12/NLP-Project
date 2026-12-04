"""
make_tables.py

Builds every results table from the four evaluation runs. It never loads the
model. It only reads results/<condition>.jsonl, so you can rerun it as often
as you like, for example after adding a new bin type.

Tables (each one is printed and written as LaTeX to tables/)
  headline   accuracy, no-answer count, flips, and a p-value per condition,
             over all problems
  bins_<x>   accuracy per bin for each bin type in BIN_TYPES, with the change
             from baseline within the same bin in parentheses and a p-value
             against baseline. Bin types are sentence length and solution steps
  bin_ids    which problem ids are in each bin
  flips      problems that were right on baseline and then either gave a wrong
             answer or no final answer. A missing answer is not counted as wrong.
             Stars mark wrong answers that used the distractor's number.
  mentions   for each distractor placement, how often the reasoning mentions
             the distractor, and whether that answer is right or wrong.
             per_problem.csv also has a mentioned_<condition> column (1 or 0)
             so the same check can be sliced per problem

It also saves each finished condition as one JSON file, results/<condition>.json
(the .jsonl files stay as the working files the eval scripts append to).

To add a bin type, write a function that takes one row of
distractors_final.json and returns a number, then add an entry to BIN_TYPES.

Usage (from the repo root):
  python nlp_project/src/nlp_project/scripts/make_tables.py
  python nlp_project/src/nlp_project/scripts/make_tables.py --tables-dir data/results/latex

Reads data/distractors/distractors_final.json and data/results/ (both located
from this file, not the working directory).
"""

import argparse
import json
import math
import os
import re
import textwrap
import urllib.request
from pathlib import Path

# Reuse the evaluation code so problems, sentence units and answer numbers
# are read exactly the same way as during the runs.
from eval_baseline import (
    CONDITIONS, LABELS, distractor_number, load_rows, numbers_in,
    question_units, read_results, results_path,
)

# The finished runs live under the package data directory. eval_baseline.py
# still defaults to results/ at the repo root, so do not import that path.
_PKG = Path(__file__).resolve().parents[1]
RESULTS_DIR = str(_PKG / "data" / "results")
TABLES_DIR = str(Path(RESULTS_DIR) / "latex")


# =======================================================================
# 1. Problem properties (one function per bin type)
# =======================================================================
# Every property is measured on the ORIGINAL problem, so a problem sits in
# the same bin under all four conditions.

def problem_length(row: dict) -> int:
    """Sentences in the original problem, counting the question. Uses the same
    units as the distractor positions (a trailing '(Round ...)' note is part
    of the question)."""
    return len(question_units(row["question"]))


_STEPS = None  # filled the first time reasoning_steps() is called
# Same file the Hugging Face GSM8K test split is built from, in the same order,
# so problem idx still addresses the test example. Read as JSONL so table
# building does not import datasets/pyarrow.
GSM8K_TEST_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)


def count_steps(solution: str) -> int:
    """Reasoning steps in a GSM8K solution = number of <<calculator>> annotations.
    A few solutions have none, so fall back to counting solution lines."""
    n = solution.count("<<")
    if n == 0:
        n = len([ln for ln in solution.split("####")[0].splitlines() if ln.strip()])
    return n


def gsm8k_answers() -> list[str]:
    """GSM8K test solutions, one per line of the original test.jsonl."""
    path = os.path.join(RESULTS_DIR, "gsm8k_test.jsonl")
    if not os.path.exists(path):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        urllib.request.urlretrieve(GSM8K_TEST_URL, path)
    with open(path) as f:
        return [json.loads(line)["answer"] for line in f if line.strip()]


def reasoning_steps(row: dict) -> int:
    """Calculations in the GSM8K solution. distractors_final.json has no
    solutions, so the GSM8K test file is downloaded once and the counts are
    cached in results/steps.json."""
    global _STEPS
    if _STEPS is None:
        cache = os.path.join(RESULTS_DIR, "steps.json")
        if os.path.exists(cache):
            with open(cache) as f:
                _STEPS = {int(k): v for k, v in json.load(f).items()}
        else:
            answers = gsm8k_answers()
            _STEPS = {}
            for r in load_rows():
                sol = answers[r["idx"]]
                # Sanity check: the saved gold answer must match GSM8K's.
                assert sol.split("####")[-1].strip().replace(",", "") == r["gold"], r["idx"]
                _STEPS[r["idx"]] = count_steps(sol)
            os.makedirs(RESULTS_DIR, exist_ok=True)
            with open(cache, "w") as f:
                json.dump(_STEPS, f)
    return _STEPS[row["idx"]]


# =======================================================================
# 2. Bin types: edit this list to add, remove or re-cut bins
# =======================================================================
# name   used for the LaTeX file name (tables/bins_<name>.tex)
# title  printed above the table
# value  function: one row of distractors_final.json -> a number
# bins   (label, lowest value, highest value), covering every problem

BIN_TYPES = [
    {
        "name": "length",
        "title": "problem length (sentences in the original problem)",
        "value": problem_length,
        "p_value": False,
        "bins": [("3 sentences", 3, 3), ("4 sentences", 4, 4), ("5+ sentences", 5, 99)],
    },
    {
        "name": "steps",
        "title": "reasoning steps (calculations in the GSM8K solution)",
        "value": reasoning_steps,
        "p_value": False,
        "bins": [("1-2 steps", 1, 2), ("3 steps", 3, 3), ("4 steps", 4, 4), ("5+ steps", 5, 99)],
    },
]


def bin_label(value, bins) -> str:
    """Return the label of the bin a value falls into."""
    for label, lo, hi in bins:
        if lo <= value <= hi:
            return label
    raise ValueError(f"value {value} fits no bin; widen the bins in BIN_TYPES")


# =======================================================================
# 3. Statistics
# =======================================================================

# Words that do not identify a distractor sentence. A mention requires the
# distractor's number plus one remaining word that the original question
# does not already use, so a calculation that happens to land on the same
# number does not count.
_MENTION_STOP = set(
    "a an the of to for in on at by with from and or is are was were be been "
    "being it its this that these those has have had he she they his her their "
    "not but if then so as than per every each into out over after before about "
    "while when where which who one two".split()
)


def content_words(text: str) -> set[str]:
    """Content words of a sentence, lowercased, for the mention check."""
    return {w for w in re.findall(r"[a-z']+", (text or "").lower())
            if w not in _MENTION_STOP and len(w) > 3}


def mentions_distractor(row: dict, output: str) -> bool:
    """True when the reasoning brings up this problem's distractor.

    The check uses only the text before the Final answer line. The distractor's
    number has to appear there, and so does a word from the distractor sentence
    that is not already in the original question."""
    reasoning = re.split(r"final answer", output or "", flags=re.I)[0]
    num = distractor_number(row["distractor"])
    if num is None or num not in numbers_in(reasoning):
        return False
    extra = content_words(row["distractor"]) - content_words(row["question"])
    return bool(extra & content_words(reasoning))


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs
    (b = correct->wrong, c = wrong->correct). A binomial test with p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def spearman(xs, ys) -> float:
    """Spearman rank correlation (average ranks for ties), no scipy needed.
    Used to report how much two bin types overlap."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else float("nan")


# =======================================================================
# 4. Formatting helpers (text and LaTeX)
# =======================================================================

def fmt_p(p: float, tex: bool = False) -> str:
    """p-values below 0.001 are shown as <0.001 instead of 0.000."""
    if p < 0.001:
        return "$<$0.001" if tex else "<0.001"
    return f"{p:.3f}"


def fmt_drop(x: float) -> str:
    return f"{x:+.1f}"


def tex_drop(x: float) -> str:
    """LaTeX needs a real minus sign: -6.5 -> $-$6.5."""
    return ("$-$" if x < 0 else "+") + f"{abs(x):.1f}"


def ids_text(ids) -> str:
    return ", ".join(str(i) for i in sorted(ids)) if ids else "none"


def wrap(text: str) -> str:
    """Indent and wrap a long id list for printing."""
    return textwrap.fill(text, width=100, initial_indent="    ", subsequent_indent="    ")


def print_table(title: str, header: list, rows: list):
    """Print a simple aligned text table."""
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = "  ".join("-" * w for w in widths)
    print(f"\n{title}\n{line}")
    print("  ".join(str(h).ljust(w) for h, w in zip(header, widths)))
    print(line)
    for r in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))
    print(line)


def latex_text(value) -> str:
    # % starts a comment in LaTeX, and & starts the next cell.
    return str(value).replace("%", "\\%").replace("&", "\\&")


def stacked(*lines) -> str:
    """A column title broken over several lines, so the table stays narrow."""
    return "\\shortstack{" + "\\\\".join(latex_text(line) for line in lines) + "}"


def write_tex(name: str, colspec: str, header: list, rows: list, tex_header=None,
              tight: bool = False):
    """Write a booktabs tabular to tables/<name>.tex. In the paper, put it
    inside your own table environment with \\input{tables/<name>.tex} and add
    \\usepackage{booktabs}.

    tex_header replaces the printed header when a column title needs LaTeX,
    such as a line break. tight uses a smaller font and narrower gaps."""
    os.makedirs(TABLES_DIR, exist_ok=True)
    header_cells = tex_header if tex_header is not None else [latex_text(h) for h in header]
    # Lets LaTeX Workshop build tables.tex when one of these fragments is open.
    lines = ["% !TEX root = tables.tex"]
    if tight:
        lines.append("{\\small\\setlength{\\tabcolsep}{4pt}%")
    lines += [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
              " & ".join(header_cells) + " \\\\", "\\midrule"]
    lines += [" & ".join(latex_text(c) for c in r) + " \\\\" for r in rows]
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if tight:
        lines.append("}")
    lines.append("")
    with open(os.path.join(TABLES_DIR, f"{name}.tex"), "w") as f:
        f.write("\n".join(lines))


def write_viewer(sections: list[tuple[str, str]], note: str = ""):
    """Write tables.tex, a document that includes every fragment and compiles to a PDF.

    Wide tables are scaled to the page. Open tables.tex in LaTeX Workshop and
    use View LaTeX PDF. Opening a fragment works too, because each one points
    at this file with a % !TEX root comment.
    """
    parts = [
        "\\documentclass{article}",
        "\\usepackage[landscape,margin=0.55in]{geometry}",
        "\\usepackage{booktabs}",
        "\\usepackage{array}",
        "\\usepackage{graphicx}",
        "\\newsavebox{\\tablebox}",
        "\\begin{document}",
        "No answer is an output with no \\texttt{Final answer} line. "
        "It is its own outcome, not a wrong answer, and it is left out of the accuracy. "
        "Correct is the number of matching final answers. "
        "Incorrect is the number of final answers that do not match. "
        "Accuracy is correct divided by correct plus incorrect. "
        "The McNemar p-value is an exact two-sided test against baseline "
        "on problems where both runs produced a final answer, "
        "comparing a right answer that became wrong with a wrong answer that became right.",
        "",
    ]
    if note:
        parts += [note, ""]
    for title, name in sections:
        # Scale a table down only when it is wider than the page. Always
        # scaling to \\textwidth stretches a narrow table across the margins.
        parts += [
            f"\\section*{{{title}}}",
            "\\begin{center}",
            f"\\sbox{{\\tablebox}}{{\\input{{{name}.tex}}}}",
            "\\ifdim\\wd\\tablebox>\\textwidth",
            "  \\resizebox{\\textwidth}{!}{\\usebox{\\tablebox}}",
            "\\else",
            "  \\usebox{\\tablebox}",
            "\\fi",
            "\\end{center}",
        ]
    parts += ["\\end{document}", ""]
    os.makedirs(TABLES_DIR, exist_ok=True)
    with open(os.path.join(TABLES_DIR, "tables.tex"), "w") as f:
        f.write("\n".join(parts) + "\n")


# =======================================================================
# 5. Building the tables
# =======================================================================

def load_finished_results(all_ids: list) -> dict:
    """Read each condition's results. A condition counts only when it covers
    every problem, so a half-finished run never shows up in the tables."""
    results = {}
    for c in CONDITIONS:
        recs = read_results(results_path(c, RESULTS_DIR))
        if recs and all(i in recs for i in all_ids):
            results[c] = recs
        elif recs:
            print(f"Skipping {c}: only {len(recs)}/{len(all_ids)} problems done")
        else:
            print(f"Skipping {c}: no results yet")
    return results


def main():
    global TABLES_DIR
    parser = argparse.ArgumentParser(description="Build results tables from finished eval runs.")
    parser.add_argument(
        "--tables-dir",
        default=TABLES_DIR,
        help="Folder for the LaTeX tables (default: data/results/latex).",
    )
    args = parser.parse_args()
    TABLES_DIR = args.tables_dir

    rows = load_rows()
    all_ids = [r["idx"] for r in rows]
    row_by_id = {r["idx"]: r for r in rows}

    results = load_finished_results(all_ids)
    if "baseline" not in results:
        print("Run eval_baseline.py first: every table compares against the baseline condition.")
        return
    conds = [c for c in CONDITIONS if c in results]
    positions = [c for c in conds if c != "baseline"]
    clean = results["baseline"]
    labels = {**LABELS, "baseline": "Baseline"}

    def answered(rec) -> bool:
        """A final-answer line was parsed. Cut-off outputs are a third outcome,
        not a wrong answer."""
        return rec["parse"] == "final_answer_line"

    def is_wrong(rec) -> bool:
        """A final answer was given and it does not match the gold answer."""
        return answered(rec) and not rec["correct"]

    def acc(c, ids):
        """Accuracy (%) among problems that produced a final answer.
        Outputs with no final answer are left out of both the numerator and
        the denominator."""
        scored = [i for i in ids if answered(results[c][i])]
        if not scored:
            return 0.0
        return 100 * sum(results[c][i]["correct"] for i in scored) / len(scored)

    def no_answer(c, ids):
        """Problems whose output has no Final answer line."""
        return sum(not answered(results[c][i]) for i in ids)

    # ---- Table 1: headline ---------------------------------------------------
    # Flips: correct on baseline -> wrong with the distractor (and the reverse).
    head = ["Condition", "n", "Accuracy (%)", "Correct", "Incorrect", "No answer",
            "Correct to wrong", "Wrong to correct", "McNemar p-value"]
    txt, tex = [], []
    for c in conds:
        a = acc(c, all_ids)
        n_correct = sum(results[c][i]["correct"] for i in all_ids)
        n_incorrect = sum(is_wrong(results[c][i]) for i in all_ids)
        missing = str(no_answer(c, all_ids))
        counts = [n_correct, n_incorrect]
        if c == "baseline":
            txt.append([labels[c], len(all_ids), f"{a:.1f}"] + counts + [missing] + ["-"] * 3)
            tex.append([labels[c], str(len(all_ids)), f"{a:.1f}"] + [str(x) for x in counts] + [missing] + ["--"] * 3)
            continue
        # Only pairs where both runs gave a final answer. A missing answer is
        # not a wrong answer, so it does not enter the flip counts or the test.
        paired = [i for i in all_ids if answered(clean[i]) and answered(results[c][i])]
        b = sum(clean[i]["correct"] and is_wrong(results[c][i]) for i in paired)
        g = sum(is_wrong(clean[i]) and results[c][i]["correct"] for i in paired)
        p = mcnemar_p(b, g)
        txt.append([labels[c], len(all_ids), f"{a:.1f}"] + counts + [missing, b, g, fmt_p(p)])
        tex.append([labels[c], str(len(all_ids)), f"{a:.1f}"] + [str(x) for x in counts] + [missing, str(b), str(g),
                    fmt_p(p, tex=True)])
    print_table("Table 1. Accuracy by condition (all problems)", head, txt)
    tex_header = [
        "Condition", "n",
        stacked("Accuracy", "(%)"),
        "Correct",
        "Incorrect",
        stacked("No", "answer"),
        stacked("Correct", "to wrong"),
        stacked("Wrong", "to correct"),
        stacked("McNemar", "p-value"),
    ]
    write_tex("headline", "@{}lrrrrrrrr@{}", head, tex, tex_header=tex_header, tight=True)
    viewer = [("Accuracy by condition (all problems)", "headline")]

    # ---- One table per bin type ---------------------------------------------
    # Rows are bins, columns are conditions. A distractor accuracy cell also
    # shows, in parentheses, the change from baseline within the SAME bin, which
    # separates "this bin is harder" from "distractors hurt more here".
    values = {}       # bin type name -> {problem id: value}
    membership = []   # (bin type name, bin label, ids) for the id table
    for t_num, bt in enumerate(BIN_TYPES, start=2):
        values[bt["name"]] = {i: bt["value"](row_by_id[i]) for i in all_ids}
        label_of = {i: bin_label(v, bt["bins"]) for i, v in values[bt["name"]].items()}

        show_p = bt.get("p_value", True)
        head = ["Bin", "n"]
        tex_header = ["Bin", "n"]
        for c in conds:
            if show_p:
                head.append(labels[c])
                tex_header.append(labels[c])
                if c != "baseline":
                    head.append("McNemar p-value")
                    tex_header.append("McNemar p-value")
            else:
                head.append(f"{labels[c]} (%)")
                tex_header.append(stacked(labels[c], "(%)"))
        n_metric = len(head) - 2
        txt, tex = [], []
        for label, _, _ in bt["bins"]:
            ids = [i for i in all_ids if label_of[i] == label]
            membership.append((bt["name"], label, ids))
            if not ids:
                txt.append([label, 0] + ["-"] * n_metric)
                tex.append([label, "0"] + ["--"] * n_metric)
                continue
            base = acc("baseline", ids)
            t_cells, x_cells = [], []
            for c in conds:
                a = acc(c, ids)
                if c == "baseline":
                    t_cells.append(f"{a:.1f}")
                    x_cells.append(f"{a:.1f}")
                else:
                    cell_t = f"{a:.1f} ({fmt_drop(a - base)})"
                    cell_x = f"{a:.1f} ({tex_drop(a - base)})"
                    if show_p:
                        paired = [i for i in ids if answered(clean[i]) and answered(results[c][i])]
                        b = sum(clean[i]["correct"] and is_wrong(results[c][i]) for i in paired)
                        g = sum(is_wrong(clean[i]) and results[c][i]["correct"] for i in paired)
                        p_value = mcnemar_p(b, g)
                        t_cells += [cell_t, fmt_p(p_value)]
                        x_cells += [cell_x, fmt_p(p_value, tex=True)]
                    else:
                        t_cells.append(cell_t)
                        x_cells.append(cell_x)
            txt.append([label, len(ids)] + t_cells)
            tex.append([label, str(len(ids))] + x_cells)
        note = ("[accuracy %, change vs. baseline in parentheses; "
                "McNemar p-value is against baseline in that bin]" if show_p else
                "[accuracy %, change vs. baseline in parentheses]")
        print_table(f"Table {t_num}. Accuracy by {bt['title']}  {note}", head, txt)
        colspec = "lr" + "".join("r" if c == "baseline" or not show_p else "rr" for c in conds)
        name = f"bins_{bt['name']}"
        write_tex(name, colspec, head, tex, tex_header=tex_header)
        viewer.append((f"Accuracy by {bt['title']}", name))
    t_next = len(BIN_TYPES) + 2

    # How much the bin types overlap (e.g. long problems also needing more
    # steps). Worth one sentence in the paper.
    names = list(values)
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            x, y = names[a_i], names[b_i]
            rho = spearman([values[x][i] for i in all_ids], [values[y][i] for i in all_ids])
            print(f"\nSpearman correlation between {x} and {y}: {rho:.2f}")

    # ---- Which problems are in each bin --------------------------------------
    print(f"\nTable {t_next}. Problem ids in each bin")
    for name, label, ids in membership:
        print(f"  {name} / {label} (n={len(ids)}):\n{wrap(ids_text(ids))}")
    write_tex("bin_ids", "llrp{0.62\\linewidth}", ["Bin type", "Bin", "n", "Problem ids"],
              [[name.capitalize(), label, str(len(ids)), ids_text(ids)]
               for name, label, ids in membership])
    viewer.append(("Problem ids in each bin", "bin_ids"))

    # ---- Flips, and whether the model used the distractor's number -----------
    # "Used the distractor number": the distractor's number shows up in the
    # model's reasoning for that condition but NOT in its baseline reasoning, so
    # the model likely calculated with it rather than getting derailed some
    # other way.
    if positions:
        txt, tex, lists = [], [], []
        for c in positions:
            flips = [i for i in all_ids if clean[i]["correct"] and is_wrong(results[c][i])]
            no_ans = [i for i in all_ids if clean[i]["correct"] and not answered(results[c][i])]
            used = []
            for i in flips:
                num = distractor_number(row_by_id[i]["distractor"])
                if (num is not None and num in numbers_in(results[c][i]["output"])
                        and num not in numbers_in(clean[i]["output"])):
                    used.append(i)
            marked = ", ".join(f"{i}*" if i in used else str(i) for i in flips) or "none"
            txt.append([labels[c], len(flips), len(no_ans), len(used)])
            tex.append([labels[c], str(len(flips)), str(len(no_ans)), str(len(used)), marked])
            lists.append((labels[c], len(flips), marked))
        head = ["Condition", "Correct to wrong", "Correct to no answer", "Used distractor number", "Problem ids"]
        print_table(f"Table {t_next + 1}. Flips (correct on baseline, wrong answer or no answer)",
                    head[:4], txt)
        for label, n, marked in lists:
            print(f"  {label} (n={n}, * = used distractor number):\n{wrap(marked)}")
        write_tex("flips", "lrrrp{0.45\\linewidth}", head, tex)
        viewer.append(("Flips (correct on baseline, then a wrong answer or no answer)", "flips"))

    # ---- Did the reasoning mention the distractor, and was the answer right ---
    # Same rule as distractor_mentions.md. "Mentioned, wrong, baseline correct"
    # is a right answer that became wrong in a response that brought the
    # distractor up. Mentioning it does not by itself prove the sentence caused
    # the error. mention_flags feeds per_problem.csv below.
    mention_flags = {}
    if positions:
        mention_flags = {
            c: {i: mentions_distractor(row_by_id[i], results[c][i].get("output") or "")
                for i in all_ids}
            for c in positions
        }
        head = ["Condition", "Mentioned (%)", "Accuracy (%)", "Correct", "Incorrect", "No answer",
                "Correct to wrong", "Wrong to correct", "McNemar p-value"]
        txt, tex = [], []
        for c in positions:
            n_right = n_recover = n_wrong = n_flip = n_none = 0
            for i in all_ids:
                if not mention_flags[c][i]:
                    continue
                rec, base = results[c][i], clean[i]
                if not answered(rec):
                    n_none += 1
                    continue
                if rec["correct"]:
                    n_right += 1
                    if is_wrong(base):
                        n_recover += 1
                else:
                    n_wrong += 1
                    if base["correct"]:
                        n_flip += 1
            # Same columns as the headline table, restricted to responses whose
            # reasoning mentions the distractor. Accuracy leaves out no-answer.
            # McNemar compares correct-to-wrong with wrong-to-correct, and only
            # when both runs gave a final answer.
            n_mentioned = n_right + n_wrong + n_none
            n_scored = n_right + n_wrong
            # Share of all responses for this condition, not just scored ones.
            mentioned = f"{100 * n_mentioned / len(all_ids):.1f}" if all_ids else "-"
            accuracy = f"{100 * n_right / n_scored:.1f}" if n_scored else "-"
            p = mcnemar_p(n_flip, n_recover)
            row = [labels[c], mentioned, accuracy, n_right, n_wrong, n_none, n_flip, n_recover, fmt_p(p)]
            txt.append(row)
            tex.append([labels[c], mentioned, accuracy, str(n_right), str(n_wrong),
                        str(n_none), str(n_flip), str(n_recover), fmt_p(p, tex=True)])
        print_table(f"Table {t_next + 2}. Distractor mentioned in the reasoning", head, txt)
        tex_header = [
            "Condition",
            stacked("Mentioned", "(%)"),
            stacked("Accuracy", "(%)"),
            "Correct",
            "Incorrect",
            stacked("No", "answer"),
            stacked("Correct", "to wrong"),
            stacked("Wrong", "to correct"),
            stacked("McNemar", "p-value"),
        ]
        write_tex("mentions", "@{}lrrrrrrrr@{}", head, tex, tex_header=tex_header, tight=True)
        viewer.append(("Distractor mentioned in the reasoning", "mentions"))

    # ---- Answer parsing check -------------------------------------------------
    # Outputs without a 'Final answer' line or cut off at the token limit are
    # worth reading before trusting the numbers.
    for c in conds:
        fb = [i for i in all_ids if results[c][i]["parse"] != "final_answer_line"]
        tr = [i for i in all_ids if results[c][i]["truncated"]]
        if fb or tr:
            print(f"\n[{c}] no 'Final answer' line: {ids_text(fb)}; hit token limit: {ids_text(tr)}")

    # ---- Final results as plain JSON ------------------------------------------
    # The .jsonl files are the working files (append-friendly, so runs can
    # resume). Once a condition is complete, also save it as one JSON file,
    # sorted by problem id, with the run settings and summary numbers on top.
    run_info_path = os.path.join(RESULTS_DIR, "run_info.json")
    run_info = json.load(open(run_info_path)) if os.path.exists(run_info_path) else {}
    for c in conds:
        recs = [results[c][i] for i in sorted(all_ids)]
        out = {
            "condition": c,
            "run_info": run_info,
            "n": len(recs),
            "accuracy": round(acc(c, all_ids), 2),
            "results": recs,
        }
        with open(os.path.join(RESULTS_DIR, f"{c}.json"), "w") as f:
            json.dump(out, f, indent=2)
    print(f"\nFinal results saved as JSON: "
          + ", ".join(f"{RESULTS_DIR}/{c}.json" for c in conds))

    # ---- One row per problem, for your own slicing ----------------------------
    mention_cols = [f"mentioned_{c}" for c in positions]
    no_answer_cols = [f"no_answer_{c}" for c in conds]
    with open(os.path.join(RESULTS_DIR, "per_problem.csv"), "w") as f:
        f.write(",".join(["idx"] + names + [f"correct_{c}" for c in conds]
                         + no_answer_cols + mention_cols) + "\n")
        for i in all_ids:
            f.write(",".join([str(i)] + [str(values[n][i]) for n in names]
                             + [str(int(results[c][i]["correct"])) for c in conds]
                             + [str(int(not answered(results[c][i]))) for c in conds]
                             + [str(int(mention_flags[c][i])) for c in positions]) + "\n")
    write_viewer(viewer)
    print(f"\nLaTeX tables written to {TABLES_DIR}/ (open tables.tex to build a PDF), "
          f"per-problem results to {RESULTS_DIR}/per_problem.csv")


if __name__ == "__main__":
    main()
