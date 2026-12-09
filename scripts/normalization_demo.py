"""Raw vs. normalized Qubee text comparison (grading-day demo #1).

Live:     python scripts/normalization_demo.py "Obbo ተስፋዬ ka’uun ''nagaa'' jedhe።"
Examples: python scripts/normalization_demo.py --examples docs/figures/normalization
          (writes normalization_examples.csv, plus a PNG table when matplotlib is installed)
"""

from __future__ import annotations

import argparse
import csv
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.normalize import normalize_qubee_asr, normalize_qubee_text, script_profile  # noqa: E402

# Verbatim substrings of Sagalee train transcripts and XL-Sum Oromo articles, except the
# row marked Synthetic.
EXAMPLES = [
    ("Sagalee", "Backtick used as hudhaa", "Qabiyyeerratti hundaa`uun faaruu waaqaa, dachee, jaalalaa, biyyaa,"),
    ("Sagalee", "'' used as quotation marks", "''Biyyoonni lamaan fedhii qabaatani jennaan Itoophiyaan fayyadamuu ni dandeessi."),
    ("Sagalee", "Inline [brackets] around spoken words", "sochiiwwan amantiifi bulchiinsota maatii tokkorraa kaanitti daddarban [dynasty] jalatti dabarsite."),
    ("XL-Sum", "Curly apostrophe as hudhaa", "miseensa koree hoji-raawwachiiftuu Adda Bilisummaa Oromoo kan ta’an Aab Mikaa’el Booran."),
    ("XL-Sum", "URL inside article", "Marsariitii ejansicha https://www.ethiopianpassportservices.gov.et/#/ jedhuun"),
    ("XL-Sum", "Curly quotes", "“Aara malee homaa hin agarre,” jechuun miseensi maatichaa"),
    ("XL-Sum", "Curly apostrophe, en dash", "Ta’us garuu - gaaffiin inni guddaa – tatamsa’ina vaayirasichaa ni dhaabuu"),
    ("XL-Sum", "Zero-width characters", "\u200b\u200b\u200bDhaabbileen mirga gaazexeessitootaaf falman akka CPJ fi"),
    ("XL-Sum", "Code-switch: Ethiopic punctuation", "dhimmoota siyaasaa qeequu ta'usaa ni yaadatu. ። Sababiiwwan diraamaan kun"),
    ("XL-Sum", "Code-switch: Amharic in Ge'ez script", "afaan Amaaraan qoosee ture: _\"ፔፕሲ ኮካ ኮላው ከከተማ ጠፍቶ_"),
    ("Synthetic", "Broadcast non-speech tags (not from data)", "[muuziqaa] Oduu guyyaa har'aa (applause) dhaggeeffadhaa."),
]


def compare(text: str) -> dict:
    return {
        "raw": text,
        "normalize_qubee_text": normalize_qubee_text(text),
        "normalize_qubee_asr": normalize_qubee_asr(text),
        "non_latin_tokens": " ".join(script_profile(text)["non_latin_tokens"]),
    }


def print_comparison(text: str) -> None:
    row = compare(text)
    print(f"RAW          : {row['raw']!r}")
    print(f"TEXT (display): {row['normalize_qubee_text']}")
    print(f"ASR (scoring) : {row['normalize_qubee_asr']}")
    if row["non_latin_tokens"]:
        print(f"Non-Latin in : {row['non_latin_tokens']}")


def write_examples(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"source": s, "rule": r, **compare(t)} for s, r, t in EXAMPLES]
    with open(out_dir / "normalization_examples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; wrote CSV only")
        return

    def wrap(s: str, width: int) -> str:
        return "\n".join(textwrap.wrap(repr(s)[1:-1] if any(ord(c) in range(0x200B, 0x2010) for c in s) else s, width))

    cols = [("Rule (source)", 26), ("Raw input", 44), ("normalize_qubee_text\n(summarizer / display)", 44), ("normalize_qubee_asr\n(Whisper / WER)", 44)]
    cells = [[f"{r['rule']}\n({r['source']})", r["raw"], r["normalize_qubee_text"], r["normalize_qubee_asr"]] for r in rows]
    wrapped = [[wrap(c, cols[j][1]) for j, c in enumerate(row)] for row in cells]
    heights = [max(c.count("\n") + 1 for c in row) for row in wrapped]
    total = sum(heights) + 2.2
    fig_h = 0.24 * total + 0.6
    fig, ax = plt.subplots(figsize=(17, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, total)
    ax.axis("off")
    xs = [0.0, 0.15, 0.43, 0.715]
    y = total
    for (name, _), x in zip(cols, xs):
        ax.text(x + 0.005, y - 0.15, name, fontsize=9.5, fontweight="bold", va="top", family=["DejaVu Sans", "Noto Sans Ethiopic"])
    y -= 2.2
    for i, (row, h) in enumerate(zip(wrapped, heights)):
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y - h), 1, h, color="#f1f5f9", zorder=0))
        for j, (c, x) in enumerate(zip(row, xs)):
            ax.text(x + 0.005, y - 0.15, c, fontsize=8.6, va="top", family=["DejaVu Sans", "Noto Sans Ethiopic"],
                    color=["#334155", "#b91c1c", "#1d4ed8", "#0f766e"][j])
        y -= h
    ax.set_title("Qubee normalization: raw vs. cleaned text (src/normalize.py)", fontsize=12, fontweight="bold", loc="left")
    fig.tight_layout()
    fig.savefig(out_dir / "normalization_examples.png", dpi=150, bbox_inches="tight")
    print(f"wrote {out_dir / 'normalization_examples.csv'} and {out_dir / 'normalization_examples.png'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="text to normalize (live demo)")
    ap.add_argument("--examples", type=Path, help="write the curated example table to this directory")
    args = ap.parse_args()
    if args.examples:
        write_examples(args.examples)
    if args.text:
        print_comparison(" ".join(args.text))
    if not args.examples and not args.text:
        for _, rule, text in EXAMPLES:
            print(f"--- {rule}")
            print_comparison(text)


if __name__ == "__main__":
    main()
