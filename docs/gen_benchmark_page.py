"""Generate docs/benchmarks.html from the committed benchmark file (no hand-typed numbers)."""
import re, html, sys, pathlib, collections

root = pathlib.Path(__file__).resolve().parents[1]
src = root / "benchmarks" / "baseline-20261207-fa5cb20.txt"
text = src.read_text(encoding="utf-8")
lines = text.splitlines()

passes, fails = [], []
for ln in lines:
    m = re.match(r"\s*(PASS|FAIL):\s*(\S+)", ln)
    if m:
        (passes if m.group(1) == "PASS" else fails).append(m.group(2))
total = len(passes) + len(fails)

def prefix(name):
    return name.split("_")[0]

by = collections.OrderedDict()
for n in passes + fails:
    p = prefix(n)
    b = by.setdefault(p, [0, 0])
    b[0 if n in passes else 1] += 1

# latency lines like "AVG ... 8011 ms" are located, not assumed
lat = [ln.strip() for ln in lines if re.search(r"\bms\b", ln)]
summary_line = next((ln.strip() for ln in lines if "TEST SUMMARY" in ln), "")

rows = "\n".join(
    f"<tr><td><code>{html.escape(p)}</code></td><td>{p_}</td><td>{f}</td><td>{p_+f}</td><td>{(100*p_/(p_+f)):.0f}%</td></tr>"
    for p, (p_, f) in by.items()
)
fail_items = "\n".join(f"<li><code>{html.escape(f)}</code></li>" for f in fails)
pass_items = "\n".join(f"<li><code>{html.escape(p)}</code></li>" for p in passes)

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Benchmark — Trace Integrity Detector</title>
<meta name="description" content="Committed baseline for trace-integrity-detector: {len(passes)} pass / {len(fails)} fail of {total} hand-written cases, with every failing case named. Apache-2.0, Cincinnatus Management LLC.">
<style>
:root{{color-scheme:light dark;--fg:#1a1a1a;--muted:#555;--bg:#fff;--card:#f6f6f6;--link:#0b57d0;--code:#eef;}}
@media (prefers-color-scheme:dark){{:root{{--fg:#e8e8e8;--muted:#aaa;--bg:#111;--card:#1b1b1b;--link:#8ab4f8;--code:#1e1e2a;}}}}
*{{box-sizing:border-box}}
body{{margin:0;font:16px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--fg);background:var(--bg)}}
main{{max-width:820px;margin:0 auto;padding:2rem 1.25rem 4rem}}
h1{{font-size:1.9rem;margin:0 0 .25rem}}
h2{{font-size:1.25rem;margin:2rem 0 .5rem}}
.sub{{color:var(--muted);margin:0 0 1.5rem}}
code,pre{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}
code{{background:var(--code);padding:.1em .35em;border-radius:4px}}
table{{border-collapse:collapse;width:100%;font-size:.95rem}}
th,td{{border:1px solid var(--muted);padding:.4rem .6rem;text-align:left}}
th{{background:var(--card)}}
.card{{background:var(--card);border-radius:10px;padding:1rem 1.25rem;margin:1rem 0}}
a{{color:var(--link)}}
.big{{font-size:1.05rem}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:1.25rem}}
@media (max-width:640px){{.cols{{grid-template-columns:1fr}}}}
ul{{margin:.4rem 0;padding-left:1.3rem;font-size:.92rem}}
footer{{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--muted);color:var(--muted);font-size:.9rem}}
</style>
</head>
<body>
<main>
<h1>Benchmark</h1>
<p class="sub">Trace Integrity Detector · committed baseline, every failure named</p>

<div class="card">
<p class="big"><strong>{len(passes)} pass / {len(fails)} fail</strong> of {total} hand-written cases ({100*len(passes)/total:.1f}%). This is a weak baseline and we are stating it as such.</p>
<p>Source file: <code>benchmarks/{html.escape(src.name)}</code> · committed to the repository · summary line as written: <code>{html.escape(summary_line)}</code></p>
</div>

<h2>By verdict class</h2>
<table>
<tr><th>Prefix</th><th>Pass</th><th>Fail</th><th>Total</th><th>Rate</th></tr>
{rows}
</table>

<h2>Every failing case</h2>
<ul>
{fail_items}
</ul>

<h2>Every passing case</h2>
<ul>
{pass_items}
</ul>

<h2>Measured timings (as recorded)</h2>
<ul>
{''.join(f'<li><code>{html.escape(l)}</code></li>' for l in lat)}
</ul>

<p>Reproduce it yourself: clone the repository, install, and run the test suite as described in the README. The numbers above are read from the committed file by <code>docs/gen_benchmark_page.py</code>; nothing on this page is typed by hand.</p>

<footer>Trace Integrity Detector · Cincinnatus Management LLC · Apache-2.0 · <a href="https://github.com/cincinnatus-management/trace-integrity-detector">Source</a> · <a href="./index.html">Docs</a> · <a href="./budget.html">Budget</a></footer>
</main>
</body>
</html>
"""
out = root / "docs" / "benchmarks.html"
out.write_text(page, encoding="utf-8")
print(f"wrote {out} ({len(passes)} pass / {len(fails)} fail of {total})")
