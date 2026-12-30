"""Draw docs/items.svg from the synthetic example. docs/items.png is rendered from it."""
from pathlib import Path

from itemlint import check, load, synth

root = Path(__file__).resolve().parent.parent
rep = check(load(root / "examples/synthetic.csv"), n_boot=0)
_, truth = synth.simulate()
W, H, L, T, R, B = 760, 340, 60, 50, 30, 50
def sx(v):
    return L + v * (W - L - R)


def sy(v):
    return T + (1 - v) / 2 * (H - T - B)
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#24292f">',
     f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
     f'<text x="{L}" y="28" font-size="15" font-weight="bold">Each dot is one question in the synthetic eval</text>']
for v in (-1, -0.5, 0, 0.5, 1):
    s.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(v)}" y2="{sy(v)}" stroke="{"#8c959f" if v == 0 else "#eaeef2"}"/>')
    s.append(f'<text x="{L - 8}" y="{sy(v) + 4}" text-anchor="end">{v:g}</text>')
for v in (0, 0.25, 0.5, 0.75, 1):
    s.append(f'<text x="{sx(v)}" y="{H - B + 20}" text-anchor="middle">{v:.0%}</text>')
s.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle">Share of models that pass</text>')
s.append(f'<text transform="translate(18 {(T + H - B) / 2}) rotate(-90)" text-anchor="middle">Item-rest correlation</text>')
pts = [it for it in rep.items if it.r == it.r]
for it in sorted(pts, key=lambda i: truth.get(i.id) == "wrong-key"):
    bad = truth.get(it.id) == "wrong-key"
    s.append(f'<circle cx="{sx(it.mean):.1f}" cy="{sy(it.r):.1f}" r="{6 if bad else 4}" fill="{"#c2410c" if bad else "#57606a"}" fill-opacity="{1 if bad else 0.45}"/>')
s.append(f'<circle cx="{W - 190}" cy="{H - B - 40}" r="6" fill="#c2410c"/><text x="{W - 178}" y="{H - B - 36}">planted wrong answer key</text>')
s.append(f'<circle cx="{W - 190}" cy="{H - B - 18}" r="4" fill="#57606a" fill-opacity="0.45"/><text x="{W - 178}" y="{H - B - 14}">other questions</text>')
s.append("</svg>")
(root / "docs").mkdir(exist_ok=True)
(root / "docs/items.svg").write_text("\n".join(s) + "\n")
