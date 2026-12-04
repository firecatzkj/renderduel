"""Build a local review of the verified first-release originals."""
import argparse
import html
import statistics
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import run_first_release as runner
from run_first_release import MODELS, OUT, PILOT, inputs, read, save, verify

NAMES = dict(zimage="Z-Image Turbo", qwen="Qwen 2.1 Turbo",
             flux="FLUX 3 Image Klein", moss="MOSS-Image-SFT")
ESC = html.escape


def review(phase):
    gate = read(OUT / (phase + "-verified.json"))
    indexed = {(e["case"], e["model"]): e["sha256"] for e in gate["outputs"]}
    cases = [c for c in inputs() if phase == "full" or c["id"] in PILOT]
    style = """body{font:16px system-ui,sans-serif;max-width:1500px;margin:auto;padding:18px;background:#fbfaf7;color:#222}h1{margin-bottom:5px}main{margin-top:30px}article{border-top:1px solid #aca89e;padding:12px 0 26px;scroll-margin:12px}h2{margin-bottom:8px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}figure{margin:0}img{width:100%;height:auto;display:block}figcaption{font-size:14px;margin:5px 0}a{color:#175349}nav a{margin-right:15px}li{margin:.25em}details{margin:.6em 0}@media(max-width:800px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}"""
    sections, records, nav = [], [], []
    cat = None
    if phase == "pilot":
        sheet = Image.new("RGB",(1000,len(cases)*204+24),"white")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default()
        for i, model in enumerate(MODELS):
            draw.text((250*i+8, 5), NAMES[model], fill="black", font=font)
    for row, c in enumerate(cases):
        if c["category"] != cat:
            cat = c["category"]
            nav.append(f'<a href="#{cat}">{ESC(cat.title())}</a>')
            sections.append(f'<h2 id="{cat}">{ESC(cat.title())}</h2>')
        figs = []
        for col,m in enumerate(MODELS):
            r = verify(c,m)
            assert indexed[c["id"],m] == r["sha256"]
            records.append(r)
            url = ESC(r["image"],quote=True)
            alt = ESC(f'{NAMES[m]}: {c["title"]}',quote=True)
            figs.append(f'<figure><figcaption><b>{NAMES[m]}</b> · {r["seconds"]:.1f} s · {r["peak_cuda_allocated_gib"]:.2f} GiB</figcaption><a href="{url}"><img loading="lazy" width="{c["width"]}" height="{c["height"]}" src="{url}" alt="{alt}"></a></figure>')
            if phase == "pilot":
                with Image.open(OUT/r["image"]) as im:
                    im.thumbnail((244,178))
                    sheet.paste(im,(250*col+(250-im.width)//2,24+204*row))
                draw.text((250*col+5,24+204*row+179),c["title"],fill="black",font=font)
        rubric = "".join(f'<li>{ESC(x)}</li>' for x in c["required_checks"])
        sections.append(f'<article id="{c["id"]}"><h3>{ESC(c["title"])}</h3><p>{ESC(c["prompt"])}</p><details><summary>Review criteria · {c["width"]} × {c["height"]}</summary><ul>{rubric}</ul></details><div class="grid">{"".join(figs)}</div></article>')
    assert len(records) == gate["count"] == len(indexed)
    title = "Pilot review" if phase == "pilot" else ("Comic camera continuity" if OUT.name == "comics-camera-continuity" else "Local image model comparison")
    doc = f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{style}</style><h1>{title}</h1><p>{len(cases)} English briefs · {len(records)} originals · RTX 4090 · seed 42</p><p>Generation time and peak PyTorch allocated GPU memory are shown for each output. Open an image to inspect the original.</p><nav>{"".join(nav)}</nav><main>{"".join(sections)}</main></html>'
    (OUT/("pilot.html" if phase == "pilot" else "index.html")).write_text(doc,encoding="utf8")
    if phase == "pilot":
        sheet.save(OUT/"pilot-contact.jpg",quality=90)
    totals = {}
    for m in MODELS:
        rows = [r for r in records if r["model"] == m]
        totals[m] = dict(images=len(rows), mean_seconds=statistics.mean(r["seconds"] for r in rows),
                         peak_allocated_gib=max(r["peak_cuda_allocated_gib"] for r in rows))
    save(OUT/(phase+"-summary.json"),dict(cases=len(cases),images=len(records),models=totals,
         categories={k:sum(r["category"]==k for r in records) for k in dict.fromkeys(c["category"] for c in cases)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["pilot","full"])
    parser.add_argument("--pack", choices=["comics-camera-continuity"])
    args = parser.parse_args()
    if args.pack:
        runner.select_pack(args.pack)
        OUT, PILOT = runner.OUT, runner.PILOT
    review(args.phase)
