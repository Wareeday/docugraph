"""Create a 3-page sample contract (multi-hop facts + a ruled table) for demos and evaluation."""
import sys
from pathlib import Path

import fitz


def para(page, y, text, h=60, size=10.5):
    page.insert_textbox(fitz.Rect(72, y, 523, y + h), text, fontsize=size, fontname="helv")


def title(page, text):
    page.insert_text((72, 80), text, fontsize=16, fontname="hebo")


doc = fitz.open()
p1 = doc.new_page()
title(p1, "MASTER SERVICES AGREEMENT")
para(p1, 100, 'This Master Services Agreement (the "Agreement") is entered into on 1 March 2025 between Northwind Logistics LLC ("Northwind") and Halcyon Cloud Ltd ("Halcyon").', 50)
para(p1, 160, "1. Services. Halcyon shall provide the cloud hosting and support services described in Schedule A.", 40)
para(p1, 210, "2. Fees. Northwind shall pay the monthly fee stated in Schedule B within thirty days of invoice.", 40)
para(p1, 260, "12. Termination. Either party may terminate this Agreement for convenience by giving written notice within the notice period stated in Schedule B.", 50)

p2 = doc.new_page()
title(p2, "SCHEDULE A - SERVICES AND GUARANTEE")
para(p2, 100, "Halcyon Cloud Ltd is a wholly owned subsidiary of Orion Holdings plc. Orion Holdings plc irrevocably guarantees all payment and performance obligations of Halcyon under this Agreement.", 60)
para(p2, 170, "Services include managed Kubernetes hosting, 24/7 incident response and quarterly security reviews.", 40)

p3 = doc.new_page()
title(p3, "SCHEDULE B - COMMERCIAL TERMS")
rows = [("Item", "Value"), ("Monthly fee (USD)", "18,500"), ("Notice period for termination (days)", "60"),
        ("Late payment interest", "1.5% per month"), ("Uptime SLA", "99.9%")]
x0, y0, cw, rh = 72, 120, [270, 181], 26
for i, r in enumerate(rows):
    for j, cell in enumerate(r):
        rect = fitz.Rect(x0 + sum(cw[:j]), y0 + i * rh, x0 + sum(cw[: j + 1]), y0 + (i + 1) * rh)
        p3.draw_rect(rect, color=(0, 0, 0), width=0.8)
        p3.insert_text((rect.x0 + 6, rect.y1 - 8), cell, fontsize=10.5, fontname="hebo" if i == 0 else "helv")

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/samples/sample_contract.pdf")
out.parent.mkdir(parents=True, exist_ok=True)
doc.save(str(out))
print(f"wrote {out}")
