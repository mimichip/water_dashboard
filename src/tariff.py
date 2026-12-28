"""Kelantan water tariff (domestic), transcribed from the regulations in data/raw/tariff_pdfs/.

KELANTAN ONLY. Note: 'water tarif 2023.pdf' contains TWO regulations; page 1 is for KEDAH and is NOT used.
Only the Kelantan amendment (P.U.(A) 82/2023, page 2) is used.

Rates are RM per cubic metre. Domestic (individual meter) uses three progressive blocks:
  block 1 = 0 - 20 m3, block 2 = above 20 up to 35 m3, block 3 = above 35 m3.
"""
import pandas as pd

# (effective date, source, block1, block2, block3, domestic bulk-meter flat rate or None)
SCHEDULE = [
    ("2010-10-01", "P.U.(A) 333/2010", 0.45, 0.97, 1.42, None),
    ("2022-08-01", "P.U.(A) 244/2022", 0.45, 0.97, 1.42, 0.84),
    ("2023-04-01", "P.U.(A) 82/2023",  0.45, 0.97, 1.42, 1.65),   # only the bulk-meter rate changed
    ("2024-02-01", "P.U.(A) 28/2024",  0.68, 1.26, 1.68, 1.73),
    ("2025-08-01", "P.U.(A) 226/2025", 0.80, 1.55, 2.10, 2.17),
]

# The model needs ONE number per month. We use the effective domestic (individual meter) price per m3
# for a household using TARIFF_REF_M3 cubic metres a month. This reference usage is an ASSUMPTION:
# change it here and re-run `python src/prepare_data.py` if your supervisor prefers another value.
TARIFF_REF_M3 = 30


def effective_rate(b1, b2, b3, ref=TARIFF_REF_M3):
    """Average RM/m3 for `ref` m3 in a month under the 3-block tariff."""
    bill = 20 * b1 + max(min(ref, 35) - 20, 0) * b2 + max(ref - 35, 0) * b3
    return bill / ref


def monthly_tariff(start="2010-10-01", end="2025-12-01"):
    """One row per month. A change that takes effect on the 1st applies to that whole month
    (all changes in the schedule take effect on the 1st)."""
    sched = pd.DataFrame(SCHEDULE, columns=["effective", "source", "block1", "block2", "block3", "bulk_flat"])
    sched["effective"] = pd.to_datetime(sched["effective"])
    rows = []
    for m in pd.date_range(start, end, freq="MS"):
        cur = sched[sched["effective"] <= m].iloc[-1]
        rows.append({
            "date": m, "source": cur["source"],
            "dom_block1": cur["block1"], "dom_block2": cur["block2"], "dom_block3": cur["block3"],
            "dom_bulk_flat": cur["bulk_flat"],
            "tariff": round(effective_rate(cur["block1"], cur["block2"], cur["block3"]), 4),
        })
    return pd.DataFrame(rows)
