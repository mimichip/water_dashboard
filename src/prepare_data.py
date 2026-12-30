"""Build every data file the dashboard needs from the raw files. KELANTAN ONLY.

Run:  python src/prepare_data.py

Inputs (data/raw/)
  208-65019.xlsx                       MetMalaysia, Kota Bharu station, monthly 2006-2025
  opendosm/water_consumption.csv       OpenDOSM, annual, domestic + non-domestic (MLD)
  opendosm/water_production.csv        OpenDOSM, annual (MLD)
  opendosm/population_state.csv        OpenDOSM, annual population ('000)
  tariff_pdfs/*.pdf                    Kelantan water-rate regulations (transcribed in src/tariff.py)

Outputs (data/)
  weather_monthly.csv      real monthly weather
  tariff_kelantan.csv      real monthly domestic tariff
  kelantan_annual.csv      real annual consumption, production, population, tariff, weather summary
  master_dataset.csv       monthly modelling table, Jan 2021 - Dec 2025
      REAL        : temperature, rainfall, humidity, population, tariff
      PLACEHOLDER : demand_mld, production_mld   (synthetic; replace with AKSB monthly data)
"""
import os
import sys

import numpy as np
import openpyxl
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import tariff as tariff_mod  # noqa: E402

RAW, OUT = "data/raw", "data"
STATE = "Kelantan"
START, END = "2021-01-01", "2025-12-01"          # modelling window (60 months)


# ------------------------------------------------------------------ helpers
def kelantan_only(df, name):
    """Keep ONLY Kelantan rows and prove it."""
    n_states = df["state"].nunique()
    out = df[df["state"] == STATE].copy()
    assert len(out) > 0, f"{name}: no Kelantan rows found"
    assert set(out["state"]) == {STATE}, f"{name}: non-Kelantan rows leaked through"
    print(f"  {name}: kept {len(out)} of {len(df)} rows (state == '{STATE}'; file contained {n_states} state(s))")
    return out


# ------------------------------------------------------------------ 1. weather (MetMalaysia)
def build_weather():
    print("1) Weather (MetMalaysia, Kota Bharu station)")
    wb = openpyxl.load_workbook(f"{RAW}/208-65019.xlsx", data_only=True)
    sheets = {"1": "rainfall", "1.1": "raindays", "2": "temperature", "3": "humidity"}
    ranges = {"rainfall": (0, 1500), "raindays": (0, 31), "temperature": (22, 33), "humidity": (50, 100)}

    def read(sheet, name):
        rows = []
        for r in wb[sheet].iter_rows(values_only=True):
            if isinstance(r[0], (int, float)) and 1900 < r[0] < 2100:
                for m, v in enumerate(r[1:13], start=1):
                    rows.append((pd.Timestamp(int(r[0]), m, 1), v))
        return pd.DataFrame(rows, columns=["date", name]).set_index("date")[name]

    w = pd.concat([read(s, n) for s, n in sheets.items()], axis=1).apply(pd.to_numeric, errors="coerce").sort_index()
    assert not w.isna().any().any(), "weather file has missing values"
    for col, (lo, hi) in ranges.items():
        assert w[col].between(lo, hi).all(), f"{col} outside plausible range"
    w = w.round({"rainfall": 1, "raindays": 0, "temperature": 2, "humidity": 1})
    w.reset_index().to_csv(f"{OUT}/weather_monthly.csv", index=False)
    print(f"  saved weather_monthly.csv: {len(w)} months, {w.index.min():%b %Y} - {w.index.max():%b %Y}, no gaps")
    return w


# ------------------------------------------------------------------ 2. tariff
def build_tariff():
    print("2) Tariff (Kelantan regulations)")
    t = tariff_mod.monthly_tariff()
    t.to_csv(f"{OUT}/tariff_kelantan.csv", index=False)
    print(f"  saved tariff_kelantan.csv; reference usage = {tariff_mod.TARIFF_REF_M3} m3/month")
    print(t.groupby("source").agg(from_=("date", "min"), tariff=("tariff", "first")).to_string())
    return t


# ------------------------------------------------------------------ 3. OpenDOSM annual (Kelantan)
def build_annual(w, t):
    print("3) OpenDOSM annual data (Kelantan only)")
    cons = kelantan_only(pd.read_csv(f"{RAW}/opendosm/water_consumption.csv", parse_dates=["date"]), "water_consumption")
    prod = kelantan_only(pd.read_csv(f"{RAW}/opendosm/water_production.csv", parse_dates=["date"]), "water_production")
    pop = kelantan_only(pd.read_csv(f"{RAW}/opendosm/population_state.csv", parse_dates=["date"]), "population_state")
    pop = pop[(pop["sex"] == "both") & (pop["age"] == "overall") & (pop["ethnicity"] == "overall")]
    print(f"  population: total (both sexes, all ages, all ethnicities) = {len(pop)} rows")

    c = cons.pivot_table(index=cons["date"].dt.year, columns="sector", values="value")
    c.columns = ["consumption_" + x for x in c.columns]
    ann = pd.DataFrame(index=pd.Index(range(2006, 2026), name="year"))      # every year of the weather record
    ann = ann.join(c)                                                         # consumption ends in 2024: NaN after
    ann["consumption_total"] = ann["consumption_domestic"] + ann["consumption_nondomestic"]
    ann["production"] = prod.set_index(prod["date"].dt.year)["value"].reindex(ann.index)
    ann["population"] = pop.set_index(pop["date"].dt.year)["population"].reindex(ann.index)   # thousand persons
    ann["unaccounted_mld"] = ann["production"] - ann["consumption_total"]
    ann["unaccounted_pct"] = ann["unaccounted_mld"] / ann["production"] * 100
    ann["tariff"] = t.groupby(t["date"].dt.year)["tariff"].mean().round(4)
    ann["rainfall_total"] = w["rainfall"].groupby(w.index.year).sum()
    ann["temperature_mean"] = w["temperature"].groupby(w.index.year).mean().round(2)
    ann["humidity_mean"] = w["humidity"].groupby(w.index.year).mean().round(1)
    ann = ann.round(2)
    bad = ann[ann["consumption_total"] > ann["production"]]
    if len(bad):
        print("  WARNING: consumption exceeds production in:", bad.index.tolist())
    ann.reset_index().to_csv(f"{OUT}/kelantan_annual.csv", index=False)
    last = ann["consumption_total"].last_valid_index()
    print(f"  saved kelantan_annual.csv. Water consumption/production end in {last} and are ANNUAL (not monthly).")
    return ann


# ------------------------------------------------------------------ 4. monthly modelling table
def build_master(w, t, ann):
    print("4) Monthly modelling table (Jan 2021 - Dec 2025)")
    dates = pd.date_range(START, END, freq="MS")
    m = pd.DataFrame(index=dates)
    m["temperature"] = w["temperature"].reindex(dates)
    m["rainfall"] = w["rainfall"].reindex(dates)
    m["humidity"] = w["humidity"].reindex(dates)
    m["population"] = [ann.loc[d.year, "population"] for d in dates]           # annual value held for all 12 months
    m["tariff"] = t.set_index("date")["tariff"].reindex(dates)
    assert not m.isna().any().any(), "a real input column has gaps in the modelling window"

    # ---- PLACEHOLDER demand / production (synthetic) -------------------------------------
    # Level calibrated to the real OpenDOSM annual figures for 2021-2022 so the magnitudes are realistic.
    # The monthly values themselves are NOT real. Replace both columns with AKSB monthly data.
    rng = np.random.default_rng(42)
    ref = ann.loc[[2021, 2022]]
    level = ref["consumption_total"].mean()
    ratio = (ref["production"] / ref["consumption_total"]).mean()
    demand = (level
              + 3.0 * (m["temperature"] - m["temperature"].mean())
              - 0.010 * (m["rainfall"] - m["rainfall"].mean())
              + 0.10 * (m["population"] - m["population"].mean())
              - 25.0 * (m["tariff"] - m["tariff"].mean())
              + rng.normal(0, 2.0, len(m)))
    m["demand_mld"] = demand.round(2)
    m["production_mld"] = (demand * ratio + rng.normal(0, 4.0, len(m))).round(2)
    m.index.name = "date"
    m.round({"temperature": 2, "rainfall": 1, "humidity": 1, "population": 1, "tariff": 4}).reset_index() \
        .to_csv(f"{OUT}/master_dataset.csv", index=False)
    print(f"  saved master_dataset.csv: {len(m)} rows. Placeholder level = {level:.0f} MLD (OpenDOSM 2021-22 mean), "
          f"production/consumption ratio = {ratio:.2f}")


if __name__ == "__main__":
    w = build_weather()
    t = build_tariff()
    ann = build_annual(w, t)
    build_master(w, t, ann)
    print("\nDone. Next: python src/train.py")
