import io, re
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st

class UnitConverter:
    ATM = {"psi": 14.7, "kpa": 101.3, "kgcm2": 1.033, "bar": 1.01325}
    S_KG = {"kgcm2": 1.0, "bar": 0.980665, "psi": 14.2233, "kpa": 98.0665, "mpa": 0.0980665, "mbar": 980.665, "inh2o": 393.7008, "mmh2o": 10000.0}
    S_BAR = {"bar": 1.0, "mbar": 1000.0, "kpa": 100.0, "mpa": 0.1, "psi": 14.5038, "kgcm2": 1.019716, "inh2o": 401.463, "mmh2o": 10197.16}
    LEN_MM = dict.fromkeys(["mm", "millimeter", "millimetre", "millimeters", "millimetres"], 1.0) | dict.fromkeys(["micron", "microns", "micrometer", "micrometers", "micrometre", "um", "µm"], 0.001) | dict.fromkeys(["mils", "mil", "mil_pp", "mils_pp", "mil pp", "mils pp"], 0.0254)
    VEL_MMS = dict.fromkeys(["mm/s", "mm/sec", "millimetres/second", "millimeters/second", "millimetres_per_second", "millimeters_per_second", "mm_per_s"], 1.0) | dict.fromkeys(["in/s", "in/sec", "ips", "inches/second", "inch/second", "inches_per_second", "inch_per_second", "in_per_s"], 25.4)
    ACC_G = dict.fromkeys(["g", "g's", "gs", "g-force", "gravity"], 1.0) | dict.fromkeys(["m/s2", "m/s^2", "m/s²", "m/sec2", "m/sec^2", "meters/second^2", "metres/second^2", "meters_per_second^2", "metres_per_second^2"], 1/9.80665) | dict.fromkeys(["mm/s2", "mm/s^2", "mm/s²", "mm_per_s2"], 1/9806.65)
    TC, TF, TK = {"deg c", "degc", "deg_c", "c", "°c", "celsius"}, {"deg f", "degf", "deg_f", "f", "°f", "fahrenheit"}, {"k", "kelvin"}
    PMAP = {
        **{k: ("psi", "gauge") for k in ("psig", "psi(g)", "psi_g")}, **{k: ("kpa", "gauge") for k in ("kpag", "kpa(g)", "kilopascal(g)")},
        **{k: ("kgcm2", "gauge") for k in ("kg/cm2(g)", "kgcm2(g)", "kg/cm2g")}, **{k: ("bar", "gauge") for k in ("barg", "bar(g)")},
        **{k: ("psi", "abs") for k in ("psia", "psi(a)", "pounds/square_inch_(absolute)", "pounds/square_inch_absolute", "pounds_force_per_squareinch_(absolute)")},
        **{k: ("kpa", "abs") for k in ("kpaa", "kpa(a)", "kpaabs", "kilopascal(a)")}, **{k: ("kgcm2", "abs") for k in ("kg/cm2(a)", "kgcm2(a)")},
        **{k: ("bar", "abs") for k in ("bar", "bara", "bar(a)")},
        **{k: ("psi", "neutral") for k in ("psi", "psid", "dltpsi", "pounds/square_inch", "pounds_force_per_squareinch", "pounds_force_per_square_inch", "lbf/in²", "lbf/in2")},
        **{k: ("kpa", "neutral") for k in ("kpa", "kpad", "kpa(d)", "kilopascal", "kilopascals")}, **{k: ("mpa", "neutral") for k in ("megapascal", "megapascals", "mpa")},
        **{k: ("kgcm2", "neutral") for k in ("kg/cm2", "kgcm2", "kg/cm²")}, **{k: ("mbar", "neutral") for k in ("mbar", "millibar")},
        **{k: ("inh2o", "neutral") for k in ("inches_h2o", "inh2o", "in_h2o")}, **{k: ("mmh2o", "neutral") for k in ("mmh2o", "mm_h2o")},
    }
    DP_UOMS = {"PSID", "DLTPSI", "KPAD", "KPA(D)", "INCHES_H2O", "INH2O", "IN_H2O", "MMH2O", "MM_H2O"}
    DP_KW = ("_DP", "DP_", "FILTER DP", "FLTR_DP", "FILT_DP", "FLT_AIR", "DIFF", "SCAVENGE", "STR_DP")

    @staticmethod
    def clean_num(v, d=3):
        if v is None or pd.isna(v): return np.nan
        r = round(float(v), d)
        return int(r) if r.is_integer() else r

    @staticmethod
    @lru_cache(2048)
    def norm(u): return re.sub(r"\s+", " ", str(u).strip().lower())

    @classmethod
    @lru_cache(2048)
    def dim(cls, u):
        u = cls.norm(u)
        return "disp" if u in cls.LEN_MM else "vel" if u in cls.VEL_MMS else "acc" if u in cls.ACC_G else "temp" if u in (cls.TC|cls.TF|cls.TK) else ("press" if cls.PMAP.get(u, (None,))[0] else u)

    @classmethod
    @lru_cache(8192)
    def convert(cls, attr, prop, val, src, tgt, sme="", sheet=""):
        if pd.isna(val): return np.nan
        s, t, v = cls.norm(src), cls.norm(tgt), float(val)
        if s == t: return cls.clean_num(v, 3)
        if s in (cls.TC|cls.TF|cls.TK) and t in (cls.TC|cls.TF|cls.TK):
            c = v if s in cls.TC else ((v - 32.0)*5/9 if s in cls.TF else v - 273.15)
            return cls.clean_num(c if t in cls.TC else (c*9/5 + 32.0 if t in cls.TF else c + 273.15), 2)
        for m1, m2 in [(cls.LEN_MM, cls.LEN_MM), (cls.LEN_MM, cls.VEL_MMS), (cls.VEL_MMS, cls.VEL_MMS), (cls.ACC_G, cls.ACC_G)]:
            if s in m1 and t in m2: return cls.clean_num(v * m1[s] / m2[t], 3)
        sf, sm = cls.PMAP.get(s, (None, None))
        tf, tm = cls.PMAP.get(t, (None, None))
        if sf and tf:
            txt = f"{attr} {sme} {sheet}".upper()
            is_dp = any(str(u).strip().upper() in cls.DP_UOMS for u in (src, tgt)) or any(k in txt for k in cls.DP_KW) or str(attr).upper().endswith("DP")
            if is_dp:
                return cls.clean_num((v / cls.S_BAR[sf]) * cls.S_BAR[tf], 1 if tf in ("mbar", "kpa", "inh2o", "mmh2o") else 3)
            es, et, kg = ("gauge" if sm == "neutral" else sm), ("gauge" if tm == "neutral" else tm), v / cls.S_KG[sf]
            if es == "gauge" and et == "abs":
                if tf in ("psi", "kpa"):
                    f = 14.2233 if tf == "psi" else 98.0665
                    return cls.clean_num((round(kg*f) if "Threshold" in prop else round(kg*f, 1)) + cls.ATM[tf], 1)
                if tf == "bar": return cls.clean_num(kg * cls.S_KG["bar"] + cls.ATM["bar"], 3)
                kg = round(kg, 3) + cls.ATM["kgcm2"]
            elif es == "abs" and et == "gauge":
                kg = ((v - cls.ATM["bar"]) / cls.S_KG["bar"]) if sf == "bar" else (round(kg, 3) - cls.ATM["kgcm2"])
            if tf == "kgcm2": return cls.clean_num(kg, 3)
            if tf == "bar": return cls.clean_num(kg * cls.S_KG["bar"], 3)
            if tf == "mpa": return cls.clean_num(kg * cls.S_KG["mpa"], 4)
            if tf in ("psi", "kpa"):
                f = 14.2233 if tf == "psi" else 98.0665
                return cls.clean_num(round(kg*f) if et == "gauge" else round(kg*f, 1), 0 if et == "gauge" else 1)
            if tf in ("mbar", "inh2o", "mmh2o"): return cls.clean_num(kg * cls.S_KG[tf], 1)
        raise ValueError(f"Incompatible conversion: '{src}' -> '{tgt}'")

class SMETagMaster:
    LIMIT_COLS = ["RangeLow", "ThresholdLowLimit", "ThresholdHighLimit", "RangeHigh"]
    ABBR = {"HDR":"HEADER","PRESS":"PRESS","TEMP":"TEMP","LVL":"LEVEL","FLTR":"FILTER","FILT":"FILTER","FLT":"FILTER","INL":"INLET","DISCH":"DISCHARGE","BRG":"BEARING","VIB":"VIBRATION","AX":"AXIAL","POS":"POSITION","SEC":"SECONDARY","PRI":"PRIMARY","WND":"WINDING","RUNDOWN":"RUNDOWN","RUN":"RUN","DOWN":"DOWN","SLO":"LO","GB":"GEAR","GT":"GAS","TB":"THRUST","JB":"RADIAL","RB":"RADIAL","HSS":"GEAR","LSS":"GEAR"}

    def __init__(self, path, sme_name="SME"):
        sheets = pd.read_excel(path, sheet_name=None)
        non_sme, self.lookup = [], {}
        for k, df in sheets.items():
            if k.strip() == sme_name: continue
            t = df.copy(); t.columns = t.columns.str.strip(); t["source_sheet"] = k.strip()
            if "AttributeName" in t.columns: t["AttributeName"] = t["AttributeName"].astype(str).str.strip()
            non_sme.append(t)
        self.sme_df = pd.concat(non_sme, ignore_index=True) if non_sme else pd.DataFrame()
        sme = sheets[sme_name].copy(); sme.columns = sme.columns.str.strip()
        for c in ["Sub System", "SheetName", "Attribute", "UOM"]: sme[c] = sme[c].astype(str).str.strip()
        m = sme.melt(["Sub System", "SheetName", "Attribute", "UOM"], [c for c in self.LIMIT_COLS if c in sme.columns], "Property", "Value").dropna(subset=["Value"])
        m["Value"] = pd.to_numeric(m["Value"], errors="coerce"); m = m.dropna(subset=["Value"])
        sl, meta = {}, {}
        for r in m.itertuples(index=False):
            sl.setdefault((r.SheetName, r._0, r.Attribute, r.Property), []).append((r.UOM, r.Value))
            meta.setdefault(r.SheetName, set()).add((r._0, r.Attribute))
        tok = lambda s: {self.ABBR.get(x, x) for x in re.split(r"[^A-Z0-9]+", re.sub(r"\d+$", "", str(s).upper().strip())) if x}
        for tab, df in sheets.items():
            tab = tab.strip(); df.columns = df.columns.str.strip()
            if tab == sme_name or tab not in meta or "AttributeName" not in df.columns: continue
            pairs = list(meta[tab])
            for tag in df["AttributeName"].dropna().astype(str).str.strip().unique():
                if len(pairs) == 1: matched = pairs
                else:
                    tt = tok(tag)
                    sc = [(len(tt & tok(a)) + (2 if "RUNDOWN" in tt and "RUNDOWN" in tok(a) else (-2 if "RUNDOWN" in tok(a) else 0)), s, a) for s, a in pairs]
                    mx = max(x[0] for x in sc)
                    matched = [(s, a) for ov, s, a in sc if ov == mx and ov > 0]
                for sub, attr in matched:
                    for p in self.LIMIT_COLS:
                        for uom, val in sl.get((tab, sub, attr, p), []):
                            self.lookup.setdefault((tag, p), []).append({"uom": uom, "val": val, "sheet": tab, "attr": attr})

def run_pipeline(master, dc_src, comb_src, u_col="Unit", a_col="Attribute Name (Read-only)"):
    dc = pd.read_excel(dc_src, usecols=[a_col, "Asset Name (Read-only)", "Read Data Source", "Tag Name", u_col])
    dc = dc[dc["Read Data Source"] == "Data Concentrator"].copy()
    xom = pd.read_excel(comb_src)
    for d, c in [(xom, "TagName"), (dc, "Tag Name"), (dc, a_col), (xom, a_col)]:
        if c in d.columns: d.loc[d[c].notna(), c] = d.loc[d[c].notna(), c].astype(str).str.strip()
    df = xom.merge(dc, left_on="TagName", right_on="Tag Name", how="outer")
    for fn in [lambda d: d, lambda d: d.merge(master.sme_df, left_on=a_col, right_on="AttributeName", how="outer")]:
        df = fn(df)
        ux, uy = f"{u_col}_x", f"{u_col}_y"
        if ux in df.columns or uy in df.columns:
            base = df[u_col] if u_col in df.columns else pd.Series(np.nan, index=df.index)
            df[u_col] = base.combine_first(df.get(ux, base)).combine_first(df.get(uy, base))
    if "AttributeName" in df.columns: df[a_col] = df[a_col].fillna(df["AttributeName"])
    attrs = df[a_col].fillna("").astype(str).str.strip().tolist()
    uoms = df[u_col].fillna("").astype(str).str.strip().tolist() if u_col in df.columns else [""]*len(df)
    sheets = df["source_sheet"].fillna("").astype(str).str.strip().tolist() if "source_sheet" in df.columns else [""]*len(df)
    res = []
    for attr, tgt, sh in zip(attrs, uoms, sheets):
        out = [np.nan, np.nan, np.nan, np.nan, ""]
        if not attr or not tgt or tgt.lower() in ("nan", "none", ""):
            out[4] = "Missing Attribute or Unit"; res.append(out); continue
        td, notes = UnitConverter.dim(tgt), []
        for i, prop in enumerate(SMETagMaster.LIMIT_COLS):
            cands = master.lookup.get((attr, prop))
            if not cands: continue
            sm = [c for c in cands if c["sheet"] == sh] or cands
            ch = next((c for c in sm if UnitConverter.dim(c["uom"]) == td), sm[0])
            try: out[i] = UnitConverter.convert(attr, prop, ch["val"], ch["uom"], tgt, ch["attr"], ch["sheet"])
            except ValueError: out[i] = UnitConverter.clean_num(ch["val"], 3); notes.append(f"Raw SME ({ch['uom']}) used")
        out[4] = "; ".join(dict.fromkeys(notes)) if notes else "OK"
        res.append(out)
    df[[*SMETagMaster.LIMIT_COLS, "Limit_Status"]] = pd.DataFrame(res, index=df.index)
    return df

@st.cache_resource
def get_master(): return SMETagMaster(Path(__file__).parent / "TH_Ranges_StandatdAttUom.xlsx")

st.set_page_config(page_title="Combine Threshold Generator", layout="wide")
st.title("Combine Threshold Generator")
c1, c2 = st.columns(2)
dc_up, comb_up = c1.file_uploader("Upload DC Tags Excel", type=["xlsx"]), c2.file_uploader("Upload Combined EMPS Output Excel", type=["xlsx"])
if dc_up and comb_up and st.button("Generate Limits", type="primary"):
    with st.spinner("Merging files and converting SME limits..."):
        out_df = run_pipeline(get_master(), dc_up, comb_up)
        out_df.drop(columns=["AttributeName", "Read Data Source"], errors="ignore", inplace=True)
        buf = io.BytesIO(); out_df.to_excel(buf, index=False)
        st.success(f"Done! {len(out_df):,} rows generated.")
        st.dataframe(out_df[["TagName", "Attribute Name (Read-only)", "Unit", *SMETagMaster.LIMIT_COLS, "Limit_Status"]])
        st.download_button("Download Updated Excel", buf.getvalue(), f"Updated_{comb_up.name}", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
