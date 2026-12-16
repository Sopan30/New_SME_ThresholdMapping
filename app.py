import io
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import streamlit as st


class UnitConverter:
    ATM_OFFSET = {"psi": 14.7, "kpa": 101.3, "kgcm2": 1.033, "bar": 1.01325}
    SCALE_FROM_KGCM2 = {
        "kgcm2": 1.0, "bar": 0.980665, "psi": 14.2233, "kpa": 98.0665,
        "mpa": 0.0980665, "mbar": 980.665, "inh2o": 393.7008, "mmh2o": 10000.0,
    }
    SCALE_FROM_BAR = {
        "bar": 1.0, "mbar": 1000.0, "kpa": 100.0, "mpa": 0.1,
        "psi": 14.5038, "kgcm2": 1.019716, "inh2o": 401.463, "mmh2o": 10197.16,
    }
    LENGTH_TO_MM = {
        "mm": 1.0, "millimeter": 1.0, "millimetre": 1.0, "millimeters": 1.0, "millimetres": 1.0,
        "micron": 0.001, "microns": 0.001, "micrometer": 0.001, "micrometers": 0.001, "micrometre": 0.001,
        "um": 0.001, "µm": 0.001,
        "mils": 0.0254, "mil": 0.0254, "mil_pp": 0.0254, "mils_pp": 0.0254, "mil pp": 0.0254, "mils pp": 0.0254,
    }
    VEL_AS_LENGTH_TO_MM = {
        "mm/s": 1.0, "mm/sec": 1.0, "millimetres/second": 1.0, "millimeters/second": 1.0,
        "millimetres_per_second": 1.0, "millimeters_per_second": 1.0, "mm_per_s": 1.0,
        "in/s": 25.4, "in/sec": 25.4, "ips": 25.4, "inches/second": 25.4, "inch/second": 25.4,
        "inches_per_second": 25.4, "inch_per_second": 25.4, "in_per_s": 25.4,
    }
    VIB_VEL_TO_MMS = VEL_AS_LENGTH_TO_MM
    VIB_ACC_TO_G = {
        "g": 1.0, "g's": 1.0, "gs": 1.0, "g-force": 1.0, "gravity": 1.0,
        "m/s2": 1 / 9.80665, "m/s^2": 1 / 9.80665, "m/s²": 1 / 9.80665,
        "m/sec2": 1 / 9.80665, "m/sec^2": 1 / 9.80665,
        "meters/second^2": 1 / 9.80665, "metres/second^2": 1 / 9.80665,
        "meters_per_second^2": 1 / 9.80665, "metres_per_second^2": 1 / 9.80665,
        "mm/s2": 1 / 9806.65, "mm/s^2": 1 / 9806.65, "mm/s²": 1 / 9806.65, "mm_per_s2": 1 / 9806.65,
    }
    TEMP_C = {"deg c", "degc", "deg_c", "c", "°c", "celsius"}
    TEMP_F = {"deg f", "degf", "deg_f", "f", "°f", "fahrenheit"}
    TEMP_K = {"k", "kelvin"}
    TEMP_UNITS = TEMP_C | TEMP_F | TEMP_K

    PRESSURE_MAP = {
        "psig": ("psi", "gauge"), "psi(g)": ("psi", "gauge"), "psi_g": ("psi", "gauge"),
        "kpag": ("kpa", "gauge"), "kpa(g)": ("kpa", "gauge"), "kilopascal(g)": ("kpa", "gauge"),
        "kg/cm2(g)": ("kgcm2", "gauge"), "kgcm2(g)": ("kgcm2", "gauge"), "kg/cm2g": ("kgcm2", "gauge"),
        "barg": ("bar", "gauge"), "bar(g)": ("bar", "gauge"),
        "psia": ("psi", "abs"), "psi(a)": ("psi", "abs"),
        "pounds/square_inch_(absolute)": ("psi", "abs"), "pounds/square_inch_absolute": ("psi", "abs"),
        "pounds_force_per_squareinch_(absolute)": ("psi", "abs"),
        "kpaa": ("kpa", "abs"), "kpa(a)": ("kpa", "abs"), "kpaabs": ("kpa", "abs"),
        "kilopascal(a)": ("kpa", "abs"),
        "kg/cm2(a)": ("kgcm2", "abs"), "kgcm2(a)": ("kgcm2", "abs"),
        "bar": ("bar", "abs"), "bara": ("bar", "abs"), "bar(a)": ("bar", "abs"),
        "psi": ("psi", "neutral"), "psid": ("psi", "neutral"), "dltpsi": ("psi", "neutral"),
        "pounds/square_inch": ("psi", "neutral"), "pounds_force_per_squareinch": ("psi", "neutral"),
        "pounds_force_per_square_inch": ("psi", "neutral"), "lbf/in²": ("psi", "neutral"), "lbf/in2": ("psi", "neutral"),
        "kpa": ("kpa", "neutral"), "kpad": ("kpa", "neutral"), "kpa(d)": ("kpa", "neutral"),
        "kilopascal": ("kpa", "neutral"), "kilopascals": ("kpa", "neutral"),
        "megapascal": ("mpa", "neutral"), "megapascals": ("mpa", "neutral"), "mpa": ("mpa", "neutral"),
        "kg/cm2": ("kgcm2", "neutral"), "kgcm2": ("kgcm2", "neutral"), "kg/cm²": ("kgcm2", "neutral"),
        "mbar": ("mbar", "neutral"), "millibar": ("mbar", "neutral"),
        "inches_h2o": ("inh2o", "neutral"), "inh2o": ("inh2o", "neutral"), "in_h2o": ("inh2o", "neutral"),
        "mmh2o": ("mmh2o", "neutral"), "mm_h2o": ("mmh2o", "neutral"),
    }
    DP_UOMS = {"PSID", "DLTPSI", "KPAD", "KPA(D)", "INCHES_H2O", "INH2O", "IN_H2O", "MMH2O", "MM_H2O"}
    DP_KEYWORDS = ("_DP", "DP_", "FILTER DP", "FLTR_DP", "FILT_DP", "FLT_AIR", "DIFF", "SCAVENGE", "STR_DP")
    _SPACE_RE = re.compile(r"\s+")

    @staticmethod
    def clean_num(val: Optional[float], decimals: int = 3) -> Union[int, float]:
        if val is None or pd.isna(val):
            return np.nan
        res = round(float(val), decimals)
        return int(res) if res.is_integer() else res

    @classmethod
    def norm_uom(cls, u: str) -> str:
        return cls._SPACE_RE.sub(" ", str(u).strip().lower())

    @classmethod
    def is_dp_context(cls, attr: str, sme_attr: str = "", sheet: str = "", uom_str: str = "") -> bool:
        txt = f"{attr} {sme_attr} {sheet}".upper()
        return str(uom_str).strip().upper() in cls.DP_UOMS or any(k in txt for k in cls.DP_KEYWORDS) or str(attr).upper().endswith("DP")

    @classmethod
    def parse_pressure_uom(cls, u: str) -> Tuple[Optional[str], Optional[str]]:
        return cls.PRESSURE_MAP.get(cls.norm_uom(u), (None, None))

    @classmethod
    def get_uom_dim(cls, u: str) -> str:
        u_clean = cls.norm_uom(u)
        if u_clean in cls.LENGTH_TO_MM:
            return "disp"
        if u_clean in cls.VIB_VEL_TO_MMS:
            return "vel"
        if u_clean in cls.VIB_ACC_TO_G:
            return "acc"
        if u_clean in cls.TEMP_UNITS:
            return "temp"
        return "press" if cls.parse_pressure_uom(u_clean)[0] else u_clean

    @classmethod
    def convert(cls, attr: str, prop: str, val: float, src_uom: str, tgt_uom: str, sme_attr: str = "", sheet: str = "") -> Union[int, float]:
        if pd.isna(val):
            return np.nan
        s, t = cls.norm_uom(src_uom), cls.norm_uom(tgt_uom)
        if s == t:
            return cls.clean_num(val, 3)

        if s in cls.TEMP_UNITS and t in cls.TEMP_UNITS:
            c = float(val) if s in cls.TEMP_C else ((float(val) - 32.0) * 5.0 / 9.0 if s in cls.TEMP_F else float(val) - 273.15)
            return cls.clean_num(c if t in cls.TEMP_C else (c * 9.0 / 5.0 + 32.0 if t in cls.TEMP_F else c + 273.15), 2)

        if s in cls.LENGTH_TO_MM and t in cls.LENGTH_TO_MM:
            return cls.clean_num(float(val) * cls.LENGTH_TO_MM[s] / cls.LENGTH_TO_MM[t], 3)
        if s in cls.LENGTH_TO_MM and t in cls.VEL_AS_LENGTH_TO_MM:
            return cls.clean_num(float(val) * cls.LENGTH_TO_MM[s] / cls.VEL_AS_LENGTH_TO_MM[t], 3)
        if s in cls.VIB_VEL_TO_MMS and t in cls.VIB_VEL_TO_MMS:
            return cls.clean_num(float(val) * cls.VIB_VEL_TO_MMS[s] / cls.VIB_VEL_TO_MMS[t], 3)
        if s in cls.VIB_ACC_TO_G and t in cls.VIB_ACC_TO_G:
            return cls.clean_num(float(val) * cls.VIB_ACC_TO_G[s] / cls.VIB_ACC_TO_G[t], 3)

        s_fam, s_mode = cls.parse_pressure_uom(s)
        t_fam, t_mode = cls.parse_pressure_uom(t)
        if s_fam and t_fam:
            if cls.is_dp_context(attr, sme_attr, sheet, src_uom) or cls.is_dp_context(attr, sme_attr, sheet, tgt_uom):
                res = (float(val) / cls.SCALE_FROM_BAR[s_fam]) * cls.SCALE_FROM_BAR[t_fam]
                return cls.clean_num(res, 1 if t_fam in ("mbar", "kpa", "inh2o", "mmh2o") else 3)

            eff_s = "gauge" if s_mode == "neutral" else s_mode
            eff_t = "gauge" if t_mode == "neutral" else t_mode
            kg_src = float(val) / cls.SCALE_FROM_KGCM2[s_fam]

            if eff_s == "gauge" and eff_t == "abs":
                if t_fam == "psi":
                    base = round(kg_src * 14.2233) if "Threshold" in prop else round(kg_src * 14.2233, 1)
                    return cls.clean_num(base + cls.ATM_OFFSET["psi"], 1)
                if t_fam == "kpa":
                    base = round(kg_src * 98.0665) if "Threshold" in prop else round(kg_src * 98.0665, 1)
                    return cls.clean_num(base + cls.ATM_OFFSET["kpa"], 1)
                if t_fam == "bar":
                    return cls.clean_num(kg_src * cls.SCALE_FROM_KGCM2["bar"] + cls.ATM_OFFSET["bar"], 3)
                kg_tgt = round(kg_src, 3) + cls.ATM_OFFSET["kgcm2"]
            elif eff_s == "abs" and eff_t == "gauge":
                kg_tgt = ((float(val) - cls.ATM_OFFSET["bar"]) / cls.SCALE_FROM_KGCM2["bar"]) if s_fam == "bar" else (round(kg_src, 3) - cls.ATM_OFFSET["kgcm2"])
            else:
                kg_tgt = kg_src

            if t_fam == "kgcm2":
                return cls.clean_num(kg_tgt, 3)
            if t_fam == "bar":
                return cls.clean_num(kg_tgt * cls.SCALE_FROM_KGCM2["bar"], 3)
            if t_fam == "mpa":
                return cls.clean_num(kg_tgt * cls.SCALE_FROM_KGCM2["mpa"], 4)
            if t_fam == "psi":
                r = round(kg_tgt * 14.2233) if eff_t == "gauge" else round(kg_tgt * 14.2233, 1)
                return cls.clean_num(r, 0 if eff_t == "gauge" else 1)
            if t_fam == "kpa":
                r = round(kg_tgt * 98.0665) if eff_t == "gauge" else round(kg_tgt * 98.0665, 1)
                return cls.clean_num(r, 0 if eff_t == "gauge" else 1)
            if t_fam in ("mbar", "inh2o", "mmh2o"):
                return cls.clean_num(kg_tgt * cls.SCALE_FROM_KGCM2[t_fam], 1)

        raise ValueError(f"Incompatible conversion: '{src_uom}' -> '{tgt_uom}'")


class SMETagMaster:
    LIMIT_COLS = ["RangeLow", "ThresholdLowLimit", "ThresholdHighLimit", "RangeHigh"]
    ABBREV_MAP = {
        "HDR": "HEADER", "PRESS": "PRESS", "TEMP": "TEMP", "LVL": "LEVEL",
        "FLTR": "FILTER", "FILT": "FILTER", "FLT": "FILTER", "INL": "INLET",
        "DISCH": "DISCHARGE", "BRG": "BEARING", "VIB": "VIBRATION", "AX": "AXIAL",
        "POS": "POSITION", "SEC": "SECONDARY", "PRI": "PRIMARY", "WND": "WINDING",
        "RUNDOWN": "RUNDOWN", "RUN": "RUN", "DOWN": "DOWN", "SLO": "LO",
        "GB": "GEAR", "GT": "GAS", "TB": "THRUST", "JB": "RADIAL", "RB": "RADIAL",
        "HSS": "GEAR", "LSS": "GEAR",
    }

    def __init__(self, std_path: Union[str, Path], sme_sheet_name: str = "SME"):
        self.sheets = pd.read_excel(std_path, sheet_name=None, engine="openpyxl")
        self.sme_sheet_name = sme_sheet_name
        self.sme_df: pd.DataFrame = pd.DataFrame()
        self.tag_lookup: Dict[Tuple[str, str], List[dict]] = {}
        self._load()

    @classmethod
    def normalize_tokens(cls, text: str) -> set:
        cleaned = re.sub(r"\d+$", "", str(text).upper().strip())
        return {cls.ABBREV_MAP.get(t, t) for t in re.split(r"[^A-Z0-9]+", cleaned) if t}

    def _load(self) -> None:
        non_sme = []
        for name, df in self.sheets.items():
            if name.strip() == self.sme_sheet_name:
                continue
            temp = df.copy()
            temp.columns = temp.columns.str.strip()
            if "AttributeName" in temp.columns:
                temp["AttributeName"] = temp["AttributeName"].astype(str).str.strip()
            temp["source_sheet"] = name.strip()
            non_sme.append(temp)
        self.sme_df = pd.concat(non_sme, ignore_index=True) if non_sme else pd.DataFrame()

        sme = self.sheets[self.sme_sheet_name].copy()
        sme.columns = sme.columns.str.strip()
        for col in ["Sub System", "SheetName", "Attribute", "UOM"]:
            sme[col] = sme[col].astype(str).str.strip()

        melted = sme.melt(
            id_vars=["Sub System", "SheetName", "Attribute", "UOM"],
            value_vars=[c for c in self.LIMIT_COLS if c in sme.columns],
            var_name="Property", value_name="Value",
        ).dropna(subset=["Value"])
        melted["Value"] = pd.to_numeric(melted["Value"], errors="coerce")
        melted = melted.dropna(subset=["Value"])

        sme_lookup, sheet_meta = {}, {}
        for _, r in melted.iterrows():
            sme_lookup.setdefault((r["SheetName"], r["Sub System"], r["Attribute"], r["Property"]), []).append((r["UOM"], r["Value"]))
            sheet_meta.setdefault(r["SheetName"], set()).add((r["Sub System"], r["Attribute"]))

        for tab, df in self.sheets.items():
            tab = tab.strip()
            if tab == self.sme_sheet_name or tab not in sheet_meta:
                continue
            df = df.copy()
            df.columns = df.columns.str.strip()
            if "AttributeName" not in df.columns:
                continue
            pairs = list(sheet_meta[tab])
            for tag in df["AttributeName"].dropna().astype(str).str.strip().unique():
                if len(pairs) == 1:
                    matched = pairs
                else:
                    t_tok = self.normalize_tokens(tag)
                    scored = [(len(t_tok & self.normalize_tokens(a)) + (2 if "RUNDOWN" in t_tok and "RUNDOWN" in self.normalize_tokens(a) else (-2 if "RUNDOWN" in self.normalize_tokens(a) else 0)), s, a) for s, a in pairs]
                    mx = max(x[0] for x in scored)
                    matched = [(s, a) for ov, s, a in scored if ov == mx and ov > 0]
                for sub, attr in matched:
                    for prop in self.LIMIT_COLS:
                        for uom, val in sme_lookup.get((tab, sub, attr, prop), []):
                            self.tag_lookup.setdefault((tag, prop), []).append({"uom": uom, "val": val, "sheet": tab, "sub": sub, "attr": attr})


class LimitPipeline:
    def __init__(self, master: SMETagMaster, unit_col: str = "Unit", attr_col: str = "Attribute Name (Read-only)", fallback_raw: bool = True):
        self.master = master
        self.unit_col = unit_col
        self.attr_col = attr_col
        self.fallback_raw = fallback_raw

    @staticmethod
    def _clean_key_col(df: pd.DataFrame, col: str) -> None:
        if col in df.columns:
            mask = df[col].notna()
            df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    def _coalesce_units(self, df: pd.DataFrame) -> None:
        u_x, u_y = f"{self.unit_col}_x", f"{self.unit_col}_y"
        if u_x in df.columns and u_y in df.columns:
            base = df[self.unit_col] if self.unit_col in df.columns else pd.Series(np.nan, index=df.index)
            df[self.unit_col] = base.combine_first(df[u_x]).combine_first(df[u_y])
        elif u_x in df.columns and self.unit_col not in df.columns:
            df[self.unit_col] = df[u_x]
        elif u_y in df.columns and self.unit_col not in df.columns:
            df[self.unit_col] = df[u_y]

    def _resolve_tuple(self, attr: str, tgt_uom: str, row_sheet: str) -> Tuple[float, float, float, float, str]:
        """Computes limits once per unique (attr, tgt_uom, row_sheet) combination."""
        if not attr or not tgt_uom or tgt_uom.lower() in ("nan", "none", ""):
            return (np.nan, np.nan, np.nan, np.nan, "Missing Attribute or Unit")

        tgt_dim = UnitConverter.get_uom_dim(tgt_uom)
        vals, notes = {}, []

        for prop in SMETagMaster.LIMIT_COLS:
            candidates = self.master.tag_lookup.get((attr, prop), [])
            if not candidates:
                vals[prop] = np.nan
                continue
            sheet_matches = [c for c in candidates if c["sheet"] == row_sheet] or candidates
            chosen = next((c for c in sheet_matches if UnitConverter.get_uom_dim(c["uom"]) == tgt_dim), sheet_matches[0])
            try:
                vals[prop] = UnitConverter.convert(attr, prop, chosen["val"], chosen["uom"], tgt_uom, chosen["attr"], chosen["sheet"])
            except ValueError:
                if self.fallback_raw:
                    vals[prop] = UnitConverter.clean_num(chosen["val"], 3)
                    notes.append(f"Raw SME ({chosen['uom']}) used")
                else:
                    vals[prop] = np.nan

        status = "; ".join(dict.fromkeys(notes)) if notes else "OK"
        return (vals["RangeLow"], vals["ThresholdLowLimit"], vals["ThresholdHighLimit"], vals["RangeHigh"], status)

    def run(self, dc_bytes: bytes, combine_bytes: bytes) -> pd.DataFrame:
        dc_tag = pd.read_excel(io.BytesIO(dc_bytes), engine="openpyxl")
        xom_tag = pd.read_excel(io.BytesIO(combine_bytes), engine="openpyxl")
        dc_tag = dc_tag[dc_tag["Read Data Source"] == "Data Concentrator"].copy()

        for df, col in [(xom_tag, "TagName"), (dc_tag, "Tag Name"), (dc_tag, self.attr_col), (xom_tag, self.attr_col)]:
            self._clean_key_col(df, col)

        df = xom_tag.merge(dc_tag, left_on="TagName", right_on="Tag Name", how="outer")
        self._coalesce_units(df)
        df = df.merge(self.master.sme_df, left_on=self.attr_col, right_on="AttributeName", how="outer")
        self._coalesce_units(df)

        if "AttributeName" in df.columns:
            df[self.attr_col] = df[self.attr_col].fillna(df["AttributeName"])
        for col in SMETagMaster.LIMIT_COLS:
            if col not in df.columns:
                df[col] = np.nan

        # Fast unique-key memoization instead of slow df.apply(..., axis=1)
        attrs = df[self.attr_col].fillna("").astype(str).str.strip().tolist()
        uoms = df[self.unit_col].fillna("").astype(str).str.strip().tolist() if self.unit_col in df.columns else [""] * len(df)
        sheets = df["source_sheet"].fillna("").astype(str).str.strip().tolist() if "source_sheet" in df.columns else [""] * len(df)

        cache: Dict[Tuple[str, str, str], Tuple[float, float, float, float, str]] = {}
        results = []
        for key in zip(attrs, uoms, sheets):
            res = cache.get(key)
            if res is None:
                res = self._resolve_tuple(*key)
                cache[key] = res
            results.append(res)

        res_arr = np.array(results, dtype=object)
        for idx, col in enumerate(SMETagMaster.LIMIT_COLS):
            computed = pd.to_numeric(res_arr[:, idx], errors="coerce")
            df[col] = np.where(pd.notna(computed), computed, df[col])
        df["Limit_Status"] = res_arr[:, 4]
        return df


@st.cache_resource
def get_master() -> SMETagMaster:
    return SMETagMaster(Path(__file__).parent / "TH_Ranges_StandatdAttUom.xlsx")


@st.cache_data(show_spinner=False)
def process_files(dc_bytes: bytes, combine_bytes: bytes) -> Tuple[pd.DataFrame, bytes]:
    out_df = LimitPipeline(get_master()).run(dc_bytes, combine_bytes)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
        out_df.to_excel(writer, index=False, sheet_name="Limits")
    return out_df, buf.getvalue()


st.set_page_config(page_title="EMPS DCS Limits Generator", layout="wide")
st.title("EMPS DCS Limits Generator")

c1, c2 = st.columns(2)
dc_up = c1.file_uploader("Upload DC Tags Excel", type=["xlsx"])
comb_up = c2.file_uploader("Upload Combined EMPS Output Excel", type=["xlsx"])

if dc_up and comb_up and st.button("Generate Limits", type="primary"):
    with st.spinner("Processing..."):
        out_df, excel_bytes = process_files(dc_up.getvalue(), comb_up.getvalue())
        st.session_state["out_df"] = out_df
        st.session_state["excel_bytes"] = excel_bytes
        st.session_state["out_name"] = f"Updated_{comb_up.name}"

if "out_df" in st.session_state:
    out_df = st.session_state["out_df"]
    st.success(f"Done! {len(out_df):,} rows generated.")
    st.dataframe(out_df[["TagName", "Attribute Name (Read-only)", "Unit", *SMETagMaster.LIMIT_COLS, "Limit_Status"]].head(20))
    st.download_button(
        "Download Updated Excel",
        data=st.session_state["excel_bytes"],
        file_name=st.session_state["out_name"],
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
