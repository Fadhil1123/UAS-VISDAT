from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

INK = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
TEAL = "#0D9488"
TEAL_DEEP = "#0F766E"
TEAL_LIGHT = "#14B8A6"
TEAL_SOFT = "#5EEAD4"
INDIGO = "#6366F1"
INDIGO_DEEP = "#4F46E5"
INDIGO_INK = "#3730A3"
VIOLET = "#8B5CF6"
LILAC = "#A78BFA"
LILAC_SOFT = "#C4B5FD"
ROSE = "#E11D48"
ROSE_MID = "#F43F5E"
PINK = "#F472B6"
PINK_SOFT = "#FDA4AF"
SKY = "#7DD3FC"
GRAY = "#94A3B8"
GRID = "rgba(15, 31, 28, 0.08)"

STATUS_ORDER = ["Unused", "Under estimated", "Optimal", "Over crowded"]
FASE_ORDER = [
    "Siang (12:30-15:45)",
    "Transisi Sore (16:00-18:45)",
    "Malam Awal (19:00-20:15)",
    "Malam Puncak (20:30-22:30)",
]
CAFE_ORDER = ["Cafe 1815", "Kopi Kenangan Km. 7", "Kubiek"]
DATA_PATH = Path(__file__).parent / "data" / "Dataset visdat.csv"
FONT_FAMILY = "Inter, sans-serif"


def fmt_int(value: float) -> str:
    return f"{int(round(value)):,}".replace(",", ".")


def fmt_pct(value: float, decimals: int = 2) -> str:
    return f"{value:.{decimals}f}%".replace(".", ",")


def fmt_pp(value: float, decimals: int = 2) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.{decimals}f} pp".replace(".", ",")


def classify_phase(jam_str: str) -> str:
    if jam_str <= "15:45":
        return FASE_ORDER[0]
    if jam_str <= "18:45":
        return FASE_ORDER[1]
    if jam_str <= "20:15":
        return FASE_ORDER[2]
    return FASE_ORDER[3]


@st.cache_data
def load_data(csv_path: str = str(DATA_PATH)) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    df["Nama_Cafe"] = df["Nama_Cafe"].astype(str).str.strip().replace({"1815": "Cafe 1815"})
    df["Ketersediaan_Stopkontak"] = (
        df["Ketersediaan_Stopkontak"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"ada": "Ada", "tidak": "Tidak"})
    )

    status_map = {s.lower(): s for s in STATUS_ORDER}
    df["Status_Okupansi"] = pd.Categorical(
        df["Status_Okupansi"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .map(status_map),
        categories=STATUS_ORDER,
        ordered=True,
    )

    jam_sorted = sorted(df["Jam_Pengamatan"].unique())
    jam_labels = [f"{int(v):02d}:{int(round((v - int(v)) * 100)):02d}" for v in jam_sorted]
    df["Jam_Pengamatan"] = pd.Categorical(
        df["Jam_Pengamatan"].map(dict(zip(jam_sorted, jam_labels))),
        categories=jam_labels,
        ordered=True,
    )

    df["Fase_Waktu"] = pd.Categorical(
        df["Jam_Pengamatan"].astype(str).map(classify_phase),
        categories=FASE_ORDER,
        ordered=True,
    )

    df["Rasio_Hitung"] = df["Jumlah_Pengunjung"] / df["Kapasitas_Meja"]
    df["Unused_Capacity"] = np.maximum(df["Kapasitas_Meja"] - df["Jumlah_Pengunjung"], 0)
    return df


def compute_table_performance(df: pd.DataFrame) -> pd.DataFrame:
    tbl = (
        df.groupby(["Id_Meja", "Nama_Cafe", "Kapasitas_Meja", "Ketersediaan_Stopkontak"], observed=True)
        .agg(
            Observasi=("Id_Observasi", "count"),
            Kapasitas_Slot=("Kapasitas_Meja", "sum"),
            Pengunjung_Slot=("Jumlah_Pengunjung", "sum"),
            Optimal_Pct=("Status_Okupansi", lambda s: (s == "Optimal").mean() * 100),
            Unused_Pct=("Status_Okupansi", lambda s: (s == "Unused").mean() * 100),
            Unused_Under_Pct=("Status_Okupansi", lambda s: s.isin(["Unused", "Under estimated"]).mean() * 100),
        )
        .reset_index()
    )
    tbl["Weighted_Util_Pct"] = tbl["Pengunjung_Slot"] / tbl["Kapasitas_Slot"] * 100
    return tbl


def compute_kpis(df: pd.DataFrame) -> dict:
    total_obs = len(df)
    total_meja = int(df["Id_Meja"].nunique())
    total_kap = int(df["Kapasitas_Meja"].sum())
    total_peng = int(df["Jumlah_Pengunjung"].sum())
    total_unused = int(df["Unused_Capacity"].sum())

    weighted_util = (total_peng / total_kap * 100) if total_kap > 0 else 0.0
    mean_occ = float(df["Rasio_Hitung"].mean() * 100) if total_obs > 0 else 0.0
    unused_rate = (total_unused / total_kap * 100) if total_kap > 0 else 0.0

    unused_kosong = int(df.loc[df["Status_Okupansi"] == "Unused", "Unused_Capacity"].sum())
    unused_parsial = int(df.loc[df["Status_Okupansi"] != "Unused", "Unused_Capacity"].sum())
    unused_optimal = int(df.loc[df["Status_Okupansi"] == "Optimal", "Unused_Capacity"].sum())
    unused_under = int(df.loc[df["Status_Okupansi"] == "Under estimated", "Unused_Capacity"].sum())

    pct_kosong_of_unused = (unused_kosong / total_unused * 100) if total_unused > 0 else 0.0
    pct_parsial_of_unused = (unused_parsial / total_unused * 100) if total_unused > 0 else 0.0

    optimal_n = int((df["Status_Okupansi"] == "Optimal").sum())
    optimal_pct = (optimal_n / total_obs * 100) if total_obs > 0 else 0.0
    optimal_parsial_n = int(((df["Status_Okupansi"] == "Optimal") & (df["Unused_Capacity"] > 0)).sum())

    tbl_perf = compute_table_performance(df)
    dead_zone_n = int((tbl_perf["Unused_Under_Pct"] == 100).sum())
    always_empty_n = int((tbl_perf["Unused_Pct"] == 100).sum())
    dead_zone_pct = (dead_zone_n / total_meja * 100) if total_meja > 0 else 0.0

    return {
        "total_obs": total_obs,
        "total_meja": total_meja,
        "total_kap": total_kap,
        "total_peng": total_peng,
        "total_unused": total_unused,
        "weighted_util": weighted_util,
        "mean_occ": mean_occ,
        "unused_rate": unused_rate,
        "unused_kosong": unused_kosong,
        "unused_parsial": unused_parsial,
        "unused_optimal": unused_optimal,
        "unused_under": unused_under,
        "pct_kosong_of_unused": pct_kosong_of_unused,
        "pct_parsial_of_unused": pct_parsial_of_unused,
        "optimal_n": optimal_n,
        "optimal_pct": optimal_pct,
        "optimal_parsial_n": optimal_parsial_n,
        "dead_zone_n": dead_zone_n,
        "always_empty_n": always_empty_n,
        "dead_zone_pct": dead_zone_pct,
        "tbl_perf": tbl_perf,
    }


def weighted_util_of(sub: pd.DataFrame) -> float:
    kap = sub["Kapasitas_Meja"].sum()
    return float(sub["Jumlah_Pengunjung"].sum() / kap * 100) if kap > 0 else np.nan


def stopkontak_gaps(df: pd.DataFrame) -> dict:
    ada = df[df["Ketersediaan_Stopkontak"] == "Ada"]
    tdk = df[df["Ketersediaan_Stopkontak"] == "Tidak"]
    two = df[df["Kapasitas_Meja"] == 2]
    gap_2 = weighted_util_of(two[two["Ketersediaan_Stopkontak"] == "Ada"]) - weighted_util_of(
        two[two["Ketersediaan_Stopkontak"] == "Tidak"]
    )
    cafe_gaps = []
    for cafe in CAFE_ORDER:
        c = df[df["Nama_Cafe"] == cafe]
        g = weighted_util_of(c[c["Ketersediaan_Stopkontak"] == "Ada"]) - weighted_util_of(
            c[c["Ketersediaan_Stopkontak"] == "Tidak"]
        )
        if pd.notna(g):
            cafe_gaps.append(g)
    return {
        "has_both": not ada.empty and not tdk.empty,
        "u_ada": weighted_util_of(ada),
        "u_tdk": weighted_util_of(tdk),
        "unused_tdk": float((tdk["Status_Okupansi"] == "Unused").mean() * 100) if len(tdk) else np.nan,
        "gap_2": gap_2,
        "cafe_gaps": cafe_gaps,
    }


def apply_base_layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=30, b=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=12, color="#0F1F1C"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0)",
            font=dict(family=FONT_FAMILY, size=11, color="#4B635E"),
        ),
        hoverlabel=dict(
            bgcolor="rgba(255, 255, 255, 0.96)",
            bordercolor="rgba(15, 118, 110, 0.30)",
            font=dict(family=FONT_FAMILY, size=12, color="#0F1F1C"),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="rgba(15, 31, 28, 0.14)",
        tickfont=dict(color="#475569", size=11),
        title_font=dict(color="#0F1F1C", size=12),
    )
    fig.update_yaxes(
        gridcolor="rgba(15, 31, 28, 0.08)",
        zerolinecolor="rgba(15, 31, 28, 0.14)",
        tickfont=dict(color="#475569", size=11),
        title_font=dict(color="#0F1F1C", size=12),
    )
    return fig


def build_chart_capacity_decomp(df: pd.DataFrame, kpi: dict, mode: str) -> go.Figure:
    fig = go.Figure()

    if mode == "Sumber Status":
        terisi_efektif = kpi["total_kap"] - kpi["total_unused"]
        n_terisi = int((df["Jumlah_Pengunjung"] > 0).sum())
        m_terisi = int(df.loc[df["Jumlah_Pengunjung"] > 0, "Id_Meja"].nunique())

        n_unused = int((df["Status_Okupansi"] == "Unused").sum())
        m_unused = int(df.loc[df["Status_Okupansi"] == "Unused", "Id_Meja"].nunique())

        n_opt_p = kpi["optimal_parsial_n"]
        m_opt_p = int(df.loc[(df["Status_Okupansi"] == "Optimal") & (df["Unused_Capacity"] > 0), "Id_Meja"].nunique())

        n_under = int((df["Status_Okupansi"] == "Under estimated").sum())
        m_under = int(df.loc[df["Status_Okupansi"] == "Under estimated", "Id_Meja"].nunique())

        labels = [
            "Sisa pada Under estimated",
            "Sisa pada Optimal",
            "Kosong Total (Unused)",
            "Terisi Efektif",
        ]
        vals = [kpi["unused_under"], kpi["unused_optimal"], kpi["unused_kosong"], terisi_efektif]
        colors = [PINK, LILAC, GRAY, TEAL]
        obs_counts = [n_under, n_opt_p, n_unused, n_terisi]
        meja_counts = [m_under, m_opt_p, m_unused, m_terisi]
        pcts = [v / kpi["total_kap"] * 100 if kpi["total_kap"] > 0 else 0 for v in vals]

        fig.add_trace(
            go.Bar(
                y=labels,
                x=vals,
                orientation="h",
                marker=dict(color=colors, line=dict(width=0)),
                text=[f"{fmt_int(v)} ({fmt_pct(p, 1)})" for v, p in zip(vals, pcts)],
                textposition="outside",
                cliponaxis=False,
                customdata=np.stack([pcts, obs_counts, meja_counts], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Kursi-slot: %{x:,}<br>"
                    "Pangsa kapasitas: %{customdata[0]:.2f}%<br>"
                    "Observasi terkait (n): %{customdata[1]:,}<br>"
                    "Meja unik: %{customdata[2]}<extra></extra>"
                ),
            )
        )
        max_x = max(vals) if vals else 1
        fig.update_xaxes(title_text="Jumlah Kursi-Slot", range=[0, max_x * 1.32], showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
    else:
        grp = (
            df.groupby("Kapasitas_Meja", observed=True)
            .agg(
                Meja_Unik=("Id_Meja", "nunique"),
                Observasi=("Id_Observasi", "count"),
                Unused_Kosong=("Unused_Capacity", lambda s: s[df.loc[s.index, "Status_Okupansi"] == "Unused"].sum()),
                Unused_Parsial=("Unused_Capacity", lambda s: s[df.loc[s.index, "Status_Okupansi"] != "Unused"].sum()),
            )
            .reset_index()
        )
        grp["Total_Unused"] = grp["Unused_Kosong"] + grp["Unused_Parsial"]
        grp["Pangsa_Unused"] = np.where(kpi["total_unused"] > 0, grp["Total_Unused"] / kpi["total_unused"] * 100, 0)
        x_labels = [
            f"{int(r.Kapasitas_Meja)} kursi<br>({int(r.Meja_Unik)}m, n={int(r.Observasi)})"
            for r in grp.itertuples()
        ]

        fig.add_trace(
            go.Bar(
                name="Kosong Total (Unused)",
                x=x_labels,
                y=grp["Unused_Kosong"],
                marker_color=GRAY,
                customdata=np.stack([grp["Observasi"], grp["Meja_Unik"], grp["Pangsa_Unused"]], axis=-1),
                hovertemplate=(
                    "<b>%{x}</b><br>Kosong Total: %{y:,} kursi-slot<br>"
                    "Observasi (n): %{customdata[0]:,} | Meja unik: %{customdata[1]}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Bar(
                name="Terisi Sebagian (Under + Optimal)",
                x=x_labels,
                y=grp["Unused_Parsial"],
                marker_color=LILAC,
                text=[f"{fmt_int(t)} ({fmt_pct(p, 1)})" for t, p in zip(grp["Total_Unused"], grp["Pangsa_Unused"])],
                textposition="outside",
                cliponaxis=False,
                customdata=np.stack([grp["Observasi"], grp["Meja_Unik"], grp["Total_Unused"], grp["Pangsa_Unused"]], axis=-1),
                hovertemplate=(
                    "<b>%{x}</b><br>Sisa Terisi Sebagian: %{y:,} kursi-slot<br>"
                    "Total Unused ukuran ini: %{customdata[2]:,} (%{customdata[3]:.2f}%)<br>"
                    "Observasi (n): %{customdata[0]:,} | Meja unik: %{customdata[1]}<extra></extra>"
                ),
            )
        )
        fig.update_layout(barmode="stack")
        max_y = float(grp["Total_Unused"].max()) if not grp.empty else 1
        fig.update_yaxes(title_text="Kursi-Slot Tidak Terpakai", range=[0, max_y * 1.24])

    return apply_base_layout(fig)


def build_chart_size_tradeoff(df: pd.DataFrame, kpi: dict) -> tuple[go.Figure, pd.DataFrame]:
    grp = (
        df.groupby("Kapasitas_Meja", observed=True)
        .agg(
            Meja_Unik=("Id_Meja", "nunique"),
            Observasi=("Id_Observasi", "count"),
            Kapasitas_Slot=("Kapasitas_Meja", "sum"),
            Pengunjung_Slot=("Jumlah_Pengunjung", "sum"),
            Optimal_Pct=("Status_Okupansi", lambda s: (s == "Optimal").mean() * 100),
            Unused_Pct=("Status_Okupansi", lambda s: (s == "Unused").mean() * 100),
        )
        .reset_index()
    )
    grp["Weighted_Util_Pct"] = np.where(grp["Kapasitas_Slot"] > 0, grp["Pengunjung_Slot"] / grp["Kapasitas_Slot"] * 100, 0)
    grp["Pangsa_Pasokan_Pct"] = np.where(kpi["total_kap"] > 0, grp["Kapasitas_Slot"] / kpi["total_kap"] * 100, 0)
    grp["Pangsa_Pengunjung_Pct"] = np.where(kpi["total_peng"] > 0, grp["Pengunjung_Slot"] / kpi["total_peng"] * 100, 0)

    x_labels = [
        f"{int(r.Kapasitas_Meja)} kursi{'*' if r.Meja_Unik <= 1 else ''}<br>({int(r.Meja_Unik)}m, n={int(r.Observasi)})"
        for r in grp.itertuples()
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Pangsa Pasokan Kursi (%)",
            x=x_labels,
            y=grp["Pangsa_Pasokan_Pct"],
            marker_color=SKY,
            text=[fmt_pct(v, 1) for v in grp["Pangsa_Pasokan_Pct"]],
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([grp["Kapasitas_Slot"], grp["Observasi"], grp["Meja_Unik"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Pangsa Pasokan: %{y:.2f}% (%{customdata[0]:,} kursi-slot)<br>"
                "Observasi (n): %{customdata[1]:,} | Meja unik: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Pangsa Pengunjung (%)",
            x=x_labels,
            y=grp["Pangsa_Pengunjung_Pct"],
            marker_color=TEAL,
            text=[fmt_pct(v, 1) for v in grp["Pangsa_Pengunjung_Pct"]],
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([grp["Pengunjung_Slot"], grp["Observasi"], grp["Meja_Unik"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Pangsa Pengunjung: %{y:.2f}% (%{customdata[0]:,} orang-slot)<br>"
                "Observasi (n): %{customdata[1]:,} | Meja unik: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Weighted Utilization (%)",
            x=x_labels,
            y=grp["Weighted_Util_Pct"],
            mode="lines+markers+text",
            line=dict(color=INDIGO_DEEP, width=2.4),
            marker=dict(size=9, color="#FFFFFF", line=dict(color=INDIGO_DEEP, width=2.2)),
            text=[fmt_pct(v, 1) for v in grp["Weighted_Util_Pct"]],
            textposition="top center",
            textfont=dict(color=INDIGO_INK, size=11),
            customdata=np.stack([grp["Optimal_Pct"], grp["Unused_Pct"], grp["Observasi"], grp["Meja_Unik"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Weighted Utilization: %{y:.2f}%<br>"
                "Optimal: %{customdata[0]:.2f}% | Unused: %{customdata[1]:.2f}%<br>"
                "Observasi (n): %{customdata[2]:,} | Meja unik: %{customdata[3]}<extra></extra>"
            ),
        )
    )

    max_y = max(
        float(grp["Pangsa_Pasokan_Pct"].max()) if not grp.empty else 0,
        float(grp["Pangsa_Pengunjung_Pct"].max()) if not grp.empty else 0,
        float(grp["Weighted_Util_Pct"].max()) if not grp.empty else 0,
        10.0,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Persentase (%)", range=[0, max_y * 1.24])
    return apply_base_layout(fig), grp


def build_chart_stopkontak(df: pd.DataFrame, mode: str) -> go.Figure:
    fig = go.Figure()

    def agg_pair(sub: pd.DataFrame, label: str) -> dict:
        row = {"label": label}
        for key in ("Ada", "Tidak"):
            s = sub[sub["Ketersediaan_Stopkontak"] == key]
            kap = int(s["Kapasitas_Meja"].sum())
            peng = int(s["Jumlah_Pengunjung"].sum())
            row[f"util_{key}"] = (peng / kap * 100) if kap > 0 else np.nan
            row[f"n_{key}"] = len(s)
            row[f"m_{key}"] = int(s["Id_Meja"].nunique())
            row[f"opt_{key}"] = float((s["Status_Okupansi"] == "Optimal").mean() * 100) if len(s) > 0 else 0.0
        return row

    rows = []
    if mode == "Strata Ukuran Meja":
        rows.append(agg_pair(df, "Global"))
        for kap_val in sorted(df["Kapasitas_Meja"].unique()):
            if kap_val in (2, 4) or df["Kapasitas_Meja"].nunique() <= 3:
                rows.append(agg_pair(df[df["Kapasitas_Meja"] == kap_val], f"Meja {int(kap_val)} Kursi"))
        bar_color_ada = TEAL
    else:
        for cafe in [c for c in CAFE_ORDER if c in df["Nama_Cafe"].values]:
            rows.append(agg_pair(df[df["Nama_Cafe"] == cafe], cafe))
        bar_color_ada = INDIGO

    res = pd.DataFrame(rows)
    x_labels = [
        f"{r.label}<br>(Ada: {int(r.m_Ada)}m, n={int(r.n_Ada)} | Tidak: {int(r.m_Tidak)}m, n={int(r.n_Tidak)})"
        for r in res.itertuples()
    ]

    vals_ada = res["util_Ada"].fillna(0).values
    vals_tidak = res["util_Tidak"].fillna(0).values

    fig.add_trace(
        go.Bar(
            name="Stopkontak Ada",
            x=x_labels,
            y=vals_ada,
            marker_color=bar_color_ada,
            text=[fmt_pct(v, 1) if pd.notna(raw) else "Tidak ada<br>sampel" for v, raw in zip(vals_ada, res["util_Ada"])],
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([res["n_Ada"], res["m_Ada"], res["opt_Ada"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Stopkontak Ada - Weighted Util: %{y:.2f}%<br>"
                "Optimal: %{customdata[2]:.2f}%<br>"
                "Observasi (n): %{customdata[0]:,} | Meja unik: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Stopkontak Tidak",
            x=x_labels,
            y=vals_tidak,
            marker_color=GRAY,
            text=[fmt_pct(v, 1) if pd.notna(raw) else "Tidak ada<br>sampel" for v, raw in zip(vals_tidak, res["util_Tidak"])],
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([res["n_Tidak"], res["m_Tidak"], res["opt_Tidak"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Stopkontak Tidak - Weighted Util: %{y:.2f}%<br>"
                "Optimal: %{customdata[2]:.2f}%<br>"
                "Observasi (n): %{customdata[0]:,} | Meja unik: %{customdata[1]}<extra></extra>"
            ),
        )
    )

    for idx, r in enumerate(res.itertuples()):
        if pd.notna(r.util_Ada) and pd.notna(r.util_Tidak):
            diff = r.util_Ada - r.util_Tidak
            top_y = max(r.util_Ada, r.util_Tidak)
            positive = diff >= 0
            fig.add_annotation(
                x=x_labels[idx],
                y=top_y + 11.5,
                text=f"<b>{fmt_pp(diff, 2)}</b>",
                showarrow=False,
                font=dict(family=FONT_FAMILY, size=11, color=INDIGO_INK if positive else ROSE),
                bgcolor="#EEF2FF" if positive else "#FFF1F2",
                bordercolor="#A5B4FC" if positive else PINK_SOFT,
                borderwidth=1.2,
                borderpad=4,
            )

    max_y = max(float(vals_ada.max()) if len(vals_ada) else 0, float(vals_tidak.max()) if len(vals_tidak) else 0, 15.0)
    fig.update_layout(barmode="group", bargroupgap=0.16)
    fig.update_yaxes(title_text="Weighted Capacity Utilization (%)", range=[0, max_y + 22])
    return apply_base_layout(fig)


def build_chart_temporal_slots(df: pd.DataFrame, kpi: dict) -> go.Figure:
    grp = (
        df.groupby("Jam_Pengamatan", observed=True)
        .agg(
            Observasi=("Id_Observasi", "count"),
            Meja_Unik=("Id_Meja", "nunique"),
            Kapasitas_Slot=("Kapasitas_Meja", "sum"),
            Pengunjung_Slot=("Jumlah_Pengunjung", "sum"),
            Mean_Occ_Pct=("Rasio_Hitung", lambda s: s.mean() * 100),
        )
        .reset_index()
    )
    grp["Weighted_Util_Pct"] = np.where(grp["Kapasitas_Slot"] > 0, grp["Pengunjung_Slot"] / grp["Kapasitas_Slot"] * 100, 0)
    grp["Jam_Str"] = grp["Jam_Pengamatan"].astype(str)

    fig = go.Figure()

    phase_shades = [
        ("12:30", "15:45", "rgba(94, 234, 212, 0.10)"),
        ("16:00", "18:45", "rgba(125, 211, 252, 0.10)"),
        ("19:00", "20:15", "rgba(196, 181, 253, 0.13)"),
        ("20:30", "22:30", "rgba(249, 168, 212, 0.13)"),
    ]
    available_slots = list(grp["Jam_Str"])
    for start_t, end_t, fill_col in phase_shades:
        in_range = [s for s in available_slots if start_t <= s <= end_t]
        if len(in_range) >= 2:
            fig.add_vrect(x0=in_range[0], x1=in_range[-1], fillcolor=fill_col, layer="below", line_width=0)

    fig.add_trace(
        go.Scatter(
            name="Weighted Utilization (%)",
            x=grp["Jam_Str"],
            y=grp["Weighted_Util_Pct"],
            mode="lines+markers",
            fill="tozeroy",
            fillcolor="rgba(13, 148, 136, 0.14)",
            line=dict(color=TEAL_DEEP, width=2.5, shape="spline", smoothing=0.45),
            marker=dict(size=5, color=TEAL_DEEP),
            customdata=np.stack([grp["Observasi"], grp["Meja_Unik"], grp["Pengunjung_Slot"], grp["Kapasitas_Slot"]], axis=-1),
            hovertemplate=(
                "<b>Pukul %{x}</b><br>Weighted Utilization: %{y:.2f}%<br>"
                "Terisi: %{customdata[2]:,} / %{customdata[3]:,} kursi-slot<br>"
                "Observasi (n): %{customdata[0]:,} | Meja unik: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Mean Occupancy Ratio (%)",
            x=grp["Jam_Str"],
            y=grp["Mean_Occ_Pct"],
            mode="lines+markers",
            line=dict(color=VIOLET, width=1.8, dash="dot"),
            marker=dict(size=4, color=VIOLET),
            customdata=np.stack([grp["Observasi"], grp["Meja_Unik"]], axis=-1),
            hovertemplate=(
                "<b>Pukul %{x}</b><br>Mean Occupancy Ratio: %{y:.2f}%<br>"
                "Observasi (n): %{customdata[0]:,} | Meja unik: %{customdata[1]}<extra></extra>"
            ),
        )
    )

    fig.add_hline(
        y=kpi["weighted_util"],
        line_dash="dash",
        line_color=PINK,
        line_width=1.6,
        annotation_text=f"Rata-rata Weighted: {fmt_pct(kpi['weighted_util'])}",
        annotation_position="top left",
        annotation_font=dict(family=FONT_FAMILY, size=10.5, color="#BE185D"),
    )

    if len(grp) >= 2:
        row_max = grp.loc[grp["Weighted_Util_Pct"].idxmax()]
        row_min = grp.loc[grp["Weighted_Util_Pct"].idxmin()]
        fig.add_annotation(
            x=row_max["Jam_Str"],
            y=row_max["Weighted_Util_Pct"],
            text=f"<b>Tertinggi {row_max['Jam_Str']}: {fmt_pct(row_max['Weighted_Util_Pct'])}</b>",
            showarrow=True,
            arrowhead=2,
            arrowcolor=TEAL_DEEP,
            ax=-46,
            ay=-28,
            font=dict(family=FONT_FAMILY, size=10.5, color=TEAL_DEEP),
            bgcolor="#FFFFFF",
            bordercolor=TEAL_SOFT,
            borderwidth=1.2,
            borderpad=3.5,
        )
        fig.add_annotation(
            x=row_min["Jam_Str"],
            y=row_min["Weighted_Util_Pct"],
            text=f"<b>Terendah {row_min['Jam_Str']}: {fmt_pct(row_min['Weighted_Util_Pct'])}</b>",
            showarrow=True,
            arrowhead=2,
            arrowcolor=ROSE,
            ax=36,
            ay=28,
            font=dict(family=FONT_FAMILY, size=10.5, color=ROSE),
            bgcolor="#FFFFFF",
            bordercolor=PINK_SOFT,
            borderwidth=1.2,
            borderpad=3.5,
        )

    max_y = max(float(grp["Weighted_Util_Pct"].max()), float(grp["Mean_Occ_Pct"].max()), 20.0) if not grp.empty else 60.0
    fig.update_xaxes(title_text="Jam Pengamatan (HH:MM)", tickangle=-45, nticks=15)
    fig.update_yaxes(title_text="Tingkat Okupansi (%)", range=[0, max_y + 15])
    return apply_base_layout(fig)


def build_chart_temporal_phases(df: pd.DataFrame, kpi: dict) -> go.Figure:
    grp = (
        df.groupby("Fase_Waktu", observed=True)
        .agg(
            Slot=("Jam_Pengamatan", "nunique"),
            Observasi=("Id_Observasi", "count"),
            Meja_Unik=("Id_Meja", "nunique"),
            Kapasitas_Slot=("Kapasitas_Meja", "sum"),
            Pengunjung_Slot=("Jumlah_Pengunjung", "sum"),
            Unused_Slot=("Unused_Capacity", "sum"),
        )
        .reset_index()
    )
    grp["Weighted_Util_Pct"] = np.where(grp["Kapasitas_Slot"] > 0, grp["Pengunjung_Slot"] / grp["Kapasitas_Slot"] * 100, 0)
    grp["Pangsa_Unused_Pct"] = np.where(kpi["total_unused"] > 0, grp["Unused_Slot"] / kpi["total_unused"] * 100, 0)

    x_labels = [
        f"{str(r.Fase_Waktu).split(' (')[0]}<br>({str(r.Fase_Waktu).split('(')[1].rstrip(')')}, n={int(r.Observasi)})"
        for r in grp.itertuples()
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Weighted Utilization (%)",
            x=x_labels,
            y=grp["Weighted_Util_Pct"],
            marker_color=TEAL,
            text=[fmt_pct(v, 1) for v in grp["Weighted_Util_Pct"]],
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([grp["Observasi"], grp["Meja_Unik"], grp["Slot"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Weighted Utilization: %{y:.2f}%<br>"
                "Observasi (n): %{customdata[0]:,} | Meja unik: %{customdata[1]} | Slot: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Pangsa Unused Capacity (%)",
            x=x_labels,
            y=grp["Pangsa_Unused_Pct"],
            marker_color=LILAC,
            text=[fmt_pct(v, 1) for v in grp["Pangsa_Unused_Pct"]],
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([grp["Unused_Slot"], grp["Observasi"], grp["Meja_Unik"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>Pangsa Unused Capacity: %{y:.2f}% (%{customdata[0]:,} kursi-slot)<br>"
                "Observasi (n): %{customdata[1]:,} | Meja unik: %{customdata[2]}<extra></extra>"
            ),
        )
    )

    max_y = max(
        float(grp["Weighted_Util_Pct"].max()) if not grp.empty else 0,
        float(grp["Pangsa_Unused_Pct"].max()) if not grp.empty else 0,
        15.0,
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Persentase (%)", range=[0, max_y + 14])
    return apply_base_layout(fig)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-base: #F2F7F5;
            --bg-canvas: #F4F7F6;
            --sidebar-bg: rgba(248, 251, 250, 0.88);
            --glass-bg: rgba(255, 255, 255, 0.78);
            --glass-border: rgba(15, 118, 110, 0.14);
            --glass-border-hover: rgba(15, 118, 110, 0.38);
            --glass-shadow: 0 4px 20px -2px rgba(15, 31, 28, 0.05), 0 1px 3px rgba(15, 31, 28, 0.04);
            --glass-shadow-hover: 0 12px 28px -6px rgba(15, 118, 110, 0.14);
            --glass-rim: inset 0 1px 0 rgba(255, 255, 255, 0.85);
            --emerald-primary: #0F766E;
            --emerald-rich: #059669;
            --emerald-bright: #10B981;
            --ocean-cyan: #0EA5E9;
            --text-primary: #0F1F1C;
            --text-secondary: #4B635E;
            --divider: rgba(15, 118, 110, 0.12);
        }

        html, body, .stApp, .stMarkdown, .stButton, .stRadio, .stMultiSelect, .stDataFrame,
        section[data-testid="stSidebar"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        }
        .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            color: var(--text-primary);
            background:
                radial-gradient(circle at 0% 0%, #E6F4F0 0%, transparent 48%),
                radial-gradient(circle at 100% 100%, #EDF6FA 0%, transparent 50%),
                var(--bg-canvas) !important;
            background-attachment: fixed !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        section[data-testid="stSidebar"] {
            background: var(--sidebar-bg) !important;
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border-right: 1px solid var(--glass-border);
        }
        .block-container {
            max-width: 100% !important;
            padding: 1.25rem 2.2rem 1.8rem 2.2rem !important;
        }

        /* Glassmorphic Glow Cards: topbar & chart containers */
        .st-key-topbar,
        .st-key-chart1, .st-key-chart2, .st-key-chart3, .st-key-chart4 {
            position: relative;
            overflow: hidden;
            background: var(--glass-bg);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid var(--glass-border);
            border-radius: 16px;
            box-shadow: var(--glass-shadow), var(--glass-rim);
        }
        .st-key-topbar {
            overflow: visible;
            padding: 0.95rem 1.3rem 0.9rem 1.3rem;
            margin-bottom: 0.35rem;
            z-index: 20;
        }
        .st-key-chart1, .st-key-chart2, .st-key-chart3, .st-key-chart4 {
            padding: 1.15rem 1.2rem 1.1rem 1.2rem;
            transition: transform 0.24s ease, box-shadow 0.24s ease, border-color 0.24s ease;
        }
        .st-key-chart1::before, .st-key-chart2::before,
        .st-key-chart3::before, .st-key-chart4::before {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: inherit;
            background: radial-gradient(360px circle at 100% 0%, rgba(16, 185, 129, 0.06), rgba(14, 165, 233, 0.04) 45%, transparent 72%);
            opacity: 1;
            pointer-events: none;
            transition: opacity 0.25s ease;
            z-index: 0;
        }
        .st-key-chart1::after, .st-key-chart2::after,
        .st-key-chart3::after, .st-key-chart4::after {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: inherit;
            background: radial-gradient(320px circle at var(--mouse-x, -999px) var(--mouse-y, -999px), rgba(16, 185, 129, 0.14), rgba(14, 165, 233, 0.06) 45%, transparent 75%);
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.22s ease;
            z-index: 0;
        }
        .st-key-chart1:hover::after, .st-key-chart2:hover::after,
        .st-key-chart3:hover::after, .st-key-chart4:hover::after {
            opacity: 1;
        }
        .st-key-chart1:hover, .st-key-chart2:hover,
        .st-key-chart3:hover, .st-key-chart4:hover {
            transform: translateY(-2px);
            border-color: var(--glass-border-hover);
            box-shadow: var(--glass-shadow-hover), var(--glass-rim);
        }
        .st-key-chart1 > *, .st-key-chart2 > *,
        .st-key-chart3 > *, .st-key-chart4 > * {
            position: relative;
            z-index: 1;
        }

        /* Full-Width Compact Top Bar */
        .topbar-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
            padding-bottom: 0.72rem;
            margin-bottom: 0.18rem;
            border-bottom: 1px solid var(--divider);
        }
        .brand-kicker {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--emerald-primary);
            background: rgba(15, 118, 110, 0.10);
            border: 1px solid rgba(15, 118, 110, 0.22);
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 6px;
        }
        .brand-title {
            font-size: 1.46rem;
            font-weight: 800;
            color: var(--text-primary);
            letter-spacing: -0.025em;
            line-height: 1.24;
        }
        .brand-sub {
            font-size: 0.87rem;
            color: var(--text-secondary);
            margin-top: 3px;
        }
        .chip-row {
            display: flex;
            gap: 6px;
            flex-wrap: wrap;
            justify-content: flex-end;
        }
        .chip {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            color: var(--text-secondary);
            background: rgba(255, 255, 255, 0.85);
            border: 1px solid var(--glass-border);
            padding: 5px 11px;
            border-radius: 999px;
            letter-spacing: 0.02em;
        }
        .chip-accent {
            color: var(--emerald-primary);
            background: rgba(15, 118, 110, 0.10);
            border-color: rgba(15, 118, 110, 0.24);
            font-weight: 700;
            letter-spacing: 0.05em;
        }
        .st-key-topbar label, .st-key-topbar label p {
            color: var(--text-secondary) !important;
            font-size: 0.74rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.03em;
        }
        .st-key-topbar div[data-baseweb="select"] > div {
            background-color: rgba(255, 255, 255, 0.88) !important;
            border: 1px solid rgba(15, 118, 110, 0.18) !important;
            border-radius: 10px !important;
            transition: border-color 0.18s ease, box-shadow 0.18s ease;
        }
        .st-key-topbar div[data-baseweb="select"] > div:focus-within {
            border-color: var(--emerald-primary) !important;
            box-shadow: 0 0 0 2px rgba(15, 118, 110, 0.14) !important;
        }
        .st-key-topbar span[data-baseweb="tag"] {
            background-color: rgba(15, 118, 110, 0.10) !important;
            color: var(--emerald-primary) !important;
            border: 1px solid rgba(15, 118, 110, 0.24) !important;
            border-radius: 7px !important;
            font-size: 0.75rem !important;
            font-weight: 600 !important;
        }
        .st-key-topbar span[data-baseweb="tag"] svg {
            fill: var(--emerald-primary) !important;
        }
        .st-key-topbar div[data-testid="stButton"] > button {
            background: rgba(255, 255, 255, 0.85) !important;
            border: 1px solid rgba(15, 118, 110, 0.18) !important;
            color: var(--text-primary) !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            transition: transform 0.18s ease, background 0.18s ease, border-color 0.18s ease, color 0.18s ease, box-shadow 0.18s ease;
        }
        .st-key-topbar div[data-testid="stButton"] > button:hover {
            background: rgba(15, 118, 110, 0.07) !important;
            border-color: var(--emerald-primary) !important;
            color: var(--emerald-primary) !important;
            transform: translateY(-1.5px);
            box-shadow: 0 6px 16px -4px rgba(15, 118, 110, 0.18);
        }
        .st-key-topbar div[data-testid="stButton"] > button:active {
            transform: scale(0.98) !important;
        }
        .scope-row {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            font-size: 0.78rem;
            color: var(--text-secondary);
            font-weight: 600;
        }
        .scope-pill {
            font-variant-numeric: tabular-nums;
            background: rgba(15, 118, 110, 0.09);
            border: 1px solid rgba(15, 118, 110, 0.22);
            color: var(--emerald-primary);
            font-weight: 700;
            padding: 3px 10px;
            border-radius: 999px;
        }

        /* Glassmorphic Glow KPI Cards */
        .kpi-card {
            position: relative;
            overflow: hidden;
            height: 100%;
            min-height: 174px;
            padding: 18px 20px 16px 20px;
            border-radius: 16px;
            background: var(--glass-bg);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid var(--glass-border);
            box-shadow: var(--glass-shadow), var(--glass-rim);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: transform 0.24s ease, box-shadow 0.24s ease, border-color 0.24s ease;
        }
        .kpi-card::before {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: inherit;
            background: radial-gradient(240px circle at 100% 0%, rgba(16, 185, 129, 0.08), rgba(14, 165, 233, 0.04) 55%, transparent 78%);
            opacity: 0.75;
            pointer-events: none;
            transition: opacity 0.25s ease;
        }
        .kpi-card::after {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: inherit;
            background: radial-gradient(320px circle at var(--mouse-x, -999px) var(--mouse-y, -999px), rgba(16, 185, 129, 0.14), rgba(14, 165, 233, 0.06) 45%, transparent 75%);
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.22s ease;
        }
        .kpi-card > * {
            position: relative;
            z-index: 1;
        }
        .kpi-card:hover {
            transform: translateY(-3px);
            border-color: var(--glass-border-hover);
            box-shadow: var(--glass-shadow-hover), var(--glass-rim);
        }
        .kpi-card:hover::before {
            opacity: 1;
        }
        .kpi-card:hover::after {
            opacity: 1;
        }
        .kpi-featured {
            background: linear-gradient(135deg, #0F766E 0%, #059669 100%);
            border: 1px solid rgba(255, 255, 255, 0.28);
            box-shadow: 0 12px 28px -4px rgba(15, 118, 110, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.32);
        }
        .kpi-featured::before {
            background: radial-gradient(240px circle at 100% 0%, rgba(255, 255, 255, 0.22), rgba(14, 165, 233, 0.14) 55%, transparent 75%);
            opacity: 1;
        }
        .kpi-featured::after {
            background: radial-gradient(300px circle at var(--mouse-x, -999px) var(--mouse-y, -999px), rgba(255, 255, 255, 0.22), rgba(14, 165, 233, 0.10) 45%, transparent 75%);
        }
        .kpi-featured:hover {
            border-color: rgba(255, 255, 255, 0.48);
            box-shadow: 0 16px 34px -4px rgba(15, 118, 110, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.4);
        }
        .kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            margin-bottom: 6px;
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-secondary);
        }
        .kpi-badge {
            font-size: 0.64rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            padding: 3px 9px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.38);
            color: #FFFFFF;
            white-space: nowrap;
        }
        .kpi-value {
            font-size: 2.28rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            line-height: 1.12;
            font-variant-numeric: tabular-nums;
            margin-bottom: 6px;
        }
        .kpi-sub1 {
            font-size: 0.83rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            color: var(--text-primary);
        }
        .kpi-sub2 {
            font-size: 0.77rem;
            font-variant-numeric: tabular-nums;
            color: var(--text-secondary);
            margin-bottom: 12px;
        }
        .kpi-featured .kpi-label { color: rgba(255, 255, 255, 0.88); }
        .kpi-featured .kpi-value { color: #FFFFFF; }
        .kpi-featured .kpi-sub1 { color: #FFFFFF; }
        .kpi-featured .kpi-sub2 { color: rgba(255, 255, 255, 0.84); }
        .kpi-track {
            width: 100%;
            height: 6px;
            border-radius: 999px;
            background: rgba(15, 118, 110, 0.12);
            overflow: hidden;
        }
        .kpi-featured .kpi-track { background: rgba(255, 255, 255, 0.28); }
        .kpi-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Chart card header and emerald pill toggle */
        .card-title {
            font-size: 1.02rem;
            font-weight: 800;
            color: var(--text-primary);
            letter-spacing: -0.015em;
            margin-bottom: 2px;
        }
        .card-caption {
            font-size: 0.8rem;
            color: var(--text-secondary);
            margin-bottom: 8px;
        }
        .toggle-spacer {
            height: 40px;
            display: flex;
            align-items: center;
        }
        .static-pill {
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--emerald-primary);
            background: rgba(15, 118, 110, 0.10);
            border: 1px solid rgba(15, 118, 110, 0.22);
            padding: 5px 12px;
            border-radius: 999px;
            letter-spacing: 0.02em;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            background: rgba(15, 118, 110, 0.06);
            border: 1px solid var(--glass-border);
            padding: 4px;
            border-radius: 999px;
            display: inline-flex;
            flex-wrap: wrap;
            gap: 4px;
            width: fit-content;
        }
        div[data-testid="stRadio"] label {
            border-radius: 999px;
            padding: 5px 14px !important;
            margin: 0 !important;
            cursor: pointer;
            transition: background 0.18s ease, color 0.18s ease, transform 0.16s ease;
        }
        div[data-testid="stRadio"] label:hover {
            background: rgba(15, 118, 110, 0.09);
        }
        div[data-testid="stRadio"] label > div:first-child {
            display: none !important;
        }
        div[data-testid="stRadio"] label p {
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: #334155 !important;
            margin: 0 !important;
        }
        div[data-testid="stRadio"] label:hover p {
            color: var(--emerald-primary) !important;
        }
        div[data-testid="stRadio"] label:has(input:checked) {
            background: linear-gradient(135deg, #0F766E 0%, #059669 100%) !important;
            box-shadow: 0 6px 16px -4px rgba(15, 118, 110, 0.35);
        }
        div[data-testid="stRadio"] label:has(input:checked) p {
            color: #FFFFFF !important;
        }

        /* Insight Footer Strip (1 natural paragraph with 4px accent border) */
        .insight-strip {
            position: relative;
            overflow: hidden;
            margin-top: 8px;
            padding: 13px 16px;
            border-radius: 14px;
            background: rgba(244, 249, 247, 0.85);
            border: 1px solid var(--glass-border);
            border-left: 4px solid #0D9488;
            min-height: 98px;
            display: flex;
            align-items: center;
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease, background 0.22s ease;
        }
        .insight-strip.insight-indigo {
            border-left-color: #6366F1;
        }
        .insight-strip::after {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: inherit;
            background: radial-gradient(300px circle at var(--mouse-x, -999px) var(--mouse-y, -999px), rgba(16, 185, 129, 0.12), rgba(14, 165, 233, 0.05) 45%, transparent 75%);
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.22s ease;
        }
        .insight-strip > * {
            position: relative;
            z-index: 1;
        }
        .insight-strip:hover {
            transform: translateY(-2px);
            background: rgba(255, 255, 255, 0.92);
            border-color: rgba(15, 118, 110, 0.30);
            border-left-color: #0D9488;
            box-shadow: 0 8px 20px -6px rgba(15, 118, 110, 0.12);
        }
        .insight-strip.insight-indigo:hover {
            border-left-color: #6366F1;
        }
        .insight-strip:hover::after {
            opacity: 1;
        }
        .insight-text {
            font-size: 0.83rem;
            font-variant-numeric: tabular-nums;
            line-height: 1.58;
            color: var(--text-secondary);
            margin: 0;
        }
        .insight-text b {
            color: var(--text-primary);
            font-weight: 700;
        }

        /* Tables */
        div[data-testid="stDataFrame"] {
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(15, 118, 110, 0.18);
            box-shadow: 0 2px 10px rgba(15, 31, 28, 0.04);
            font-variant-numeric: tabular-nums;
        }
        .table-label {
            font-size: 0.82rem;
            font-weight: 700;
            color: var(--text-primary);
            margin: 6px 0 6px 0;
        }

        /* Footer */
        .footer-strip {
            margin-top: 1.15rem;
            padding: 13px 18px;
            border-radius: 16px;
            background: var(--glass-bg);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid var(--glass-border);
            box-shadow: var(--glass-shadow), var(--glass-rim);
            font-size: 0.8rem;
            font-variant-numeric: tabular-nums;
            color: var(--text-secondary);
            line-height: 1.55;
        }
        .footer-strip b { color: var(--text-primary); }

        @media (prefers-reduced-motion: reduce) {
            .kpi-card, .st-key-chart1, .st-key-chart2, .st-key-chart3, .st-key-chart4,
            .insight-strip, .st-key-topbar div[data-testid="stButton"] > button {
                transition: none !important;
                transform: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_interactive_cursor() -> None:
    components.html(
        """
        <script>
        (function () {
            try {
                const parentWin = window.parent;
                const parentDoc = parentWin.document;
                if (!parentDoc || !parentDoc.body) return;

                const reducedMotion = parentWin.matchMedia('(prefers-reduced-motion: reduce)').matches;
                const coarsePointer = parentWin.matchMedia('(pointer: coarse)').matches;

                if (!parentWin.__emeraldSpotlightBound) {
                    parentWin.__emeraldSpotlightBound = true;
                    let rafSpotlight = null;
                    let lastEv = null;
                    const cardSelector = '.kpi-card, .insight-strip, .st-key-chart1, .st-key-chart2, .st-key-chart3, .st-key-chart4';

                    parentDoc.addEventListener('mousemove', function (ev) {
                        lastEv = ev;
                        if (rafSpotlight) return;
                        rafSpotlight = parentWin.requestAnimationFrame(function () {
                            rafSpotlight = null;
                            if (!lastEv) return;
                            const target = lastEv.target && lastEv.target.closest ? lastEv.target.closest(cardSelector) : null;
                            if (!target) return;
                            const rect = target.getBoundingClientRect();
                            target.style.setProperty('--mouse-x', (lastEv.clientX - rect.left) + 'px');
                            target.style.setProperty('--mouse-y', (lastEv.clientY - rect.top) + 'px');
                        });
                    }, { passive: true });
                }

                if (reducedMotion || coarsePointer) return;

                let ring = parentDoc.getElementById('emerald-cursor-ring');
                if (!ring) {
                    ring = parentDoc.createElement('div');
                    ring.id = 'emerald-cursor-ring';
                    Object.assign(ring.style, {
                        position: 'fixed',
                        top: '0px',
                        left: '0px',
                        width: '24px',
                        height: '24px',
                        marginLeft: '-12px',
                        marginTop: '-12px',
                        borderRadius: '50%',
                        border: '1.5px solid rgba(15, 118, 110, 0.45)',
                        background: 'rgba(16, 185, 129, 0.06)',
                        pointerEvents: 'none',
                        zIndex: '99999',
                        opacity: '0',
                        transform: 'translate3d(-100px, -100px, 0) scale(1)',
                        transition: 'opacity 0.18s ease, border-color 0.18s ease, background 0.18s ease',
                        willChange: 'transform, opacity'
                    });
                    parentDoc.body.appendChild(ring);
                }

                if (!parentWin.__emeraldCursorRingBound) {
                    parentWin.__emeraldCursorRingBound = true;
                    let mouseX = -100, mouseY = -100;
                    let ringX = -100, ringY = -100;
                    let currentScale = 1, targetScale = 1;
                    let visible = false;
                    let overPlotly = false;
                    const interactiveSelector = 'button, a, input, select, [role="button"], [data-baseweb="select"], [data-testid="stRadio"] label, tbody tr';

                    parentDoc.addEventListener('mousemove', function (e) {
                        mouseX = e.clientX;
                        mouseY = e.clientY;
                        visible = true;
                        const el = e.target;
                        overPlotly = !!(el && el.closest && el.closest('.js-plotly-plot'));
                        const isInteractive = !overPlotly && !!(el && el.closest && el.closest(interactiveSelector));
                        targetScale = isInteractive ? 1.55 : 1;

                        const r = parentDoc.getElementById('emerald-cursor-ring');
                        if (!r) return;
                        r.style.opacity = overPlotly ? '0' : '1';
                        r.style.borderColor = isInteractive ? '#059669' : 'rgba(15, 118, 110, 0.45)';
                        r.style.background = isInteractive ? 'rgba(5, 150, 105, 0.10)' : 'rgba(16, 185, 129, 0.06)';
                    }, { passive: true });

                    parentDoc.addEventListener('mouseleave', function () {
                        visible = false;
                        const r = parentDoc.getElementById('emerald-cursor-ring');
                        if (r) r.style.opacity = '0';
                    });

                    function tick() {
                        const r = parentDoc.getElementById('emerald-cursor-ring');
                        if (r && visible) {
                            ringX += (mouseX - ringX) * 0.18;
                            ringY += (mouseY - ringY) * 0.18;
                            currentScale += (targetScale - currentScale) * 0.22;
                            r.style.transform = 'translate3d(' + ringX.toFixed(1) + 'px, ' + ringY.toFixed(1) + 'px, 0) scale(' + currentScale.toFixed(3) + ')';
                        }
                        parentWin.requestAnimationFrame(tick);
                    }
                    parentWin.requestAnimationFrame(tick);
                }
            } catch (err) {
                // Ignore cross-origin iframe restriction if present
            }
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def render_kpi_card(
    label: str,
    value: str,
    sub1: str,
    sub2: str,
    progress_pct: float,
    fill_css: str,
    value_color: str = INK,
    featured: bool = False,
) -> None:
    clamped = max(0.0, min(100.0, float(progress_pct)))
    cls = "kpi-card kpi-featured" if featured else "kpi-card"
    badge = '<span class="kpi-badge">KPI UTAMA</span>' if featured else ""
    value_style = "" if featured else f' style="color: {value_color};"'
    st.markdown(
        f"""
        <div class="{cls}">
            <div>
                <div class="kpi-top"><span class="kpi-label">{label}</span>{badge}</div>
                <div class="kpi-value"{value_style}>{value}</div>
                <div class="kpi-sub1">{sub1}</div>
                <div class="kpi-sub2">{sub2}</div>
            </div>
            <div class="kpi-track"><div class="kpi-fill" style="width: {clamped:.2f}%; background: {fill_css};"></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card_header(title: str, caption: str) -> None:
    st.markdown(
        f'<div class="card-title">{title}</div><div class="card-caption">{caption}</div>',
        unsafe_allow_html=True,
    )


def render_insight(text_html: str, accent: str = "teal") -> None:
    cls = "insight-strip insight-indigo" if accent == "indigo" else "insight-strip"
    st.markdown(
        f'<div class="{cls}"><p class="insight-text">{text_html}</p></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Dashboard Efisiensi Meja Coffee Shop",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    inject_interactive_cursor()

    df_all = load_data()
    all_cafes = [c for c in CAFE_ORDER if c in df_all["Nama_Cafe"].unique()]
    all_sizes = sorted([int(x) for x in df_all["Kapasitas_Meja"].unique()])
    all_outlets = ["Ada", "Tidak"]
    all_phases = list(FASE_ORDER)

    defaults = {"f_cafe": all_cafes, "f_size": all_sizes, "f_outlet": all_outlets, "f_phase": all_phases}
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    def reset_filters() -> None:
        for k, v in defaults.items():
            st.session_state[k] = v

    # Full-Width Compact Top Bar
    with st.container(key="topbar"):
        st.markdown(
            """
            <div class="topbar-head">
                <div>
                    <div class="brand-kicker">Coffee Shop Seating Analytics</div>
                    <div class="brand-title">Analisis Efisiensi Penggunaan Meja pada Coffee Shop</div>
                    <div class="brand-sub">Kapasitas tempat duduk yang tersedia tidak selalu mencerminkan pemanfaatan ruang yang efektif.</div>
                </div>
                <div class="chip-row">
                    <span class="chip chip-accent">UAS Visualisasi Data</span>
                    <span class="chip">1.193 Observasi</span>
                    <span class="chip">62 Meja Unik</span>
                    <span class="chip">3 Coffee Shop</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        f1, f2, f3, f4, f5 = st.columns([2.2, 1.8, 1.5, 2.7, 0.95], gap="small")
        with f1:
            sel_cafe = st.multiselect("Coffee Shop", options=all_cafes, key="f_cafe")
        with f2:
            sel_size = st.multiselect(
                "Kapasitas Meja",
                options=all_sizes,
                format_func=lambda x: f"{x} kursi",
                key="f_size",
            )
        with f3:
            sel_outlet = st.multiselect("Stopkontak", options=all_outlets, key="f_outlet")
        with f4:
            sel_phase = st.multiselect("Fase Waktu", options=all_phases, key="f_phase")
        with f5:
            st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
            st.button("Reset Filter", on_click=reset_filters, width="stretch")

        df_f = df_all[
            df_all["Nama_Cafe"].isin(sel_cafe)
            & df_all["Kapasitas_Meja"].isin(sel_size)
            & df_all["Ketersediaan_Stopkontak"].isin(sel_outlet)
            & df_all["Fase_Waktu"].isin(sel_phase)
        ].copy()

        if df_f.empty:
            st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini. Klik 'Reset Filter' untuk mengembalikan seluruh cakupan data.")
            st.stop()

        kpi = compute_kpis(df_f)
        st.markdown(
            f"""
            <div class="scope-row">
                Cakupan aktif
                <span class="scope-pill">{fmt_int(kpi['total_obs'])} observasi</span>
                <span class="scope-pill">{fmt_int(kpi['total_meja'])} meja unik</span>
                <span class="scope-pill">{fmt_int(kpi['total_kap'])} kursi-slot tersedia</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # KPI row with one featured gradient card
    k1, k2, k3, k4 = st.columns([1.3, 1, 1, 1], gap="medium")
    with k1:
        render_kpi_card(
            "Weighted Capacity Utilization",
            fmt_pct(kpi["weighted_util"]),
            f"{fmt_int(kpi['total_peng'])} / {fmt_int(kpi['total_kap'])} kursi-slot terisi",
            f"Mean Occupancy Ratio: {fmt_pct(kpi['mean_occ'])}",
            progress_pct=kpi["weighted_util"],
            fill_css="#FFFFFF",
            featured=True,
        )
    with k2:
        render_kpi_card(
            "Unused Capacity Rate",
            fmt_pct(kpi["unused_rate"]),
            f"{fmt_int(kpi['total_unused'])} kursi-slot tidak terpakai",
            f"{fmt_pct(kpi['pct_kosong_of_unused'])} kosong | {fmt_pct(kpi['pct_parsial_of_unused'])} parsial",
            progress_pct=kpi["unused_rate"],
            fill_css=f"linear-gradient(90deg, {ROSE_MID}, {PINK_SOFT})",
            value_color=ROSE,
        )
    with k3:
        render_kpi_card(
            "Proporsi Observasi Optimal",
            fmt_pct(kpi["optimal_pct"]),
            f"{fmt_int(kpi['optimal_n'])} / {fmt_int(kpi['total_obs'])} observasi",
            f"{fmt_int(kpi['optimal_parsial_n'])} obs. masih menyisakan kursi",
            progress_pct=kpi["optimal_pct"],
            fill_css=f"linear-gradient(90deg, {TEAL}, {TEAL_SOFT})",
            value_color=TEAL_DEEP,
        )
    with k4:
        render_kpi_card(
            "Meja Dead Zone",
            f"{fmt_int(kpi['dead_zone_n'])} Meja",
            f"{fmt_pct(kpi['dead_zone_pct'])} dari {fmt_int(kpi['total_meja'])} meja unik",
            f"{fmt_int(kpi['always_empty_n'])} meja kosong 100%",
            progress_pct=kpi["dead_zone_pct"],
            fill_css=f"linear-gradient(90deg, {VIOLET}, {LILAC_SOFT})",
            value_color="#6D28D9",
        )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # Row 2 — Chart 1 & Chart 2
    r2_left, r2_right = st.columns([1, 1], gap="medium")

    with r2_left:
        with st.container(key="chart1"):
            render_card_header(
                "1. Dekomposisi Kapasitas & Sumber Kursi Tidak Terpakai",
                f"Konversi {fmt_int(kpi['total_kap'])} kursi-slot menjadi kursi terisi dan kursi tidak terpakai",
            )
            mode_c1 = st.radio(
                "Tampilan Dekomposisi",
                ["Sumber Status", "Per Ukuran Meja"],
                horizontal=True,
                label_visibility="collapsed",
                key="mode_c1",
            )
            st.plotly_chart(build_chart_capacity_decomp(df_f, kpi, mode_c1), width="stretch")
            render_insight(
                f"Sebanyak <b>{fmt_pct(kpi['unused_rate'])}</b> kapasitas (<b>{fmt_int(kpi['total_unused'])} kursi-slot</b>) tidak terpakai "
                f"dan <b>{fmt_pct(kpi['pct_parsial_of_unused'])}</b> di antaranya berasal dari meja yang sedang terisi sebagian "
                f"(termasuk <b>{fmt_int(kpi['unused_optimal'])} kursi sisa</b> dari <b>{fmt_int(kpi['optimal_parsial_n'])} observasi Optimal</b>), "
                "sehingga penilaian berbasis status optimal saja menutupi pemborosan kapasitas fisik yang besar. "
                "Pengelola perlu memisahkan pemantauan kursi kosong total dan parsial serta menyediakan zona duduk solo atau pasangan agar meja 4 kursi tidak terblokir.",
                accent="teal",
            )

    with r2_right:
        with st.container(key="chart2"):
            render_card_header(
                "2. Trade-off Ukuran Meja: Pasokan Kursi vs. Realisasi Okupansi",
                "Pangsa pasokan kursi, pangsa pengunjung, dan Weighted Utilization per ukuran meja",
            )
            st.markdown(
                '<div class="toggle-spacer"><span class="static-pill">(*) Kategori dengan 1 meja unik</span></div>',
                unsafe_allow_html=True,
            )
            fig_c2, size_grp = build_chart_size_tradeoff(df_f, kpi)
            st.plotly_chart(fig_c2, width="stretch")

            size_map = size_grp.set_index("Kapasitas_Meja")
            if 4 in size_map.index:
                r4 = size_map.loc[4]
                diffs = []
                if 2 in size_map.index:
                    diffs.append(f"<b>{fmt_pp(r4['Weighted_Util_Pct'] - size_map.loc[2, 'Weighted_Util_Pct'])}</b> atas meja 2 kursi")
                if 8 in size_map.index:
                    diffs.append(f"<b>{fmt_pp(r4['Weighted_Util_Pct'] - size_map.loc[8, 'Weighted_Util_Pct'])}</b> atas meja 8 kursi")
                gap_txt = f" (unggul {' dan '.join(diffs)})" if diffs else ""
                insight_c2 = (
                    f"Meja 4 kursi menyumbang <b>{fmt_pct(r4['Pangsa_Pasokan_Pct'])}</b> pasokan tetapi menyerap "
                    f"<b>{fmt_pct(r4['Pangsa_Pengunjung_Pct'])}</b> pengunjung dengan utilisasi <b>{fmt_pct(r4['Weighted_Util_Pct'])}</b>{gap_txt}, "
                    "sedangkan meja besar permanen dan meja 2 kursi minim fasilitas justru memperbesar kapasitas menganggur. "
                    "Oleh karena itu, pertahankan meja 4 kursi sebagai inti tata letak dan ubah meja 6–8 kursi menjadi konfigurasi modular "
                    "(<i>catatan: meja 5 dan 6 kursi masing-masing hanya 1 meja, n=26</i>)."
                )
            else:
                best = size_grp.loc[size_grp["Weighted_Util_Pct"].idxmax()]
                insight_c2 = (
                    f"Pada cakupan aktif, utilisasi tertinggi dicatat meja <b>{int(best['Kapasitas_Meja'])} kursi</b> "
                    f"sebesar <b>{fmt_pct(best['Weighted_Util_Pct'])}</b> (n=<b>{fmt_int(best['Observasi'])}</b>), "
                    "sementara meja besar permanen dan meja 2 kursi minim fasilitas cenderung memperbesar kapasitas menganggur. "
                    "Pertahankan meja 4 kursi sebagai inti tata letak dan ubah meja 6–8 kursi menjadi konfigurasi modular "
                    "(<i>catatan: meja 5 dan 6 kursi masing-masing hanya 1 meja, n=26</i>)."
                )
            render_insight(insight_c2, accent="indigo")

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # Row 3 — Chart 3 & Chart 4
    r3_left, r3_right = st.columns([0.92, 1.08], gap="medium")

    with r3_left:
        with st.container(key="chart3"):
            render_card_header(
                "3. Ketersediaan Stopkontak & Utilisasi",
                "Perbandingan berstrata untuk mengontrol variabel perancu ukuran meja dan lokasi",
            )
            mode_c3 = st.radio(
                "Strata Stopkontak",
                ["Strata Ukuran Meja", "Strata Coffee Shop"],
                horizontal=True,
                label_visibility="collapsed",
                key="mode_c3",
            )
            st.plotly_chart(build_chart_stopkontak(df_f, mode_c3), width="stretch")

            gaps = stopkontak_gaps(df_f)
            if gaps["has_both"]:
                strata_parts = []
                if pd.notna(gaps["gap_2"]):
                    strata_parts.append(f"pada meja 2 kursi (<b>{fmt_pp(gaps['gap_2'])}</b>)")
                if gaps["cafe_gaps"]:
                    lo, hi = min(gaps["cafe_gaps"]), max(gaps["cafe_gaps"])
                    rng = fmt_pp(lo) if len(gaps["cafe_gaps"]) == 1 else f"{fmt_pp(lo).replace(' pp', '')} s.d. {fmt_pp(hi)}"
                    cafe_lbl = "di ketiga coffee shop" if len(gaps["cafe_gaps"]) == 3 else f"pada {len(gaps['cafe_gaps'])} coffee shop"
                    strata_parts.append(f"{cafe_lbl} (<b>{rng}</b>)")
                strata_txt = f" dan konsisten unggul {' maupun '.join(strata_parts)}" if strata_parts else ""
                insight_c3 = (
                    f"Meja berstopkontak mencatat utilisasi <b>{fmt_pct(gaps['u_ada'])}</b> berbanding <b>{fmt_pct(gaps['u_tdk'])}</b> "
                    f"(<b>{fmt_pp(gaps['u_ada'] - gaps['u_tdk'])}</b>){strata_txt}, sementara meja tanpa stopkontak kosong pada "
                    f"<b>{fmt_pct(gaps['unused_tdk'])}</b> observasi (asosiasi observasional). "
                    "Langkah paling konkret adalah menguji coba penambahan stopkontak pada empat meja 2 kursi <i>dead zone</i> "
                    "(<b>M030, M031, M032, M034</b>) disertai evaluasi <i>before–after</i>."
                )
            else:
                aktif = "Ada" if not df_f[df_f["Ketersediaan_Stopkontak"] == "Ada"].empty else "Tidak"
                insight_c3 = (
                    f"Filter aktif hanya memuat meja dengan stopkontak <b>{aktif}</b> (n=<b>{fmt_int(len(df_f))}</b>), "
                    "sehingga selisih utilisasi antarfasilitas belum dapat dibandingkan pada cakupan ini. "
                    "Langkah paling konkret adalah menguji coba penambahan stopkontak pada empat meja 2 kursi <i>dead zone</i> "
                    "(<b>M030, M031, M032, M034</b>) disertai evaluasi <i>before–after</i>."
                )
            render_insight(insight_c3, accent="indigo")

    with r3_right:
        with st.container(key="chart4"):
            render_card_header(
                "4. Tren Okupansi Sepanjang Jam & Meja Dead Zone",
                "Pola 41 slot waktu, ringkasan 4 fase operasional, dan daftar meja prioritas",
            )
            mode_c4 = st.radio(
                "Tampilan Temporal & Meja",
                ["Tren 41 Slot Waktu", "Ringkasan Fase Waktu", "Meja Dead Zone & Top 5"],
                horizontal=True,
                label_visibility="collapsed",
                key="mode_c4",
            )

            if mode_c4 == "Tren 41 Slot Waktu":
                st.plotly_chart(build_chart_temporal_slots(df_f, kpi), width="stretch")
            elif mode_c4 == "Ringkasan Fase Waktu":
                st.plotly_chart(build_chart_temporal_phases(df_f, kpi), width="stretch")
            else:
                tbl_perf = kpi["tbl_perf"]
                cols_disp = {
                    "Id_Meja": "Id Meja",
                    "Nama_Cafe": "Coffee Shop",
                    "Kapasitas_Meja": "Kapasitas",
                    "Ketersediaan_Stopkontak": "Stopkontak",
                    "Observasi": "n",
                    "Weighted_Util_Pct": "Weighted Util (%)",
                    "Unused_Under_Pct": "Unused+Under (%)",
                }
                dead_tbl = (
                    tbl_perf[tbl_perf["Unused_Under_Pct"] == 100]
                    .sort_values(["Weighted_Util_Pct", "Observasi"], ascending=[True, False])
                    .rename(columns=cols_disp)[list(cols_disp.values())]
                )
                top5_tbl = (
                    tbl_perf.sort_values(["Weighted_Util_Pct", "Optimal_Pct", "Observasi"], ascending=[False, False, False])
                    .head(5)
                    .rename(columns=cols_disp)[list(cols_disp.values())]
                )
                for frame in (dead_tbl, top5_tbl):
                    frame["Weighted Util (%)"] = frame["Weighted Util (%)"].round(2)
                    frame["Unused+Under (%)"] = frame["Unused+Under (%)"].round(2)

                st.markdown('<div class="table-label">Meja Dead Zone (Unused + Under estimated = 100%)</div>', unsafe_allow_html=True)
                if dead_tbl.empty:
                    st.info("Tidak ada meja dead zone pada kombinasi filter saat ini.")
                else:
                    st.dataframe(dead_tbl, hide_index=True, width="stretch", height=38 + 35 * len(dead_tbl) + 4)
                st.markdown('<div class="table-label">Top 5 Meja dengan Utilisasi Tertinggi</div>', unsafe_allow_html=True)
                st.dataframe(top5_tbl, hide_index=True, width="stretch", height=38 + 35 * len(top5_tbl) + 4)

            fase_stats = (
                df_f.groupby("Fase_Waktu", observed=True)
                .agg(kap=("Kapasitas_Meja", "sum"), peng=("Jumlah_Pengunjung", "sum"), unused=("Unused_Capacity", "sum"))
            )
            fase_stats["util"] = np.where(fase_stats["kap"] > 0, fase_stats["peng"] / fase_stats["kap"] * 100, 0)
            pre19_unused = (
                float(fase_stats.loc[fase_stats.index.isin(FASE_ORDER[:2]), "unused"].sum() / kpi["total_unused"] * 100)
                if kpi["total_unused"] > 0
                else 0.0
            )
            if FASE_ORDER[0] in fase_stats.index and FASE_ORDER[3] in fase_stats.index:
                u_siang = fase_stats.loc[FASE_ORDER[0], "util"]
                u_malam = fase_stats.loc[FASE_ORDER[3], "util"]
                insight_c4 = (
                    f"Utilisasi Malam Puncak (<b>{fmt_pct(u_malam)}</b>) mencapai dua kali lipat fase Siang (<b>{fmt_pct(u_siang)}</b>, "
                    f"selisih <b>{fmt_pp(u_malam - u_siang)}</b>) dengan <b>{fmt_pct(pre19_unused)}</b> kursi tak terpakai terjadi sebelum pukul 19:00, "
                    f"disertai keberadaan <b>{fmt_int(kpi['dead_zone_n'])} meja <i>dead zone</i></b> (<b>{fmt_int(kpi['always_empty_n'])} meja kosong 100%</b>). "
                    "Pengelola disarankan menjalankan aktivasi jam sepi pukul <b>12:30–16:00</b> (seperti paket <i>work-from-cafe</i>) "
                    "sekaligus menata ulang fasilitas pada ketujuh meja <i>dead zone</i> tersebut."
                )
            else:
                insight_c4 = (
                    f"Pada cakupan aktif, <i>Weighted Utilization</i> tercatat <b>{fmt_pct(kpi['weighted_util'])}</b> dengan "
                    f"<b>{fmt_pct(pre19_unused)}</b> kursi tak terpakai terjadi sebelum pukul 19:00, disertai keberadaan "
                    f"<b>{fmt_int(kpi['dead_zone_n'])} meja <i>dead zone</i></b> (<b>{fmt_int(kpi['always_empty_n'])} meja kosong 100%</b>). "
                    "Pengelola disarankan menjalankan aktivasi jam sepi pukul <b>12:30–16:00</b> (seperti paket <i>work-from-cafe</i>) "
                    "sekaligus menata ulang fasilitas pada meja <i>dead zone</i> tersebut."
                )
            render_insight(insight_c4, accent="teal")

    st.markdown(
        """
        <div class="footer-strip">
            <b>Transparansi Metodologi & Provenance Data:</b>
            1.193 observasi, 62 meja unik pada 3 coffee shop
            (Cafe 1815 n=527, Kopi Kenangan Km. 7 n=458, Kubiek n=208). Temuan fasilitas stopkontak bersifat asosiasi observasional
            (bukan klaim kausalitas murni).
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
