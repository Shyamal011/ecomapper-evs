import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ExifTags
import streamlit as st

st.set_page_config(page_title="Project EcoMapper", layout="wide")
st.title("Project EcoMapper: Invasive Flora Mapping & Spatial Ingestion Engine")
st.caption("Local-First GIS & Computer Vision Pipeline (BCS508 EVS Prototype)")

DB_PATH = "ecomapper.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sightings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            landmark TEXT,
            species TEXT,
            latitude REAL,
            longitude REAL,
            density TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    existing_cols = [row[1] for row in cursor.execute("PRAGMA table_info(sightings)").fetchall()]
    if "landmark" not in existing_cols:
        cursor.execute("ALTER TABLE sightings ADD COLUMN landmark TEXT DEFAULT 'Legacy Entry'")

    if cursor.execute("SELECT COUNT(*) FROM sightings").fetchone()[0] == 0:
        seed_data = [
            ("Turahalli Forest Buffer North", "Lantana camara", 12.8835, 77.5268, "dominant"),
            ("Turahalli Forest Edge South", "Lantana camara", 12.8782, 77.5290, "dominant"),
            ("Banashankari 6th Stage Block 4", "Parthenium hysterophorus", 12.8795, 77.5385, "dense"),
            ("Banashankari 6th Stage Park Zone", "Parthenium hysterophorus", 12.8740, 77.5430, "dominant"),
            ("Kodipalya Vacant Layout", "Chromolaena odorata", 12.8715, 77.5355, "dense"),
            ("Anjanapura 9th Block Scrubland", "Lantana camara", 12.8645, 77.5612, "dense"),
            ("Doddakallasandra Lake Inlet", "Water Hyacinth", 12.8812, 77.5615, "dominant"),
            ("Doddakallasandra Lake South Bank", "Water Hyacinth", 12.8805, 77.5624, "dense"),
            ("Subramanyapura Lake West", "Water Hyacinth", 12.8962, 77.5428, "dense"),
            ("Kanakapura Road Service Lane", "Parthenium hysterophorus", 12.8768, 77.5510, "sparse"),
        ]
        cursor.executemany(
            "INSERT INTO sightings (landmark, species, latitude, longitude, density) VALUES (?, ?, ?, ?, ?)",
            seed_data
        )
    conn.commit()
    conn.close()


def extract_gps(img, fallback_lat=12.8792, fallback_lon=77.5290):
    try:
        exif = img._getexif()
        if not exif:
            return fallback_lat, fallback_lon, "Fallback (No EXIF)"
        gps_info = {}
        for tag_id, val in exif.items():
            if ExifTags.TAGS.get(tag_id) == "GPSInfo":
                for sub_id in val:
                    gps_info[ExifTags.GPSTAGS.get(sub_id, sub_id)] = val[sub_id]
        if "GPSLatitude" in gps_info and "GPSLongitude" in gps_info:
            def to_deg(dms, ref):
                d = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
                return round(-d if ref in ["S", "W"] else d, 6)
            return (
                to_deg(gps_info["GPSLatitude"], gps_info.get("GPSLatitudeRef", "N")),
                to_deg(gps_info["GPSLongitude"], gps_info.get("GPSLongitudeRef", "E")),
                "EXIF GPS Verified"
            )
    except Exception:
        pass
    return fallback_lat, fallback_lon, "Fallback Coordinates"


init_db()

st.subheader("1. Field / Drone Capture Ingestion & Spectral Analysis")
col_up, col_meta = st.columns([2, 1])

with col_up:
    uploaded_file = st.file_uploader(
        "Upload a real field, leaf, or drone photo (.jpg / .png)",
        type=["jpg", "jpeg", "png"]
    )

with col_meta:
    landmark_input = st.text_input("Landmark / Zone Name", value="Turahalli Buffer Scrubland")
    sky_cutoff = st.slider("Sky / Horizon Cutoff (% from top)", 0, 50, 25)

if uploaded_file is not None:
    raw_img = Image.open(uploaded_file).convert("RGB")
    lat, lon, gps_src = extract_gps(raw_img)

    img_resized = raw_img.resize((640, 420))
    arr = np.array(img_resized, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    h, w, _ = arr.shape
    start_y = int(h * (sky_cutoff / 100.0))
    r_g, g_g, b_g = r[start_y:, :], g[start_y:, :], b[start_y:, :]

    flower_mask = np.zeros((h, w), dtype=bool)
    warm_flower = (r_g > 155) & (g_g > 105) & (r_g > b_g + 35) & ((r_g - g_g) < 120)
    pale_flower = (r_g > 185) & (g_g > 185) & (b_g > 175)
    flower_g = warm_flower | pale_flower
    flower_mask[start_y:, :] = flower_g

    foliage_mask = np.zeros((h, w), dtype=bool)
    foliage_g = (g_g > r_g - 5) & (g_g > b_g + 10) & (g_g > 45) & (~flower_g)
    foliage_mask[start_y:, :] = foliage_g

    gnd_px = max(1, (h - start_y) * w)
    flower_pct = (flower_g.sum() / gnd_px) * 100
    foliage_pct = (foliage_g.sum() / gnd_px) * 100
    total_cover = min(100.0, flower_pct + foliage_pct)

    if (warm_flower.sum() / gnd_px) * 100 > 1.5:
        species = "Lantana camara"
    elif (pale_flower.sum() / gnd_px) * 100 > 1.5:
        species = "Parthenium hysterophorus"
    else:
        species = "Invasive Vegetation Canopy"

    density = "dominant" if total_cover >= 60 else ("dense" if total_cover >= 30 else "sparse")

    overlay = arr.copy()
    overlay[foliage_mask] = [40, 220, 80]
    overlay[flower_mask] = [255, 50, 50]

    c1, c2 = st.columns(2)
    with c1:
        st.image(
            img_resized,
            caption=f"Input: {uploaded_file.name} ({lat}, {lon} — {gps_src})",
            use_container_width=True
        )
    with c2:
        st.image(
            overlay.astype(np.uint8),
            caption=f"CV Mask: {species} | {density.upper()} ({total_cover:.1f}% cover | {foliage_pct:.1f}% foliage, {flower_pct:.1f}% floral)",
            use_container_width=True
        )

    if st.button("Log Sighting to Local SQLite Ledger"):
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO sightings (landmark, species, latitude, longitude, density) VALUES (?, ?, ?, ?, ?)",
            (f"[CV] {landmark_input}", species, lat, lon, density)
        )
        conn.commit()
        conn.close()
        st.success(f"Logged {species} ({density}) at {landmark_input} into ecomapper.db!")
        st.rerun()

st.divider()
st.subheader("2. Regional Outbreak Spatial Ledger & Risk Map")

conn = sqlite3.connect(DB_PATH)
df = pd.read_sql("SELECT * FROM sightings ORDER BY id DESC", conn)
conn.close()

m1, m2, m3 = st.columns(3)
m1.metric("Total Logged Sightings", len(df))
m2.metric("Dominant Outbreak Zones", int((df["density"] == "dominant").sum()))
m3.metric("Tracked Invasive Species", df["species"].nunique())

left_tbl, right_map = st.columns([1.15, 1])
with left_tbl:
    st.dataframe(
        df[["id", "landmark", "species", "latitude", "longitude", "density"]],
        use_container_width=True,
        hide_index=True
    )

with right_map:
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {
        "Lantana camara": "#d95f02",
        "Parthenium hysterophorus": "#7570b3",
        "Water Hyacinth": "#1b9e77",
        "Chromolaena odorata": "#e7298a",
    }
    sizes = {"sparse": 90, "dense": 200, "dominant": 360}
    for sp, grp in df.groupby("species"):
        ax.scatter(
            grp["longitude"], grp["latitude"],
            c=colors.get(sp, "#2b8cbe"),
            s=grp["density"].map(sizes).fillna(150),
            alpha=0.85, edgecolors="black", label=sp
        )
    for _, row in df.drop_duplicates(subset=["landmark"]).head(6).iterrows():
        ax.annotate(
            row["landmark"].replace("[CV] ", ""),
            (row["longitude"], row["latitude"]),
            textcoords="offset points", xytext=(5, 4), fontsize=7, alpha=0.8
        )
    ax.set_title("South Bengaluru Invasive Outbreak Risk Map")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8, loc="lower right")
    st.pyplot(fig)