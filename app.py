import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
from tensorflow.keras.models import load_model
import pandas as pd
import os

st.set_page_config(
    page_title="ParkSense AI",
    page_icon="🅿️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #020617, #07111f, #02040a);
    color: white;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    padding: 2rem;
    max-width: 1300px;
}

.hero-card {
    background: linear-gradient(135deg, #0f172a, #020617);
    border: 1px solid rgba(0,212,255,0.35);
    border-radius: 32px;
    padding: 55px 35px;
    text-align: center;
    margin-bottom: 30px;
    box-shadow: 0 0 60px rgba(0,212,255,0.15);
}

.hero-badge {
    display: inline-block;
    padding: 10px 22px;
    border-radius: 999px;
    background: rgba(0,212,255,0.10);
    border: 1px solid rgba(0,212,255,0.35);
    color: #00d4ff;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 4rem;
    font-weight: 900;
    color: #00d4ff;
    margin: 0;
}

.hero-subtitle {
    color: #94a3b8;
    font-size: 1.3rem;
    margin-top: 15px;
}

.card {
    background: rgba(8,14,26,0.90);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 24px;
    padding: 25px;
    margin-bottom: 24px;
}

.card-title {
    font-size: 1.3rem;
    font-weight: 800;
    margin-bottom: 8px;
}

.card-desc {
    color: #94a3b8;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #00d4ff, #a3e635);
    color: #020617;
    border: none;
    border-radius: 16px;
    padding: 15px;
    font-weight: 900;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin: 25px 0;
}

.metric-card {
    background: #0f172a;
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 20px;
    padding: 25px;
    text-align: center;
}

.metric-value {
    font-size: 2.5rem;
    font-weight: 900;
    color: #00d4ff;
}

.metric-label {
    color: #94a3b8;
    font-size: 0.85rem;
    text-transform: uppercase;
}

.status-green {
    background: rgba(163,230,53,0.12);
    border: 1px solid rgba(163,230,53,0.35);
    color: #a3e635;
    padding: 18px;
    border-radius: 18px;
    font-weight: 800;
}

.status-yellow {
    background: rgba(251,191,36,0.12);
    border: 1px solid rgba(251,191,36,0.35);
    color: #fbbf24;
    padding: 18px;
    border-radius: 18px;
    font-weight: 800;
}

.status-red {
    background: rgba(255,107,107,0.12);
    border: 1px solid rgba(255,107,107,0.35);
    color: #ff6b6b;
    padding: 18px;
    border-radius: 18px;
    font-weight: 800;
}

[data-testid="stImage"] img {
    border-radius: 20px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-card">
    <div class="hero-badge">AI PARKING VISION SYSTEM</div>
    <h1 class="hero-title">🅿 ParkSense AI</h1>
    <p class="hero-subtitle">Sistem deteksi slot parkir</p>
</div>
""", unsafe_allow_html=True)

MODEL_PATH = "parking_model.h5"

@st.cache_resource
def load_parking_model():
    if not os.path.exists(MODEL_PATH):
        st.error("File parking_model.h5 tidak ditemukan. Letakkan satu folder dengan app.py.")
        st.stop()
    return load_model(MODEL_PATH)

model = load_parking_model()
IMG_SIZE = (224, 224)

def predict_parking(img):
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)

    pred = model.predict(arr, verbose=0)[0][0]

    if pred > 0.5:
        return "Terisi", pred * 100, 1
    else:
        return "Kosong", (1 - pred) * 100, 0

def estimate_grid(width, height):
    target_slot_size = 180

    estimated_cols = max(1, round(width / target_slot_size))
    estimated_rows = max(1, round(height / target_slot_size))

    estimated_cols = min(estimated_cols, 20)
    estimated_rows = min(estimated_rows, 20)

    return estimated_rows, estimated_cols

def create_slots(width, height, rows, cols):
    slot_w = width / cols
    slot_h = height / rows

    slots = []

    for r in range(rows):
        for c in range(cols):
            x1 = int(c * slot_w)
            y1 = int(r * slot_h)
            x2 = int((c + 1) * slot_w)
            y2 = int((r + 1) * slot_h)

            slots.append({
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "slot_id": r * cols + c + 1,
                "row": r + 1,
                "col": c + 1
            })

    return slots

def draw_overlay(image, slots, predictions):
    overlay = image.copy().convert("RGBA")

    for slot, result in zip(slots, predictions):
        status, conf, cls_idx = result
        x, y, w, h = slot["bbox"]

        x1, y1 = int(x), int(y)
        x2, y2 = int(x + w), int(y + h)

        color = (163, 230, 53) if cls_idx == 0 else (255, 107, 107)

        layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)

        draw.rectangle(
            [x1, y1, x2, y2],
            fill=(*color, 35),
            outline=(*color, 230),
            width=4
        )

        overlay = Image.alpha_composite(overlay, layer)
        draw2 = ImageDraw.Draw(overlay)

        label = f"{status} {conf:.0f}%"

        draw2.rectangle(
            [x1, y1, x1 + 150, y1 + 28],
            fill=(*color, 230)
        )

        draw2.text(
            (x1 + 8, y1 + 5),
            label,
            fill=(5, 5, 5)
        )

    return overlay.convert("RGB")

def run_detection(image, rows, cols):
    W, H = image.size
    slots = create_slots(W, H, rows, cols)
    predictions = []

    for slot in slots:
        x, y, w, h = slot["bbox"]
        crop = image.crop((x, y, x + w, y + h))
        result = predict_parking(crop)
        predictions.append(result)

    result_img = draw_overlay(image, slots, predictions)

    return result_img, slots, predictions

st.markdown("""
<div class="card">
    <div class="card-title">Upload Gambar Area Parkir</div>
    <div class="card-desc">
        Upload gambar area parkir. Sistem akan otomatis menyesuaikan grid berdasarkan ukuran foto.
        Jika grid kurang pas, ubah jumlah baris dan kolom menggunakan slider.
    </div>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Pilih gambar parkir",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    W, H = image.size

    default_rows, default_cols = estimate_grid(W, H)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.image(image, caption=f"Gambar input: {uploaded_file.name} | Ukuran: {W} x {H}px", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <div class="card-title">Pengaturan Grid Otomatis</div>
        <div class="card-desc">
            Nilai awal baris dan kolom dibuat otomatis dari ukuran foto. Geser slider jika posisi grid belum sesuai.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        n_rows = st.slider(
            "Jumlah Baris",
            min_value=1,
            max_value=20,
            value=default_rows
        )

    with col2:
        n_cols = st.slider(
            "Jumlah Kolom",
            min_value=1,
            max_value=20,
            value=default_cols
        )

    total_slots = n_rows * n_cols

    st.info(f"Ukuran foto: {W} x {H}px | Grid saat ini: {n_rows} baris x {n_cols} kolom | Total slot: {total_slots}")

    with st.spinner("Menganalisis slot parkir secara otomatis..."):
        result_img, slots, predictions = run_detection(image, n_rows, n_cols)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Hasil Deteksi Otomatis")
    st.image(result_img, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    kosong = sum(1 for status, _, _ in predictions if status == "Kosong")
    terisi = sum(1 for status, _, _ in predictions if status == "Terisi")
    persen = (kosong / total_slots) * 100

    st.markdown(f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-value">{total_slots}</div>
            <div class="metric-label">Total Slot</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{kosong}</div>
            <div class="metric-label">Slot Kosong</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{terisi}</div>
            <div class="metric-label">Slot Terisi</div>
        </div>
        <div class="metric-card">
            <div class="metric-value">{persen:.1f}%</div>
            <div class="metric-label">Ketersediaan</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if persen > 50:
        st.markdown(
            f'<div class="status-green">Parkiran masih longgar — {persen:.1f}% slot tersedia.</div>',
            unsafe_allow_html=True
        )
    elif persen > 20:
        st.markdown(
            f'<div class="status-yellow">Parkiran mulai penuh — hanya {persen:.1f}% slot tersedia.</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="status-red">Parkiran hampir penuh — hanya {persen:.1f}% slot tersedia.</div>',
            unsafe_allow_html=True
        )

    rows = []
    for slot, result in zip(slots, predictions):
        status, conf, cls_idx = result

        rows.append({
            "No. Slot": slot["slot_id"],
            "Baris": slot["row"],
            "Kolom": slot["col"],
            "Status": "🟢 Kosong" if status == "Kosong" else "🔴 Terisi",
            "Confidence": f"{conf:.2f}%"
        })

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Detail Per Slot")
    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("""
<hr>
<center style="color:#94a3b8;">
ParkSense AI · Sistem Deteksi Slot Parkir · Streamlit + TensorFlow
</center>
""", unsafe_allow_html=True)