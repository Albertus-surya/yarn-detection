import streamlit as st
import cv2
import numpy as np
import pandas as pd
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration, WebRtcMode
import av
import os
import time
from datetime import datetime, date

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Yarn Data Collector", 
    page_icon="🧶", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- KONFIGURASI FILE ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SNAPSHOT_DIR = os.path.join(DATA_DIR, "snapshots")
DATASET_FILE = os.path.join(DATA_DIR, "yarn_dataset_extended.csv")
COLUMNS = ["L", "a", "b", "std_L", "std_a", "std_b", "Label", "timestamp"]

if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)
if not os.path.exists(SNAPSHOT_DIR): os.makedirs(SNAPSHOT_DIR)

# Init / Migrasi Dataset
if not os.path.exists(DATASET_FILE):
    pd.DataFrame(columns=COLUMNS).to_csv(DATASET_FILE, index=False)
else:
    df_check = pd.read_csv(DATASET_FILE, nrows=0)
    if "timestamp" not in df_check.columns:
        df_mig = pd.read_csv(DATASET_FILE)
        df_mig["timestamp"] = ""
        df_mig.to_csv(DATASET_FILE, index=False)

# --- FUNGSI HELPER ---
def load_dataset():
    if os.path.exists(DATASET_FILE):
        df = pd.read_csv(DATASET_FILE)
        if "timestamp" not in df.columns:
            df["timestamp"] = ""
        df["timestamp"] = df["timestamp"].fillna("").astype(str)
        return df
    return pd.DataFrame(columns=COLUMNS)

def save_dataset(df):
    df.to_csv(DATASET_FILE, index=False)

def append_new_data(data_list):
    if not data_list:
        return 0
    new_df = pd.DataFrame(data_list)
    new_df = new_df.reindex(columns=COLUMNS)
    new_df.to_csv(DATASET_FILE, mode='a', header=False, index=False)
    return len(new_df)

def preprocess_image(img):
    img_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    avg_a = np.average(img_lab[:, :, 1])
    avg_b = np.average(img_lab[:, :, 2])
    img_lab[:, :, 1] = img_lab[:, :, 1] - ((avg_a - 128) * (img_lab[:, :, 0] / 255.0) * 1.1)
    img_lab[:, :, 2] = img_lab[:, :, 2] - ((avg_b - 128) * (img_lab[:, :, 0] / 255.0) * 1.1)
    img_bgr = cv2.cvtColor(img_lab, cv2.COLOR_LAB2BGR)
    
    img_float = img_bgr.astype(np.float32)
    avg_b_val, avg_g, avg_r = np.mean(img_float, axis=(0, 1))
    avg_gray = (avg_b_val + avg_g + avg_r) / 3
    if avg_b_val == 0: avg_b_val = 1
    if avg_g == 0: avg_g = 1
    if avg_r == 0: avg_r = 1
    img_float[:, :, 0] = np.clip(img_float[:, :, 0] * (avg_gray / avg_b_val), 0, 255)
    img_float[:, :, 1] = np.clip(img_float[:, :, 1] * (avg_gray / avg_g), 0, 255)
    img_float[:, :, 2] = np.clip(img_float[:, :, 2] * (avg_gray / avg_r), 0, 255)
    
    return img_float.astype(np.uint8)

def extract_features_from_image(img):
    img_processed = preprocess_image(img)
    lab_img = cv2.cvtColor(img_processed, cv2.COLOR_BGR2Lab)
    mean, std_dev = cv2.meanStdDev(lab_img)
    
    L, a, b = mean[0][0], mean[1][0], mean[2][0]
    sL, sa, sb = std_dev[0][0], std_dev[1][0], std_dev[2][0]
    
    return {
        "L": L, "a": a, "b": b,
        "std_L": sL, "std_a": sa, "std_b": sb
    }, img_processed

# --- VIDEO PROCESSOR ---
class DataCollectorProcessor(VideoProcessorBase):
    def __init__(self):
        self.recording = False
        self.current_label = ""
        self.collected_data = [] 
        self.last_img = None
        self.last_record_time = 0
        self.data_limit = 150
        self.limit_reached = False

    def set_recording(self, status, label, limit=150):
        self.recording = status
        self.current_label = label
        self.data_limit = limit
        self.limit_reached = False
        if status:
            self.collected_data = []

    def get_data(self):
        return list(self.collected_data), self.last_img

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img_processed = preprocess_image(img)
        self.last_img = img.copy()
        
        h, w, _ = img_processed.shape
        cx, cy = w // 2, h // 2
        roi_size = 50
        x1, y1, x2, y2 = cx - roi_size, cy - roi_size, cx + roi_size, cy + roi_size
        
        color_box = (0, 0, 255) if self.recording else (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color_box, 2)
        
        roi = img_processed[y1:y2, x1:x2]
        if roi.size > 0:
            lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab)
            mean, std_dev = cv2.meanStdDev(lab_roi)
            
            L, a, b = mean[0][0], mean[1][0], mean[2][0]
            sL, sa, sb = std_dev[0][0], std_dev[1][0], std_dev[2][0]
            
            if self.recording and self.current_label:
                if time.time() - self.last_record_time > 0.1:
                    self.collected_data.append({
                        "L": L, "a": a, "b": b,
                        "std_L": sL, "std_a": sa, "std_b": sb,
                        "Label": self.current_label,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    self.last_record_time = time.time()
                    
                    if len(self.collected_data) >= self.data_limit:
                        self.recording = False
                        self.limit_reached = True
                
                count = len(self.collected_data)
                cv2.putText(img, f"REC: {count}/{self.data_limit}", (50, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                cv2.putText(img, f"Std: {sL:.1f}, {sa:.1f}, {sb:.1f}", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# ============================================================
# SESSION STATE
# ============================================================
if "rec" not in st.session_state: st.session_state.rec = False
if "page_num" not in st.session_state: st.session_state.page_num = 0
if "pending_data" not in st.session_state: st.session_state.pending_data = []
if "saved_today" not in st.session_state: st.session_state.saved_today = 0
if "confirm_del_label" not in st.session_state: st.session_state.confirm_del_label = None

# ============================================================
# MAIN UI
# ============================================================
st.title("🧶 Yarn Data Collector")

tab_record, tab_manage = st.tabs(["📸 Perekaman Data", "🗂️ Manajemen Database"])

# ============================================================
# TAB 1 — PEREKAMAN
# ============================================================
with tab_record:
    # --- PILIH SUMBER ---
    input_source = st.radio("Sumber Data:", ["Kamera Langsung 📹", "Upload File Gambar 📂"], horizontal=True)
    st.divider()

    col_view, col_ctrl = st.columns([2, 1])

    # === MODE KAMERA ===
    if input_source == "Kamera Langsung 📹":
        with col_view:
            st.markdown("##### Viewfinder")
            ctx = webrtc_streamer(
                key="collector-v2", 
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
                video_processor_factory=DataCollectorProcessor,
                media_stream_constraints={"video": True, "audio": False}, 
                async_processing=True
            )
        
        with col_ctrl:
            st.markdown("##### Kontrol Rekam")
            with st.container(border=True):
                label_input = st.text_input("🏷️ Label Benang", placeholder="Contoh: Merah_A", key="lbl_cam")
                # Limit statis 150
                data_limit = 110
                st.caption(f"🎯 Target Limit: **{data_limit}** data (Otomatis Stop)")
                st.divider()

                if ctx.video_processor:
                    if st.session_state.rec and ctx.video_processor.limit_reached:
                        st.session_state.rec = False
                        data, _ = ctx.video_processor.get_data()
                        if data:
                            st.session_state.pending_data.extend(data)
                        st.rerun()

                    if not st.session_state.rec:
                        if st.button("▶️ Mulai Rekam", type="primary", use_container_width=True):
                            if label_input:
                                st.session_state.rec = True
                                ctx.video_processor.set_recording(True, label_input, limit=data_limit)
                                st.rerun()
                            else:
                                st.warning("⚠️ Masukkan label dulu!")
                    else:
                        st.info(f"🔴 Merekam... ({data_limit} data)")
                        if st.button("⏹️ Stop Rekam", type="secondary", use_container_width=True):
                            st.session_state.rec = False
                            ctx.video_processor.set_recording(False, "")
                            data, _ = ctx.video_processor.get_data()
                            if data:
                                st.session_state.pending_data.extend(data)
                            st.rerun()

    # === MODE UPLOAD FILE ===
    else:
        with col_view:
            st.markdown("##### Upload Gambar")
            uploaded_file = st.file_uploader("Pilih gambar (JPG/PNG)", type=["jpg", "jpeg", "png"])
            
            if uploaded_file:
                # Baca file sebagai opencv image
                file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
                img = cv2.imdecode(file_bytes, 1)
                
                # Ekstrak Fitur
                feats, img_processed = extract_features_from_image(img)
                
                # Tampilkan
                st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Gambar Asli", width=300)
                st.caption("✅ Fitur berhasil diekstrak dari gambar ini.")
        
        with col_ctrl:
            st.markdown("##### Hasil Ekstraksi")
            if uploaded_file and 'feats' in locals():
                with st.container(border=True):
                    # Hanya info singkat
                    st.success("Fitur L,a,b berhasil diambil.")
                    
                    st.divider()
                    label_upload = st.text_input("🏷️ Label Benang", placeholder="Ketik Label...", key="lbl_upl")
                    
                    if st.button("➕ Tambahkan ke Staging", type="primary", use_container_width=True):
                        if label_upload:
                            new_entry = feats.copy()
                            new_entry["Label"] = label_upload
                            new_entry["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            
                            st.session_state.pending_data.append(new_entry)
                            st.success("✅ Masuk ke tabel staging!")
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.warning("⚠️ Masukkan label dulu!")
            else:
                st.info("Upload gambar di sebelah kiri.")

    # --- Sesi Info ---
    if input_source == "Kamera Langsung 📹" or uploaded_file:
        with col_ctrl:
             with st.container(border=True):
                st.markdown("##### 📊 Sesi Hari Ini")
                c1, c2 = st.columns(2)
                c1.metric("Tersimpan", st.session_state.saved_today)
                c2.metric("Menunggu", len(st.session_state.pending_data))

    # =========================================================
    # STAGING TABLE
    # =========================================================
    st.markdown("---")
    
    pending_count = len(st.session_state.pending_data)
    
    if pending_count > 0:
        st.subheader(f"📋 Data Baru — Menunggu Disimpan ({pending_count} baris)")
        
        pending_df = pd.DataFrame(st.session_state.pending_data)
        pending_df = pending_df.reindex(columns=COLUMNS)
        
        # Sembunyikan kolom fitur di staging juga
        edited_pending = st.data_editor(
            pending_df,
            column_config={
                "timestamp": None, # Hilangkan timestamp di staging juga sesuai request
                "Label": st.column_config.TextColumn("Label", required=True),
                # Sembunyikan kolom teknis
                "L": None, "a": None, "b": None, 
                "std_L": None, "std_a": None, "std_b": None
            },
            hide_index=True,
            use_container_width=True,
            num_rows="dynamic",
            key="pending_editor"
        )
        
        col_save, col_discard = st.columns(2)
        with col_save:
            if st.button("💾 Simpan ke Dataset", type="primary", use_container_width=True):
                save_count = append_new_data(edited_pending.to_dict("records"))
                st.session_state.saved_today += save_count
                st.session_state.pending_data = []
                st.success(f"✅ {save_count} data disimpan ke CSV!")
                st.rerun()
        
        with col_discard:
            if st.button("🗑️ Buang Semua", type="secondary", use_container_width=True):
                st.session_state.pending_data = []
                st.rerun()

# ============================================================
# TAB 2 — MANAJEMEN DATABASE
# ============================================================
with tab_manage:
    df = load_dataset()

    # --- HITUNG METRIK ---
    today_str = date.today().strftime("%Y-%m-%d")
    
    total_labels_db = df["Label"].nunique() if len(df) > 0 else 0
    df_today = df[df["timestamp"].str.startswith(today_str)] if len(df) > 0 else pd.DataFrame()
    count_today = len(df_today)
    labels_today_count = df_today["Label"].nunique() if len(df_today) > 0 else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Data Masuk Hari Ini", count_today)
    m2.metric("Label Diinput Hari Ini", labels_today_count)
    m3.metric("Total Label Unik (DB)", total_labels_db)
    
    st.divider()

    if len(df) == 0:
        st.info("Dataset masih kosong.")
        st.stop()
    
    # -------------------------------------------------------------
    # TABEL KATALOG LABEL (Tanpa Rincian Per Baris)
    # -------------------------------------------------------------
    st.subheader("📚 Katalog Label")
    
    # Kelompokkan per Label
    catalog = df.groupby("Label").size().reset_index(name="Jumlah Data")
    
    # FILTER SELECTBOX
    label_options = ["Semua"] + sorted(catalog["Label"].astype(str).tolist())
    selected_filter = st.selectbox("🔍 Filter Label:", label_options)
    
    if selected_filter != "Semua":
        catalog_view = catalog[catalog["Label"].astype(str) == selected_filter]
    else:
        catalog_view = catalog
    
    # Tampilkan Tabel
    st.dataframe(
        catalog_view,
        width=None, # Biarkan auto-width
        column_config={
            "Label": st.column_config.TextColumn("Label Benang"),
            "Jumlah Data": st.column_config.NumberColumn("Jumlah Sampel", format="%d")
        },
        hide_index=True,
        use_container_width=True
    )

    # -------------------------------------------------------------
    # HAPUS PER LABEL
    # -------------------------------------------------------------
    st.markdown("---")
    st.subheader("🗑️ Hapus Data")
    
    label_del_options = sorted(catalog["Label"].astype(str).tolist())
    
    if label_del_options:
        cols_del1, cols_del2 = st.columns([1, 2])
        with cols_del1:
            label_to_del = st.selectbox("Pilih label yang mau dihapus:", label_del_options, key="del_select")
        
        with cols_del2:
            # Ambil jumlah data dari dataframe catalog tadi
            count_label = catalog[catalog["Label"].astype(str) == label_to_del]["Jumlah Data"].values[0]
            st.write("") # Spacer
            st.write("") 
            if st.button(f"🗑️ Hapus '{label_to_del}' ({count_label} data)", type="primary"):
                 st.session_state.confirm_del_label = label_to_del
        
        if st.session_state.confirm_del_label == label_to_del:
            st.warning(f"⚠️ Yakin hapus label '{label_to_del}'? Data tidak bisa kembali (Permanen).")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("✅ Ya, Hapus", key="confirm_del_yes"):
                    df = df[df["Label"].astype(str) != label_to_del].reset_index(drop=True)
                    save_dataset(df)
                    st.session_state.confirm_del_label = None
                    st.success("Terhapus!")
                    st.rerun()
            with c2:
                if st.button("❌ Batal", key="confirm_del_no"):
                    st.session_state.confirm_del_label = None
                    st.rerun()
    else:
        st.info("Tidak ada label untuk dihapus.")