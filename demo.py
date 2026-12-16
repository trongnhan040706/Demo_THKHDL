import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go

# 1. CẤU HÌNH TRANG & GIAO DIỆN SÁNG DỊU MẮT (SOFT LIGHT THEME)
st.set_page_config(
    page_title="Hệ thống Dự báo Lưu lượng Sông Vu Gia - XGBoost Q(t+3)",
    page_icon="🌊",
    layout="wide"
)

st.markdown("""
<style>
    /* Nền tổng thể xám xanh rất nhạt, chống chói */
    .stApp {
        background-color: #F4F7FA;
        color: #1E293B;
    }
    /* Tiêu đề các khu vực */
    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 1.5rem;
        margin-bottom: 0.25rem;
    }
    .section-desc {
        font-size: 0.95rem;
        color: #475569;
        margin-bottom: 1rem;
    }
    /* Thẻ thông tin (Card) */
    .info-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        margin-bottom: 12px;
    }
    .card-label {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 500;
        margin-bottom: 6px;
    }
    .card-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
    }
    .card-sub {
        font-size: 0.8rem;
        color: #94A3B8;
        margin-top: 4px;
    }
    /* Nút bấm chính */
    div.stButton > button {
        width: 100%;
        background-color: #0284C7;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 25px;
        padding: 0.65rem 1.5rem;
        border: none;
        font-size: 1rem;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background-color: #0369A1;
        color: #FFFFFF;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.25);
    }
</style>
""", unsafe_allow_html=True)

# Đảm bảo đường dẫn tương đối hoạt động chuẩn khi deploy lên cloud
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

@st.cache_data
def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

# Load dữ liệu
df_raw = load_csv(os.path.join(DATA_DIR, "Dữ liệu Vu Gia theo giờ.csv"))
df_pred = load_csv(os.path.join(OUTPUT_DIR, "Kết quả dự báo.csv"))
df_test = load_csv(os.path.join(OUTPUT_DIR, "Dữ liệu kiểm tra.csv"))
df_metrics = load_csv(os.path.join(OUTPUT_DIR, "So sánh mô hình.csv"))

# Tự động dò tên cột thời gian, thực tế, dự báo trong file CSV
def detect_columns(df):
    if df is None:
        return None, None, None
    cols = df.columns.tolist()
    time_col = next((c for c in cols if any(k in c.lower() for k in ['time', 'date', 'thời', 'ngày', 'gio', 'giờ'])), cols[0])
    
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    actual_col = next((c for c in num_cols if any(k in c.lower() for k in ['actual', 'true', 'thực', 'y_test', 'target'])), num_cols[0] if num_cols else None)
    pred_col = next((c for c in num_cols if any(k in c.lower() for k in ['pred', 'xgb', 'dự', 'yhat'])), num_cols[1] if len(num_cols) > 1 else actual_col)
    return time_col, actual_col, pred_col

# ==============================================================================
# KHU VỰC 1 — TỔNG QUAN DỮ LIỆU THỦY ĐIỆN
# ==============================================================================
st.markdown('<div class="section-title">Khu vực 1 — Tổng quan dữ liệu thủy điện</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Hiển thị các thông tin cơ bản để người xem biết hệ thống đang sử dụng dữ liệu nào.</div>', unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    st.markdown("""
    <div class="info-card">
        <div class="card-label">🗄️ Nguồn dữ liệu</div>
        <div class="card-value">Thủy điện năm 2025</div>
    </div>
    <div class="info-card">
        <div class="card-label">🌊 Khu vực nghiên cứu</div>
        <div class="card-value">Sông Vu Gia</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="info-card">
        <div class="card-label">🕒 Tần suất dữ liệu</div>
        <div class="card-value">1 giờ / bản ghi</div>
    </div>
    <div class="info-card">
        <div class="card-label">🧠 Mô hình dự báo</div>
        <div class="card-value">XGBoost – Q(t+3)</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="section-desc">Biểu đồ lưu lượng lịch sử từ các hồ thủy điện theo thời gian phục vụ khám phá dữ liệu (EDA):</div>', unsafe_allow_html=True)

if df_raw is not None:
    raw_time_col = df_raw.columns[0]
    raw_num_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
    
    # Lấy tối đa 3 cột lưu lượng đầu tiên để vẽ giống thiết kế
    plot_cols = raw_num_cols[:3]
    df_eda = df_raw.tail(500) # Hiển thị 500 giờ gần nhất cho mượt khi mở web
    
    fig_eda = go.Figure()
    colors_eda = ['#0284C7', '#0D9488', '#D97706']
    for idx, col in enumerate(plot_cols):
        fig_eda.add_trace(go.Scatter(
            x=df_eda[raw_time_col],
            y=df_eda[col],
            mode='lines',
            name=col,
            line=dict(width=1.8, color=colors_eda[idx % len(colors_eda)])
        ))
    fig_eda.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#1E293B"),
        margin=dict(l=20, r=20, t=30, b=20),
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=True, gridcolor="#E2E8F0", title="Thời gian"),
        yaxis=dict(showgrid=True, gridcolor="#E2E8F0", title="Lưu lượng (m³/s)")
    )
    st.plotly_chart(fig_eda, use_container_width=True)

# ==============================================================================
# KHU VỰC 2 — LỰA CHỌN THỜI ĐIỂM DỰ BÁO
# ==============================================================================
st.markdown('<div class="section-title">Khu vực 2 — Lựa chọn thời điểm dự báo</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Đây là khu vực tương tác chính của người dùng trên tập Testing.</div>', unsafe_allow_html=True)

# Chuẩn bị dữ liệu cho Khu vực 2, 3, 4
source_df = df_pred if df_pred is not None else df_test
if source_df is not None:
    time_col, actual_col, pred_col = detect_columns(source_df)
    source_df = source_df.copy()
    source_df['_dt'] = pd.to_datetime(source_df[time_col], errors='coerce')
    
    # Nếu cột thời gian parse được thì lọc theo Ngày & Giờ, nếu không thì dùng index
    valid_dt = source_df['_dt'].notna().sum() > 0
    
    with st.container():
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("**Thiết lập dự báo**")
        
        col_d, col_h = st.columns(2)
        if valid_dt:
            source_df['_date_str'] = source_df['_dt'].dt.strftime('%d/%m/%Y')
            source_df['_hour_str'] = source_df['_dt'].dt.strftime('%H:%M')
            
            unique_dates = source_df['_date_str'].unique().tolist()
            with col_d:
                sel_date = st.selectbox("Chọn ngày trong tập Testing", unique_dates, index=min(10, len(unique_dates)-1))
            
            avail_hours = source_df[source_df['_date_str'] == sel_date]['_hour_str'].unique().tolist()
            with col_h:
                sel_hour = st.selectbox("Chọn giờ bắt đầu", avail_hours, index=0)
            
            matched_rows = source_df[(source_df['_date_str'] == sel_date) & (source_df['_hour_str'] == sel_hour)]
            target_idx = matched_rows.index[0]
            
            t_start = source_df.loc[target_idx, '_dt']
            t_target = t_start + pd.Timedelta(hours=3)
            t_target_str = t_target.strftime('%d/%m/%Y %H:%M')
        else:
            with col_d:
                target_idx = st.number_input("Chọn chỉ số mẫu (Index) trong tập Testing", min_value=12, max_value=len(source_df)-1, value=24)
            with col_h:
                st.text_input("Mốc thời gian bản ghi", value=str(source_df.loc[target_idx, time_col]), disabled=True)
            t_target_str = f"Bước t + 3 (Index {target_idx})"

        c_info1, c_info2 = st.columns(2)
        c_info1.markdown(f"**Thời điểm dự báo:** `{t_target_str}`")
        c_info2.markdown("**Khoảng dự báo:** `3 giờ`")
        
        run_btn = st.button("Xử lý và dự báo →")
        st.markdown('</div>', unsafe_allow_html=True)

    # Luôn hiển thị kết quả cho lần đầu mở trang hoặc khi bấm nút
    if run_btn or True:
        # Tính toán các giá trị tại t và t+3
        val_q_pred_t3 = float(source_df.loc[target_idx, pred_col])
        val_q_actual_t3 = float(source_df.loc[target_idx, actual_col])
        
        # Q(t) lấy ở 3 bước trước đó (tương ứng thời điểm bắt đầu t)
        idx_t = max(0, target_idx - 3)
        val_q_t = float(source_df.loc[idx_t, actual_col])
        abs_error = abs(val_q_pred_t3 - val_q_actual_t3)

        # ======================================================================
        # KHU VỰC 3 — KẾT QUẢ DỰ BÁO LƯU LƯỢNG SAU 3 GIỜ
        # ======================================================================
        st.markdown('<div class="section-title">Khu vực 3 — Kết quả dự báo lưu lượng sau 3 giờ</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Các chỉ số cập nhật theo ngày và giờ đã lựa chọn (Đơn vị: m³/s).</div>', unsafe_allow_html=True)

        r1, r2 = st.columns(2)
        with r1:
            st.markdown(f"""
            <div class="info-card">
                <div class="card-label">Lưu lượng tại thời điểm bắt đầu — Q(t)</div>
                <div class="card-value" style="color: #0284C7;">{val_q_t:,.2f} m³/s</div>
                <div class="card-sub">Giá trị quan trắc đầu vào tại thời điểm t</div>
            </div>
            <div class="info-card">
                <div class="card-label">Lưu lượng thực tế tại t+3 — Q thực tế</div>
                <div class="card-value" style="color: #16A34A;">{val_q_actual_t3:,.2f} m³/s</div>
                <div class="card-sub">Lấy từ dữ liệu Testing tại {t_target_str}</div>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            st.markdown(f"""
            <div class="info-card">
                <div class="card-label">Lưu lượng dự báo sau 3 giờ — Q(t+3)</div>
                <div class="card-value" style="color: #DC2626;">{val_q_pred_t3:,.2f} m³/s</div>
                <div class="card-sub">Kết quả dự báo từ mô hình XGBoost</div>
            </div>
            <div class="info-card">
                <div class="card-label">Sai số dự báo — |Dự báo − Thực tế|</div>
                <div class="card-value" style="color: #D97706;">{abs_error:,.2f} m³/s</div>
                <div class="card-sub">Sai số tuyệt đối tại bước dự báo t+3</div>
            </div>
            """, unsafe_allow_html=True)

        # ======================================================================
        # KHU VỰC 4 — BIỂU ĐỒ DỰ BÁO SAU 3 GIỜ
        # ======================================================================
        st.markdown('<div class="section-title">Khu vực 4 — Biểu đồ dự báo sau 3 giờ</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Trực quan hóa chuỗi quan trắc quá khứ đến thời điểm t và đối chiếu điểm dự báo với thực tế tại t+3.</div>', unsafe_allow_html=True)

        # Lấy 12 giờ quá khứ tính đến idx_t
        hist_start = max(0, idx_t - 11)
        hist_df = source_df.iloc[hist_start : idx_t + 1]
        
        x_hist = list(range(-len(hist_df) + 1, 1)) # [-11, ..., -1, 0]
        y_hist = hist_df[actual_col].tolist()
        
        fig_fc = go.Figure()

        # Vùng nền tô nhẹ cho khoảng Tương lai 3h (từ x=0 đến x=3.5)
        fig_fc.add_vrect(
            x0=0, x1=3.5,
            fillcolor="#E0F2FE", opacity=0.45,
            layer="below", line_width=0
        )

        # Đường dữ liệu quá khứ
        fig_fc.add_trace(go.Scatter(
            x=x_hist,
            y=y_hist,
            mode='lines+markers',
            name='Quá khứ',
            line=dict(color='#0284C7', width=3),
            marker=dict(size=6, color='#0284C7')
        ))

        # Điểm mốc hiện tại t (x=0)
        fig_fc.add_trace(go.Scatter(
            x=[0],
            y=[y_hist[-1]],
            mode='markers',
            name='Thời điểm bắt đầu (t)',
            marker=dict(size=11, color='#0284C7', line=dict(width=2, color='#FFFFFF'))
        ))

        # Đường nối nét mờ từ t đến dự báo t+3
        fig_fc.add_trace(go.Scatter(
            x=[0, 3],
            y=[y_hist[-1], val_q_pred_t3],
            mode='lines',
            showlegend=False,
            line=dict(color='#DC2626', width=1.5, dash='dot')
        ))

        # Điểm Dự báo t+3 (Màu đỏ)
        fig_fc.add_trace(go.Scatter(
            x=[3],
            y=[val_q_pred_t3],
            mode='markers',
            name='Dự báo t+3',
            marker=dict(size=14, color='#DC2626', line=dict(width=2.5, color='#FFFFFF'))
        ))

        # Điểm Thực tế t+3 (Màu xanh lá)
        fig_fc.add_trace(go.Scatter(
            x=[3],
            y=[val_q_actual_t3],
            mode='markers',
            name='Thực tế t+3',
            marker=dict(size=14, color='#16A34A', line=dict(width=2.5, color='#FFFFFF'))
        ))

        # Vạch đứng phân chia t và t+3
        fig_fc.add_vline(x=0, line_width=2, line_dash="dash", line_color="#0284C7")
        fig_fc.add_vline(x=3, line_width=1.5, line_dash="dash", line_color="#94A3B8")

        # Chú thích vùng trên biểu đồ
        y_max = max(max(y_hist), val_q_pred_t3, val_q_actual_t3) * 1.12
        fig_fc.add_annotation(x=-5, y=y_max, text="<b>Dữ liệu quá khứ</b>", showarrow=False, font=dict(size=14, color="#334155"))
        fig_fc.add_annotation(x=1.75, y=y_max, text="<b>Tương lai 3h</b>", showarrow=False, font=dict(size=14, color="#0369A1"))

        fig_fc.update_layout(
            title=dict(text="Minh họa kết quả dự báo Q(t+3)", font=dict(size=16, color="#0F172A")),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            font=dict(color="#1E293B"),
            height=420,
            margin=dict(l=30, r=30, t=60, b=40),
            xaxis=dict(
                title="Thời gian (giờ)",
                tickvals=[-9, -6, -3, 0, 3],
                ticktext=["t-9", "t-6", "t-3", "t", "t+3"],
                showgrid=True,
                gridcolor="#E2E8F0",
                range=[-11.5, 3.6]
            ),
            yaxis=dict(
                title="Lưu lượng (m³/s)",
                showgrid=True,
                gridcolor="#E2E8F0"
            ),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0)
        )
        st.plotly_chart(fig_fc, use_container_width=True)

# ==============================================================================
# KHU VỰC 5 — ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH
# ==============================================================================
st.markdown('<div class="section-title">Khu vực 5 — Đánh giá chất lượng mô hình</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Khu vực phục vụ thuyết trình và đánh giá học máy trên toàn bộ tập Testing.</div>', unsafe_allow_html=True)

# Đọc chỉ số từ file So sánh mô hình.csv (nếu có)
mae_val, rmse_val, r2_val = "22.813,74", "40.196,89", "-0,0224"
if df_metrics is not None and len(df_metrics) > 0:
    # Ưu tiên lấy dòng chứa XGBoost hoặc dòng cuối cùng
    xgb_rows = df_metrics[df_metrics.astype(str).apply(lambda r: r.str.contains('xgb', case=False).any(), axis=1)]
    row = xgb_rows.iloc[-1] if len(xgb_rows) > 0 else df_metrics.iloc[-1]
    
    for col in df_metrics.columns:
        cl = col.lower()
        if 'mae' in cl:
            mae_val = f"{float(row[col]):,.2f}"
        elif 'rmse' in cl:
            rmse_val = f"{float(row[col]):,.2f}"
        elif 'r2' in cl or 'r²' in cl or 'r_2' in cl or 'bình' in cl:
            r2_val = f"{float(row[col]):.4f}"

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(f"""
    <div class="info-card">
        <div class="card-label">MAE</div>
        <div class="card-value">{mae_val}</div>
    </div>
    """, unsafe_allow_html=True)
with m2:
    st.markdown(f"""
    <div class="info-card">
        <div class="card-label">RMSE</div>
        <div class="card-value">{rmse_val}</div>
    </div>
    """, unsafe_allow_html=True)
with m3:
    r2_color = "#DC2626" if str(r2_val).startswith("-") else "#16A34A"
    st.markdown(f"""
    <div class="info-card">
        <div class="card-label">R²</div>
        <div class="card-value" style="color: {r2_color};">{r2_val}</div>
    </div>
    """, unsafe_allow_html=True)

st.caption("Các chỉ số XGBoost từ lần đánh giá trên toàn bộ tập Testing, không phải kết quả của riêng thời điểm demo đang chọn.")
