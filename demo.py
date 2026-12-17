import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go

# 1. CẤU HÌNH TRANG & GIAO DIỆN DỄ NHÌN TRÊN MỌI CHẾ ĐỘ
st.set_page_config(
    page_title="Hệ thống Dự báo Lưu lượng Sông Vu Gia - XGBoost Q(t+3)",
    page_icon="🌊",
    layout="wide"
)

st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FA;
        color: #0F172A;
    }
    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 1.5rem;
        margin-bottom: 0.25rem;
    }
    .section-desc {
        font-size: 0.95rem;
        color: #334155;
        margin-bottom: 1rem;
    }
    .info-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        margin-bottom: 12px;
    }
    .info-card, .info-card p, .info-card span, .info-card div, .info-card strong {
        color: #0F172A;
    }
    .card-label {
        font-size: 0.9rem;
        color: #334155 !important;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .card-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A !important;
    }
    .card-sub {
        font-size: 0.85rem;
        color: #475569 !important;
        margin-top: 4px;
    }
    /* Đảm bảo label của selectbox, number_input, text_input luôn đậm rõ */
    label[data-testid="stWidgetLabel"],
    label[data-testid="stWidgetLabel"] p,
    .stMarkdown p,
    .stCaption,
    [data-testid="stCaptionContainer"] {
        color: #0F172A !important;
    }
    div.stButton > button {
        width: 100%;
        background-color: #0284C7;
        color: #FFFFFF !important;
        font-weight: 600;
        border-radius: 25px;
        padding: 0.65rem 1.5rem;
        border: none;
        font-size: 1rem;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background-color: #0369A1;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.25);
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_csv(filename):
    path = os.path.join(BASE_DIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

df_raw = load_csv("Dữ liệu Vu Gia theo giờ.csv")
df_pred = load_csv("Kết quả dự báo.csv")
df_test = load_csv("Dữ liệu kiểm tra.csv")
df_metrics = load_csv("So sánh mô hình.csv")

# ==============================================================================
# TỔNG QUAN DỮ LIỆU THỦY ĐIỆN
# ==============================================================================
st.markdown('<div class="section-title">Tổng quan dữ liệu thủy điện</div>', unsafe_allow_html=True)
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
    plot_cols = raw_num_cols[:3]
    df_eda = df_raw.tail(500)

    fig_eda = go.Figure()
    colors_eda = ['#0284C7', '#0D9488', '#D97706']
    for idx, col in enumerate(plot_cols):
        fig_eda.add_trace(go.Scatter(
            x=df_eda[raw_time_col],
            y=df_eda[col],
            mode='lines',
            name=col,
            line=dict(width=2, color=colors_eda[idx % len(colors_eda)])
        ))
    fig_eda.update_layout(
        dragmode="pan",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color="#0F172A", size=12),
        margin=dict(l=20, r=20, t=30, b=20),
        height=320,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#0F172A", size=12)
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="#E2E8F0",
            title=dict(text="Thời gian", font=dict(color="#0F172A", size=13)),
            tickfont=dict(color="#1E293B", size=11)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#E2E8F0",
            title=dict(text="Lưu lượng (m³/s)", font=dict(color="#0F172A", size=13)),
            tickfont=dict(color="#1E293B", size=11)
        )
    )
    st.plotly_chart(fig_eda, use_container_width=True, config={"scrollZoom": False}, key="chart_eda")

# ==============================================================================
# LỰA CHỌN THỜI ĐIỂM DỰ BÁO
# ==============================================================================
st.markdown('<div class="section-title">Lựa chọn thời điểm dự báo</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Đây là khu vực tương tác chính của người dùng trên tập Testing.</div>', unsafe_allow_html=True)

if df_pred is not None:
    df_p = df_pred.copy()

    time_col = "timestamp" if "timestamp" in df_p.columns else df_p.columns[0]
    target_time_col = "target_time" if "target_time" in df_p.columns else None
    actual_col = "actual" if "actual" in df_p.columns else df_p.select_dtypes(include=[np.number]).columns[0]
    pred_col = "predicted" if "predicted" in df_p.columns else df_p.select_dtypes(include=[np.number]).columns[1]
    curr_q_col = "current_q" if "current_q" in df_p.columns else None
    abs_err_col = "absolute_error" if "absolute_error" in df_p.columns else None

    df_p['_dt'] = pd.to_datetime(df_p[time_col], errors='coerce')
    valid_dt = df_p['_dt'].notna().sum() > 0

    with st.container():
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("**Thiết lập dự báo**")

        col_d, col_h = st.columns(2)
        if valid_dt:
            df_p['_date_str'] = df_p['_dt'].dt.strftime('%d/%m/%Y')
            df_p['_hour_str'] = df_p['_dt'].dt.strftime('%H:%M')

            unique_dates = df_p['_date_str'].unique().tolist()
            with col_d:
                sel_date = st.selectbox("Chọn ngày trong tập Testing", unique_dates, index=min(10, len(unique_dates) - 1))

            avail_hours = df_p[df_p['_date_str'] == sel_date]['_hour_str'].unique().tolist()
            with col_h:
                sel_hour = st.selectbox("Chọn giờ bắt đầu", avail_hours, index=0)

            matched_rows = df_p[(df_p['_date_str'] == sel_date) & (df_p['_hour_str'] == sel_hour)]
            target_idx = matched_rows.index[0]

            if target_time_col and pd.notna(df_p.loc[target_idx, target_time_col]):
                t_target_dt = pd.to_datetime(df_p.loc[target_idx, target_time_col], errors='coerce')
                t_target_str = t_target_dt.strftime('%d/%m/%Y %H:%M') if pd.notna(t_target_dt) else str(df_p.loc[target_idx, target_time_col])
            else:
                t_target_str = (df_p.loc[target_idx, '_dt'] + pd.Timedelta(hours=3)).strftime('%d/%m/%Y %H:%M')
        else:
            with col_d:
                target_idx = st.number_input("Chọn chỉ số mẫu (Index) trong tập Testing", min_value=1, max_value=len(df_p) - 1, value=1)
            with col_h:
                st.text_input("Mốc thời gian bắt đầu (t)", value=str(df_p.loc[target_idx, time_col]), disabled=True)
            t_target_str = str(df_p.loc[target_idx, target_time_col]) if target_time_col else f"Bước t + 3 (Index {target_idx})"

        c_info1, c_info2 = st.columns(2)
        c_info1.markdown(f"**Thời điểm dự báo:** `{t_target_str}`")
        c_info2.markdown("**Khoảng dự báo:** `3 giờ`")

        run_btn = st.button("Xử lý và dự báo →")
        st.markdown('</div>', unsafe_allow_html=True)

    if run_btn or True:
        val_q_pred_t3 = float(df_p.loc[target_idx, pred_col])
        val_q_actual_t3 = float(df_p.loc[target_idx, actual_col])

        if curr_q_col and pd.notna(df_p.loc[target_idx, curr_q_col]):
            val_q_t = float(df_p.loc[target_idx, curr_q_col])
        else:
            val_q_t = float(df_p.loc[max(0, target_idx - 1), actual_col])

        if abs_err_col and pd.notna(df_p.loc[target_idx, abs_err_col]):
            abs_error = float(df_p.loc[target_idx, abs_err_col])
        else:
            abs_error = abs(val_q_pred_t3 - val_q_actual_t3)

        # ======================================================================
        # KẾT QUẢ DỰ BÁO LƯU LƯỢNG SAU 3 GIỜ
        # ======================================================================
        st.markdown('<div class="section-title">Kết quả dự báo lưu lượng sau 3 giờ</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Các chỉ số cập nhật theo ngày và giờ đã lựa chọn (Đơn vị: m³/s).</div>', unsafe_allow_html=True)

        r1, r2 = st.columns(2)
        with r1:
            st.markdown(f"""
            <div class="info-card">
                <div class="card-label">Lưu lượng tại thời điểm bắt đầu — Q(t)</div>
                <div class="card-value" style="color: #0284C7 !important;">{val_q_t:,.2f} m³/s</div>
                <div class="card-sub">Giá trị quan trắc đầu vào (current_q) tại thời điểm t</div>
            </div>
            <div class="info-card">
                <div class="card-label">Lưu lượng thực tế tại t+3 — Q thực tế</div>
                <div class="card-value" style="color: #15803D !important;">{val_q_actual_t3:,.2f} m³/s</div>
                <div class="card-sub">Giá trị thực tế (actual) tại {t_target_str}</div>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            st.markdown(f"""
            <div class="info-card">
                <div class="card-label">Lưu lượng dự báo sau 3 giờ — Q(t+3)</div>
                <div class="card-value" style="color: #B91C1C !important;">{val_q_pred_t3:,.2f} m³/s</div>
                <div class="card-sub">Kết quả dự báo (predicted) từ mô hình XGBoost</div>
            </div>
            <div class="info-card">
                <div class="card-label">Sai số dự báo — |Dự báo − Thực tế|</div>
                <div class="card-value" style="color: #B45309 !important;">{abs_error:,.2f} m³/s</div>
                <div class="card-sub">Sai số tuyệt đối (absolute_error) tại bước dự báo t+3</div>
            </div>
            """, unsafe_allow_html=True)

        # ======================================================================
        # BIỂU ĐỒ DỰ BÁO SAU 3 GIỜ
        # ======================================================================
        st.markdown('<div class="section-title">Biểu đồ dự báo sau 3 giờ</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Trực quan hóa chuỗi quan trắc quá khứ đến thời điểm t và đối chiếu điểm dự báo với thực tế tại t+3.</div>', unsafe_allow_html=True)

        hist_start = max(0, target_idx - 11)
        hist_df = df_p.iloc[hist_start : target_idx + 1]

        y_hist = hist_df[curr_q_col].tolist() if curr_q_col else hist_df[actual_col].tolist()
        x_hist = list(range(-len(y_hist) + 1, 1))

        fig_fc = go.Figure()

        fig_fc.add_vrect(
            x0=0, x1=3.5,
            fillcolor="#E0F2FE", opacity=0.55,
            layer="below", line_width=0
        )

        fig_fc.add_trace(go.Scatter(
            x=x_hist,
            y=y_hist,
            mode='lines+markers',
            name='Quá khứ',
            line=dict(color='#0284C7', width=3),
            marker=dict(size=6, color='#0284C7')
        ))

        fig_fc.add_trace(go.Scatter(
            x=[0],
            y=[y_hist[-1]],
            mode='markers',
            name='Thời điểm bắt đầu (t)',
            marker=dict(size=11, color='#0284C7', line=dict(width=2, color='#FFFFFF'))
        ))

        fig_fc.add_trace(go.Scatter(
            x=[0, 3],
            y=[y_hist[-1], val_q_pred_t3],
            mode='lines',
            showlegend=False,
            line=dict(color='#DC2626', width=1.8, dash='dot')
        ))

        fig_fc.add_trace(go.Scatter(
            x=[3],
            y=[val_q_pred_t3],
            mode='markers',
            name='Dự báo t+3',
            marker=dict(size=14, color='#DC2626', line=dict(width=2.5, color='#FFFFFF'))
        ))

        fig_fc.add_trace(go.Scatter(
            x=[3],
            y=[val_q_actual_t3],
            mode='markers',
            name='Thực tế t+3',
            marker=dict(size=14, color='#16A34A', line=dict(width=2.5, color='#FFFFFF'))
        ))

        fig_fc.add_vline(x=0, line_width=2, line_dash="dash", line_color="#0284C7")
        fig_fc.add_vline(x=3, line_width=1.5, line_dash="dash", line_color="#64748B")

        y_max = max(max(y_hist), val_q_pred_t3, val_q_actual_t3) * 1.12
        fig_fc.add_annotation(x=-5, y=y_max, text="<b>Dữ liệu quá khứ</b>", showarrow=False, font=dict(size=14, color="#0F172A"))
        fig_fc.add_annotation(x=1.75, y=y_max, text="<b>Dự Báo Sau 3 Giờ</b>", showarrow=False, font=dict(size=14, color="#0F172A"))

        fig_fc.update_layout(
            dragmode="pan",
            title=dict(text="Minh họa kết quả dự báo Q(t+3)", font=dict(size=16, color="#0F172A")),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            font=dict(color="#0F172A", size=12),
            height=420,
            margin=dict(l=30, r=30, t=60, b=40),
            xaxis=dict(
                title=dict(text="Thời gian (giờ)", font=dict(color="#0F172A", size=13)),
                tickvals=[-9, -6, -3, 0, 3],
                ticktext=["t-9", "t-6", "t-3", "t", "t+3"],
                tickfont=dict(color="#0F172A", size=12),
                showgrid=True,
                gridcolor="#E2E8F0",
                range=[-11.5, 3.6]
            ),
            yaxis=dict(
                title=dict(text="Lưu lượng (m³/s)", font=dict(color="#0F172A", size=13)),
                tickfont=dict(color="#0F172A", size=12),
                showgrid=True,
                gridcolor="#E2E8F0"
            ),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="left",
                x=0,
                font=dict(color="#0F172A", size=12)
            )
        )
        st.plotly_chart(fig_fc, use_container_width=True, config={"scrollZoom": False}, key="chart_forecast")

# ==============================================================================
# ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH
# ==============================================================================
st.markdown('<div class="section-title">Đánh giá chất lượng mô hình</div>', unsafe_allow_html=True)
st.markdown('<div class="section-desc">Khu vực phục vụ thuyết trình và đánh giá học máy trên toàn bộ tập Testing.</div>', unsafe_allow_html=True)

mae_val, rmse_val, r2_val = "22.813,74", "40.196,89", "-0,0224"
if df_metrics is not None and len(df_metrics) > 0:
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
    r2_color = "#B91C1C" if str(r2_val).startswith("-") else "#15803D"
    st.markdown(f"""
    <div class="info-card">
        <div class="card-label">R²</div>
        <div class="card-value" style="color: {r2_color} !important;">{r2_val}</div>
    </div>
    """, unsafe_allow_html=True)

st.caption("Các chỉ số XGBoost từ lần đánh giá trên toàn bộ tập Testing, không phải kết quả của riêng thời điểm demo đang chọn.")
