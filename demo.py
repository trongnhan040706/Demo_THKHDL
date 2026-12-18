import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
    label[data-testid="stWidgetLabel"],
    label[data-testid="stWidgetLabel"] p,
    .stMarkdown p,
    .stCaption,
    [data-testid="stCaptionContainer"] {
        color: #0F172A !important;
    }
    div.stButton > button {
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

def fmt_vi_number(val, decimals=2):
    if decimals == 0:
        s = f"{val:,.0f}"
    else:
        s = f"{val:,.{decimals}f}"
    return s.replace(",", "TEMP").replace(".", ",").replace("TEMP", ".")

df_pred = load_csv("Kết quả dự báo.csv")

# ==============================================================================
# TỔNG QUAN DỮ LIỆU THỦY ĐIỆN (KHÔNG CÓ BIỂU ĐỒ EDA)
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

# ==============================================================================
# THIẾT LẬP DỰ BÁO (BAN ĐẦU TRỐNG, KHÔNG HIỆN SẴN NGÀY GIỜ)
# ==============================================================================
if "forecast_idx" not in st.session_state:
    st.session_state.forecast_idx = None

if df_pred is not None:
    df_p = df_pred.copy()

    time_col = "timestamp" if "timestamp" in df_p.columns else df_p.columns[0]
    target_time_col = "target_time" if "target_time" in df_p.columns else None
    actual_col = "actual" if "actual" in df_p.columns else df_p.select_dtypes(include=[np.number]).columns[0]
    pred_col = "predicted" if "predicted" in df_p.columns else df_p.select_dtypes(include=[np.number]).columns[1]
    curr_q_col = "current_q" if "current_q" in df_p.columns else None
    abs_err_col = "absolute_error" if "absolute_error" in df_p.columns else None

    df_p["_dt"] = pd.to_datetime(df_p[time_col], errors="coerce")
    valid_dt = df_p["_dt"].notna().sum() > 0

    st.markdown('<div class="section-title">Thiết lập dự báo</div>', unsafe_allow_html=True)

    col_d, col_h = st.columns(2)
    candidate_idx = None
    t_target_dt = None
    t_target_str = None

    if valid_dt:
        df_p["_date_str"] = df_p["_dt"].dt.strftime("%d/%m/%Y")
        df_p["_hour_str"] = df_p["_dt"].dt.strftime("%H:%M")

        unique_dates = df_p["_date_str"].unique().tolist()
        with col_d:
            sel_date = st.selectbox(
                "Chọn ngày trong tập Testing",
                unique_dates,
                index=None,
                placeholder="Chọn ngày...",
                key="sel_date"
            )

        avail_hours = (
            df_p[df_p["_date_str"] == sel_date]["_hour_str"].unique().tolist()
            if sel_date is not None
            else []
        )
        with col_h:
            sel_hour = st.selectbox(
                "Chọn giờ bắt đầu",
                avail_hours,
                index=None,
                placeholder="Chọn giờ...",
                disabled=(sel_date is None),
                key="sel_hour"
            )

        if sel_date is not None and sel_hour is not None:
            matched_rows = df_p[(df_p["_date_str"] == sel_date) & (df_p["_hour_str"] == sel_hour)]
            if len(matched_rows) > 0:
                candidate_idx = int(matched_rows.index[0])
                if target_time_col and pd.notna(df_p.loc[candidate_idx, target_time_col]):
                    t_target_dt = pd.to_datetime(df_p.loc[candidate_idx, target_time_col], errors="coerce")
                    t_target_str = (
                        t_target_dt.strftime("%d/%m/%Y %H:%M")
                        if pd.notna(t_target_dt)
                        else str(df_p.loc[candidate_idx, target_time_col])
                    )
                else:
                    t_target_dt = df_p.loc[candidate_idx, "_dt"] + pd.Timedelta(hours=3)
                    t_target_str = t_target_dt.strftime("%d/%m/%Y %H:%M")
    else:
        with col_d:
            idx_input = st.selectbox(
                "Chọn chỉ số mẫu (Index) trong tập Testing",
                df_p.index.tolist(),
                index=None,
                placeholder="Chọn index...",
                key="sel_idx"
            )
        with col_h:
            st.text_input(
                "Mốc thời gian bắt đầu (t)",
                value=str(df_p.loc[idx_input, time_col]) if idx_input is not None else "",
                disabled=True
            )
        if idx_input is not None:
            candidate_idx = int(idx_input)
            t_target_str = (
                str(df_p.loc[candidate_idx, target_time_col])
                if target_time_col
                else f"Bước t + 3 (Index {candidate_idx})"
            )

    if candidate_idx is not None and t_target_str is not None:
        c_info1, c_info2 = st.columns(2)
        c_info1.markdown(f"**Thời điểm dự báo:** `{t_target_str}`")
        c_info2.markdown("**Khoảng dự báo:** `3 giờ`")

    if st.button("Xử lý và dự báo →", disabled=(candidate_idx is None)):
        st.session_state.forecast_idx = candidate_idx

    # ==========================================================================
    # CHỈ HIỂN THỊ KẾT QUẢ + BIỂU ĐỒ DỰ BÁO + BIỂU ĐỒ SAI SỐ SAU KHI BẤM NÚT
    # ==========================================================================
    target_idx = st.session_state.forecast_idx
    if target_idx is not None and target_idx in df_p.index:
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

        if valid_dt:
            t_start_dt = df_p.loc[target_idx, "_dt"]
            if target_time_col and pd.notna(df_p.loc[target_idx, target_time_col]):
                parsed_target = pd.to_datetime(df_p.loc[target_idx, target_time_col], errors="coerce")
                t_fc_dt = parsed_target if pd.notna(parsed_target) else t_start_dt + pd.Timedelta(hours=3)
            else:
                t_fc_dt = t_start_dt + pd.Timedelta(hours=3)
            t_fc_label = t_fc_dt.strftime("%d/%m/%Y %H:%M")
        else:
            t_start_dt = None
            t_fc_dt = None
            t_fc_label = str(df_p.loc[target_idx, target_time_col]) if target_time_col else f"t+3 ({target_idx})"

        # ----------------------------------------------------------------------
        # 1. KẾT QUẢ DỰ BÁO LƯU LƯỢNG SAU 3 GIỜ
        # ----------------------------------------------------------------------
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
                <div class="card-sub">Giá trị thực tế (actual) tại {t_fc_label}</div>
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

        # ----------------------------------------------------------------------
        # 2. BIỂU ĐỒ DỰ BÁO SAU 3 GIỜ (THEO NGÀY & GIỜ DỰ BÁO)
        # ----------------------------------------------------------------------
        st.markdown('<div class="section-title">Biểu đồ dự báo sau 3 giờ</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-desc">Trực quan hóa chuỗi quan trắc quá khứ đến thời điểm t và đối chiếu điểm dự báo với thực tế tại ngày/giờ dự báo.</div>', unsafe_allow_html=True)

        hist_start = max(0, target_idx - 11)
        hist_df = df_p.iloc[hist_start : target_idx + 1]
        y_hist = hist_df[curr_q_col].tolist() if curr_q_col else hist_df[actual_col].tolist()

        if valid_dt and pd.notna(t_start_dt):
            x_hist = hist_df["_dt"].tolist()
            x_start = t_start_dt
            x_fc = t_fc_dt
            x_title = "Thời gian (ngày / giờ)"
            x_tick_cfg = dict(tickformat="%d/%m %H:%M")
        else:
            x_hist = [str(v) for v in hist_df[time_col].tolist()]
            x_start = str(df_p.loc[target_idx, time_col])
            x_fc = t_fc_label
            x_title = "Mốc thời gian dự báo"
            x_tick_cfg = {}

        fig_fc = go.Figure()

        if valid_dt and pd.notna(t_start_dt):
            fig_fc.add_vrect(
                x0=x_start,
                x1=x_fc,
                fillcolor="#E0F2FE",
                opacity=0.55,
                layer="below",
                line_width=0
            )
            fig_fc.add_vline(x=x_start, line_width=2, line_dash="dash", line_color="#0284C7")
            fig_fc.add_vline(x=x_fc, line_width=1.5, line_dash="dash", line_color="#64748B")

        fig_fc.add_trace(go.Scatter(
            x=x_hist,
            y=y_hist,
            mode="lines+markers",
            name="Quá khứ",
            line=dict(color="#0284C7", width=3),
            marker=dict(size=6, color="#0284C7")
        ))

        fig_fc.add_trace(go.Scatter(
            x=[x_start],
            y=[y_hist[-1]],
            mode="markers",
            name="Thời điểm bắt đầu (t)",
            marker=dict(size=11, color="#0284C7", line=dict(width=2, color="#FFFFFF"))
        ))

        fig_fc.add_trace(go.Scatter(
            x=[x_start, x_fc],
            y=[y_hist[-1], val_q_pred_t3],
            mode="lines",
            showlegend=False,
            line=dict(color="#DC2626", width=1.8, dash="dot")
        ))

        fig_fc.add_trace(go.Scatter(
            x=[x_fc],
            y=[val_q_pred_t3],
            mode="markers",
            name=f"Dự báo ({t_fc_label})",
            marker=dict(size=14, color="#DC2626", line=dict(width=2.5, color="#FFFFFF"))
        ))

        fig_fc.add_trace(go.Scatter(
            x=[x_fc],
            y=[val_q_actual_t3],
            mode="markers",
            name=f"Thực tế ({t_fc_label})",
            marker=dict(size=14, color="#16A34A", line=dict(width=2.5, color="#FFFFFF"))
        ))

        y_max = max(max(y_hist), val_q_pred_t3, val_q_actual_t3) * 1.12
        if valid_dt and pd.notna(t_start_dt):
            mid_hist = x_hist[len(x_hist) // 2]
            mid_fc = x_start + (x_fc - x_start) / 2
            fig_fc.add_annotation(x=mid_hist, y=y_max, text="<b>Dữ liệu quá khứ</b>", showarrow=False, font=dict(size=13, color="#0F172A"))
            fig_fc.add_annotation(x=mid_fc, y=y_max, text="<b>Dự báo sau 3 giờ</b>", showarrow=False, font=dict(size=13, color="#0F172A"))

        fig_fc.update_layout(
            dragmode="pan",
            title=dict(text=f"Minh họa kết quả dự báo Q(t+3) — {t_fc_label}", font=dict(size=16, color="#0F172A")),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            font=dict(color="#0F172A", size=12),
            height=420,
            margin=dict(l=30, r=30, t=60, b=40),
            xaxis=dict(
                title=dict(text=x_title, font=dict(color="#0F172A", size=13)),
                tickfont=dict(color="#0F172A", size=11),
                showgrid=True,
                gridcolor="#E2E8F0",
                **x_tick_cfg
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

        # ----------------------------------------------------------------------
        # 3. BIỂU ĐỒ SAI SỐ (1 BIỂU ĐỒ 3 CHỈ SỐ: MAE, RMSE, R² — KHÔNG BẢNG)
        # ----------------------------------------------------------------------
        st.markdown('<div class="section-title">Biểu đồ sai số mô hình (MAE, RMSE, R²)</div>', unsafe_allow_html=True)

        p1, p2, p3 = st.columns(3)
        with p1:
            b_mae = st.number_input("MAE — Baseline", value=5961.51, step=100.0, format="%.2f", key="in_b_mae")
            x_mae = st.number_input("MAE — XGBoost", value=22813.74, step=100.0, format="%.2f", key="in_x_mae")
        with p2:
            b_rmse = st.number_input("RMSE — Baseline", value=10879.66, step=100.0, format="%.2f", key="in_b_rmse")
            x_rmse = st.number_input("RMSE — XGBoost", value=40196.89, step=100.0, format="%.2f", key="in_x_rmse")
        with p3:
            b_r2 = st.number_input("R² — Baseline", value=0.9251, step=0.01, format="%.4f", key="in_b_r2")
            x_r2 = st.number_input("R² — XGBoost", value=-0.0224, step=0.01, format="%.4f", key="in_x_r2")

        models = ["Baseline", "XGBoost"]
        colors_h7 = ["#8C9BA5", "#1D5FB8"]

        fig_h7 = make_subplots(
            rows=1,
            cols=3,
            subplot_titles=("MAE", "RMSE", "R²"),
            horizontal_spacing=0.1
        )

        fig_h7.add_trace(
            go.Bar(
                x=models,
                y=[b_mae, x_mae],
                text=[fmt_vi_number(b_mae, 2), fmt_vi_number(x_mae, 2)],
                textposition="outside",
                marker_color=colors_h7,
                showlegend=False
            ),
            row=1, col=1
        )
        fig_h7.add_trace(
            go.Bar(
                x=models,
                y=[b_rmse, x_rmse],
                text=[fmt_vi_number(b_rmse, 2), fmt_vi_number(x_rmse, 2)],
                textposition="outside",
                marker_color=colors_h7,
                showlegend=False
            ),
            row=1, col=2
        )
        fig_h7.add_trace(
            go.Bar(
                x=models,
                y=[b_r2, x_r2],
                text=[fmt_vi_number(b_r2, 4), fmt_vi_number(x_r2, 4)],
                textposition="outside",
                marker_color=colors_h7,
                showlegend=False
            ),
            row=1, col=3
        )

        mae_top = max(b_mae, x_mae, 1.0) * 1.18
        rmse_top = max(b_rmse, x_rmse, 1.0) * 1.18
        r2_min = min(b_r2, x_r2, 0.0) * 1.35 if min(b_r2, x_r2) < 0 else 0.0
        r2_max = max(b_r2, x_r2, 0.0) * 1.2 + 0.08

        fig_h7.update_yaxes(range=[0, mae_top], gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), row=1, col=1)
        fig_h7.update_yaxes(range=[0, rmse_top], gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), row=1, col=2)
        fig_h7.update_yaxes(range=[r2_min, r2_max], zeroline=True, zerolinecolor="#64748B", gridcolor="#E2E8F0", tickfont=dict(color="#0F172A"), row=1, col=3)
        fig_h7.update_xaxes(tickfont=dict(color="#0F172A", size=12))

        fig_h7.update_layout(
            dragmode="pan",
            title=dict(text="Hình 7. So sánh MAE, RMSE và R²", font=dict(size=16, color="#0F172A")),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#F8FAFC",
            font=dict(color="#0F172A", size=12),
            height=380,
            margin=dict(l=30, r=30, t=70, b=30)
        )
        fig_h7.update_annotations(font=dict(color="#0F172A", size=14))

        st.plotly_chart(fig_h7, use_container_width=True, config={"scrollZoom": False}, key="chart_h7")
