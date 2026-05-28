#streamlit run demo-2-p1.py

import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import numpy as np
# Import thêm các mô hình học máy và chỉ số đánh giá
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Production Intelligence - Nhựa Trang Trí", layout="wide")
st.title("🏭 Production Intelligence Dashboard")

# ====================== CONFIG ======================
BASE_URL = "https://dvnb.zilcode.vn/rest/daiviet_site/dbo/data/"
TOKEN = "eyJhbGciOiJodHRwOi8vd3d3LnczLm9yZy8yMDAxLzA0L3htbGRzaWctbW9yZSNobWFjLXNoYTI1NiIsInR5cCI6IkpXVCJ9.eyJodHRwOi8vc2NoZW1hcy54bWxzb2FwLm9yZy93cy8yMDA1LzA1L2lkZW50aXR5L2NsYWltcy9uYW1lIjoiMyIsIm5iZiI6MTc3OTkzOTYyMywiZXhwIjoxNzgwMDI2MDIzfQ.59ph9YvPXfNhsrC5gA-xen1AnTsiZKlWcfgSuGjlksk"

HEADERS = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
PARAMS = {"offset": 0, "limit": 0}

@st.cache_data(ttl=3600)
def fetch_table(table_name):
    try:
        r = requests.get(BASE_URL + table_name, headers=HEADERS, params=PARAMS, timeout=30)
        if r.status_code == 200:
            data = r.json()
            if data.get("success"):
                return pd.DataFrame(data.get("result", []))
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Lỗi khi lấy bảng {table_name}: {str(e)}")
        return pd.DataFrame()

# ====================== LOAD DATA ======================
with st.spinner("Đang tải dữ liệu từ tất cả các bảng..."):
    df_ctnkdun = fetch_table("ctnkdun")
    df_nkdun = fetch_table("nkdun")
    df_nkin = fetch_table("nkin")
    df_ctnkin = fetch_table("ctnkin")
    df_nkdong = fetch_table("nkdong")
    df_ctnkdong = fetch_table("ctnkdong")
    df_kehoachtron = fetch_table("kehoachtron")
    df_chitietkhtron = fetch_table("chitietkhtron")
    df_dinhmuc = fetch_table("dinhmuc")
    df_ctphedun = fetch_table("ctphedun")
    df_khsx = fetch_table("khsx")

loaded_tables = [df for df in [df_ctnkdun, df_nkdun, df_nkin] if not df.empty]
st.success(f"Đã tải thành công {len(loaded_tables)} bảng dữ liệu mục tiêu.")

# ====================== MERGE & PROCESS DATA ======================
df_production = pd.DataFrame()
if not df_ctnkdun.empty and not df_nkdun.empty:
    df_production = df_ctnkdun.merge(df_nkdun, on="nkdunid", how="left")
    st.info("Dữ liệu sản xuất đã được đồng bộ hệ thống.")

# ====================== VISUALIZATIONS ======================
tab1, tab2, tab3, tab4 = st.tabs(["📊 Tổng quan", "📈 Phân tích chi tiết", "🤖 Advanced Machine Learning", "📋 Kế hoạch tối ưu"])

# ---- TAB 1 & TAB 2 (Giữ nguyên như bản trước của bạn) ----
with tab1:
    col1, col2, col3 = st.columns(3)
    with col1: st.metric("Tổng số tem sản xuất", len(df_ctnkdun) if not df_ctnkdun.empty else 0)
    with col2:
        tong_kl = df_ctnkdun['klthucte'].sum() if 'klthucte' in df_ctnkdun.columns else 0
        st.metric("Tổng khối lượng đùn thực tế", f"{tong_kl:,.0f} kg")
    with col3:
        if not df_ctphedun.empty and tong_kl > 0 and 'klphe' in df_ctphedun.columns:
            st.metric("Tỷ lệ phế đùn", f"{(df_ctphedun['klphe'].sum() / tong_kl * 100):.2f}%")
        else: st.metric("Tỷ lệ phế đùn", "0.00%")

with tab2:
    st.subheader("Phân tích Năng suất & Sản lượng")
    if not df_ctnkdun.empty and 'mamau' in df_ctnkdun.columns and 'klthucte' in df_ctnkdun.columns:
        df_mau = df_ctnkdun.groupby('mamau')['klthucte'].sum().reset_index()
        fig1 = px.bar(df_mau, x='mamau', y='klthucte', title="Khối lượng sản xuất theo Mã màu (kg)")
        st.plotly_chart(fig1, use_container_width=True)
    if not df_production.empty and 'somay' in df_production.columns:
        st.markdown("---")
        st.write("### 🏭 Hiệu suất sản lượng theo từng Số máy")
        agg_dict = {col: 'sum' for col in ['sltamdun', 'klthucte'] if col in df_production.columns}
        if agg_dict:
            machine_perf = df_production.groupby('somay').agg(agg_dict).round(2).reset_index()
            st.dataframe(machine_perf, use_container_width=True)

# ---- TAB 3: ADVANCED MACHINE LEARNING (NƠI CHUYÊN GIA THỂ HIỆN) ----
with tab3:
    st.subheader("🤖 Nghiên cứu & Dự báo Đa Mô hình Sản lượng Phân xưởng")
    
    if not df_production.empty and 'ngay' in df_production.columns and 'klthucte' in df_production.columns:
        # Chuẩn bị tập dữ liệu Chuỗi thời gian nguyên bản
        df_ml = df_production.copy()
        df_ml['ngay'] = pd.to_datetime(df_ml['ngay'])
        df_ml = df_ml.groupby('ngay').agg({'klthucte': 'sum'}).sort_values('ngay').reset_index()
        
        # Đặt index ngày để chạy mô hình thống kê Holt-Winters
        df_ml_ts = df_ml.set_index('ngay').asfreq('D').fillna(0)
        
        if len(df_ml) > 10:  # Điều kiện tối thiểu để huấn luyện chuỗi thời gian
            # Kỹ nghệ đặc trưng (Feature Engineering) cho ML
            df_ml['dayofweek'] = df_ml['ngay'].dt.dayofweek
            df_ml['month'] = df_ml['ngay'].dt.month
            df_ml['day'] = df_ml['ngay'].dt.day
            
            X = df_ml[['dayofweek', 'month', 'day']]
            y = df_ml['klthucte']
            
            # Chia dữ liệu theo dòng thời gian thực tế (80% quá khứ làm Train, 20% tương lai làm Test)
            split_idx = int(len(df_ml) * 0.8)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
            
            # Khai báo cấu trúc các mô hình nghiên cứu
            models = {
                "Linear Regression": LinearRegression(),
                "Ridge Regression": Ridge(alpha=1.0),
                "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
                "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
            }
            
            metrics_list = []
            test_predictions = pd.DataFrame({'Thực tế': y_test.values}, index=df_ml['ngay'].iloc[split_idx:])
            
            # 1. Huấn luyện và đánh giá các mô hình học máy (Sklearn)
            for name, model in models.items():
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                test_predictions[name] = preds
                
                # Tính toán chỉ số chuyên sâu
                mae = mean_absolute_error(y_test, preds)
                rmse = np.sqrt(mean_squared_error(y_test, preds))
                r2 = r2_score(y_test, preds)
                metrics_list.append({"Mô hình": name, "MAE (kg)": mae, "RMSE (kg)": rmse, "R² Score": r2})
                
            # 2. Huấn luyện riêng biệt mô hình Thống kê Holt-Winters (Exponential Smoothing)
            try:
                ts_train = df_ml_ts['klthucte'].iloc[:split_idx]
                ts_test = df_ml_ts['klthucte'].iloc[split_idx:]
                
                hw_model = ExponentialSmoothing(ts_train, trend='add', seasonal=None).fit()
                hw_preds = hw_model.forecast(steps=len(ts_test))
                
                # Đồng bộ kích thước dự báo của Holt-Winters với tập test gốc
                test_predictions["Holt-Winters"] = hw_preds.values[:len(y_test)]
                
                mae_hw = mean_absolute_error(y_test, test_predictions["Holt-Winters"])
                rmse_hw = np.sqrt(mean_squared_error(y_test, test_predictions["Holt-Winters"]))
                r2_hw = r2_score(y_test, test_predictions["Holt-Winters"])
                metrics_list.append({"Mô hình": "Holt-Winters (Exponential)", "MAE (kg)": mae_hw, "RMSE (kg)": rmse_hw, "R² Score": r2_hw})
            except:
                pass # Bỏ qua nếu dữ liệu chuỗi thời gian bị ngắt quãng không tạo được tần suất ngày ổn định
            
            # --- HIỂN THỊ TRÊN STREAMLIT ---
            st.write("### 📊 Bảng so sánh năng lực dự báo giữa các mô hình")
            df_metrics = pd.DataFrame(metrics_list)
            st.dataframe(df_metrics.style.highlight_max(subset=['R² Score'], color='#98ff98').highlight_min(subset=['MAE (kg)', 'RMSE (kg)'], color='#98ff98'), use_container_width=True)
            st.caption("💡 *Mẹo cho Đạt: Mô hình tốt nhất là mô hình có MAE, RMSE nhỏ nhất và R² Score cao nhất (gần 1 nhất).*")
            
            # Cho phép người dùng chọn mô hình muốn xem dự báo tương lai 30 ngày
            st.markdown("---")
            selected_model_name = st.selectbox("🎯 Chọn mô hình xuất sắc nhất để dự báo 30 ngày tới:", df_metrics['Mô hình'].tolist())
            
            # Sinh dữ liệu tương lai 30 ngày
            future_dates = pd.date_range(start=df_ml['ngay'].max() + pd.Timedelta(days=1), periods=30)
            future_df = pd.DataFrame({
                'dayofweek': future_dates.dayofweek,
                'month': future_dates.month,
                'day': future_dates.day
            })
            
            # Dự báo tương lai dựa trên mô hình được chọn
            if selected_model_name in models:
                future_pred = models[selected_model_name].predict(future_df)
            elif selected_model_name.startswith("Holt-Winters"):
                full_hw_model = ExponentialSmoothing(df_ml_ts['klthucte'], trend='add', seasonal=None).fit()
                future_pred = full_hw_model.forecast(steps=30).values
                
            # Biểu đồ trực quan so sánh
            fig_forecast = go.Figure()
            fig_forecast.add_trace(go.Scatter(x=df_ml['ngay'], y=df_ml['klthucte'], name="Dữ liệu Quá khứ thực tế", line=dict(color='gray')))
            fig_forecast.add_trace(go.Scatter(x=test_predictions.index, y=test_predictions[selected_model_name.split(" (")[0]], name=f"Kiểm thử mô hình ({selected_model_name})", line=dict(color='blue')))
            fig_forecast.add_trace(go.Scatter(x=future_dates, y=future_pred, name="Dự báo 30 ngày tới", line=dict(dash='dash', color='red', width=3)))
            
            fig_forecast.update_layout(title=f"Đồ thị dự báo Sản lượng bằng giải thuật: {selected_model_name}", xaxis_title="Thời gian", yaxis_title="Sản lượng đùn thực tế (kg)")
            st.plotly_chart(fig_forecast, use_container_width=True)
            
        else:
            st.info("Số lượng bản ghi theo ngày quá ít để chạy nghiên cứu đa mô hình chuyên sâu.")
    else:
        st.warning("Không tìm thấy trường dữ liệu thời gian (`ngay`) hợp lệ để chạy dự báo.")

# ---- TAB 4 (Giữ nguyên) ----
with tab4:
    st.subheader("Gợi ý Kế hoạch Sản xuất Tối ưu")
    target_output = st.slider("Mục tiêu sản lượng mong muốn (kg/tháng)", 50000, 300000, 150000)
    max_waste = st.slider("Tỷ lệ phế phẩm tối đa cho phép (%)", 1.0, 8.0, 3.5)
    st.success(f"**Kế hoạch khuyến nghị điều hành:** Giảm tỷ lệ phế đùn dưới {max_waste}%, hướng tới mốc {target_output:,} kg.")

st.caption("Dashboard được tối ưu nâng cấp bởi Chuyên gia Dữ liệu | Dành cho thực tập phân xưởng Nhựa")
