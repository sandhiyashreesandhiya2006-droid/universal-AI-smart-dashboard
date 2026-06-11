import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression

# PAGE CONFIG
st.set_page_config(
    page_title="Universal AI Analytics Dashboard",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 Universal AI Analytics & Forecasting Dashboard")
st.markdown("Upload any CSV file and get instant analytics, visualization and forecasting.")

st.markdown("---")

# FILE UPLOAD
uploaded_file = st.file_uploader(
    "📂 Upload CSV File",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a CSV file to continue.")
    st.stop()

# READ DATA
df = pd.read_csv(uploaded_file)

# SEARCH
search = st.text_input("🔍 Search Any Value")

if search:
    df = df[
        df.astype(str)
        .apply(lambda x: x.str.contains(search, case=False, na=False))
        .any(axis=1)
    ]

# DATA PREVIEW
st.subheader("📋 Dataset Preview")
st.dataframe(df.head(20))

# DATASET INFO
col1, col2 = st.columns(2)

col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])

st.markdown("---")

# COLUMN INFO
with st.expander("📑 Column Information"):
    st.write(df.dtypes)

# MISSING VALUES
st.subheader("🧹 Missing Values")

missing = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isnull().sum().values
})

st.dataframe(missing)

st.markdown("---")

# NUMERIC COLUMNS
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

if len(numeric_cols) == 0:
    st.error("No numeric columns found.")
    st.stop()

target_col = st.sidebar.selectbox(
    "📊 Select Numeric Column",
    numeric_cols
)

# KPI CARDS
st.subheader("📌 Key Metrics")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Sum", f"{df[target_col].sum():,.2f}")
c2.metric("Average", f"{df[target_col].mean():,.2f}")
c3.metric("Maximum", f"{df[target_col].max():,.2f}")
c4.metric("Minimum", f"{df[target_col].min():,.2f}")

st.markdown("---")

# HISTOGRAM
st.subheader("📈 Distribution")

fig_hist = px.histogram(
    df,
    x=target_col,
    nbins=20,
    title=f"{target_col} Distribution"
)

st.plotly_chart(fig_hist, use_container_width=True)

# BOX PLOT
st.subheader("📦 Box Plot")

fig_box = px.box(
    df,
    y=target_col,
    title=f"{target_col} Box Plot"
)

st.plotly_chart(fig_box, use_container_width=True)

st.markdown("---")

# CORRELATION
if len(numeric_cols) > 1:

    st.subheader("🔥 Correlation Heatmap")

    corr = df[numeric_cols].corr()

    fig_corr = px.imshow(
        corr,
        text_auto=True,
        aspect="auto"
    )

    st.plotly_chart(fig_corr, use_container_width=True)

st.markdown("---")

# CATEGORY ANALYSIS
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

if len(categorical_cols) > 0:

    st.subheader("📊 Category Analysis")

    category_col = st.selectbox(
        "Select Category Column",
        categorical_cols
    )

    category_data = (
        df.groupby(category_col)[target_col]
        .mean()
        .reset_index()
    )

    fig_bar = px.bar(
        category_data,
        x=category_col,
        y=target_col,
        title=f"{target_col} by {category_col}"
    )

    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# TOP 10 RECORDS
st.subheader("🏆 Top 10 Records")

top10 = df.sort_values(
    target_col,
    ascending=False
).head(10)

st.dataframe(top10)

st.markdown("---")

# AI INSIGHTS
st.subheader("🤖 AI Insights")

st.success(
    f"""
Dataset contains {len(df)} records.

Average {target_col}: {df[target_col].mean():,.2f}

Highest {target_col}: {df[target_col].max():,.2f}

Lowest {target_col}: {df[target_col].min():,.2f}
"""
)

st.markdown("---")

# DATE DETECTION + TREND
date_column = None

for col in df.columns:
    try:
        pd.to_datetime(df[col])
        date_column = col
        break
    except:
        pass

if date_column:

    try:

        temp_df = df.copy()

        temp_df[date_column] = pd.to_datetime(
            temp_df[date_column]
        )

        temp_df = temp_df.sort_values(
            date_column
        )

        temp_df["Index"] = range(
            len(temp_df)
        )

        st.subheader("📅 Trend Analysis")

        fig_line = px.line(
            temp_df,
            x=date_column,
            y=target_col,
            title=f"{target_col} Trend"
        )

        st.plotly_chart(
            fig_line,
            use_container_width=True
        )

        # ML FORECAST
        X = temp_df[["Index"]]
        y = temp_df[target_col]

        model = LinearRegression()
        model.fit(X, y)

        future_index = len(temp_df) + 1

        prediction = model.predict(
            [[future_index]]
        )[0]

        st.subheader("🔮 Future Prediction")

        st.success(
            f"Predicted Future Value: {prediction:,.2f}"
        )

    except:
        pass

st.markdown("---")

# DOWNLOAD
csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇ Download Dataset",
    data=csv,
    file_name="processed_data.csv",
    mime="text/csv"
)

st.markdown("---")

st.caption(
    "✨ Universal AI Analytics & Forecasting Dashboard Test| Python • Streamlit • Plotly • Scikit-Learn"
)
