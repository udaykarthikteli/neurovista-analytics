import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="NeuroVista Analytics", layout="wide")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
    color: white;
}

h1, h2, h3 {
    color: #00f5d4;
}

.stButton>button {
    background-color: #00f5d4;
    color: black;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-weight: bold;
}

.stDownloadButton>button {
    background-color: #f15bb5;
    color: white;
    border-radius: 10px;
}

.stSelectbox, .stMultiSelect {
    color: black;
}

.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("<h1 style='text-align: center;'>🌌 NeuroVista Analytics</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>AI-Powered Business Intelligence Platform</p>", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🔎 Navigation")
menu = st.sidebar.radio("Go to", ["Dashboard", "Prediction", "Insights"])

uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # ---------------- DASHBOARD ----------------
    if menu == "Dashboard":
        st.subheader("📊 Data Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Numeric Features", len(numeric_columns))

        st.markdown("### 📄 Data Preview")
        st.dataframe(df.head())

        if len(numeric_columns) > 0:
            selected_column = st.selectbox("Select column to visualize", numeric_columns)
            fig = px.line(df, y=selected_column, title=f"{selected_column} Trend",
                          template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

    # ---------------- PREDICTION ----------------
    elif menu == "Prediction":
        st.subheader("🔮 Predict Business Metrics")

        if len(numeric_columns) >= 2:
            target = st.selectbox("Select Target Column", numeric_columns)
            features = st.multiselect("Select Feature Columns", numeric_columns)

            if st.button("Train AI Model"):
                if len(features) > 0:
                    X = df[features]
                    y = df[target]

                    scaler = StandardScaler()
                    X_scaled = scaler.fit_transform(X)

                    X_train, X_test, y_train, y_test = train_test_split(
                        X_scaled, y, test_size=0.2, random_state=42
                    )

                    model = LinearRegression()
                    model.fit(X_train, y_train)

                    predictions = model.predict(X_test)
                    score = r2_score(y_test, predictions)

                    st.success(f"Model Accuracy (R² Score): {round(score, 2)}")

                    importance = pd.DataFrame({
                        "Feature": features,
                        "Coefficient": model.coef_
                    })

                    fig2 = px.bar(
                        importance,
                        x="Feature",
                        y="Coefficient",
                        title="Feature Importance",
                        template="plotly_dark",
                        color="Coefficient"
                    )

                    st.plotly_chart(fig2, use_container_width=True)

                    result_df = pd.DataFrame({
                        "Actual": y_test.values,
                        "Predicted": predictions
                    })

                    csv = result_df.to_csv(index=False).encode('utf-8')

                    st.download_button(
                        "Download Predictions",
                        data=csv,
                        file_name="predictions.csv",
                        mime="text/csv"
                    )

                else:
                    st.error("Select at least one feature.")

        else:
            st.warning("Not enough numeric columns available.")

    # ---------------- INSIGHTS ----------------
    elif menu == "Insights":
        st.subheader("🧠 AI Business Insights")

        if len(numeric_columns) > 0:
            selected_target = st.selectbox("Select metric for insights", numeric_columns)

            avg_value = df[selected_target].mean()
            max_value = df[selected_target].max()
            min_value = df[selected_target].min()

            st.markdown(f"""
            ### 📌 Key Observations
            - Average **{selected_target}**: {round(avg_value,2)}
            - Maximum recorded value: {round(max_value,2)}
            - Minimum recorded value: {round(min_value,2)}

            ### 💡 Strategic Suggestions
            - Focus marketing efforts during peak performance periods.
            - Investigate factors causing lower performance values.
            - Optimize high-impact variables identified in prediction module.
            """)

        else:
            st.warning("No numeric columns found.")

else:
    st.markdown("""
    <div style='text-align:center; padding:50px;'>
        <h2>Upload your business data to begin</h2>
        <p>Your AI analytics journey starts here.</p>
    </div>
    """, unsafe_allow_html=True)
