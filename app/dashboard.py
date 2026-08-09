import sys
import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ============================================================
# PATH SETUP
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

SRC_DIR = os.path.join(BASE_DIR, "src")

sys.path.append(SRC_DIR)

from predict import predict_traffic


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Flowora AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# LOAD DATASET
# ============================================================

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "traffic_data.csv"
)

try:
    df = pd.read_csv(DATA_PATH)
except Exception as error:
    st.error(f"Unable to load traffic dataset: {error}")
    st.stop()


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🚦 Flowora AI")

    st.write(
        "Intelligent Traffic Flow Analysis "
        "and Congestion Prediction"
    )

    st.divider()

    st.subheader("📌 Project Features")

    st.write("🚗 Traffic Analysis")
    st.write("📊 Traffic Visualization")
    st.write("🤖 ML Prediction")
    st.write("🚦 Congestion Detection")
    st.write("📈 Traffic Pattern Analysis")

    st.divider()

    st.subheader("🧠 Machine Learning")

    st.write(
        "Algorithm: Random Forest Classifier"
    )

    st.write(
        "Prediction Classes:"
    )

    st.write("🟢 Low")
    st.write("🟡 Medium")
    st.write("🔴 High")

    st.divider()

    st.caption(
        "Flowora AI | Internship Mini Project"
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🚦 FLOWORA AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Intelligent Traffic Flow Analysis and
    Congestion Prediction System
    </div>
    """,
    unsafe_allow_html=True
)

st.write(
    "Flowora AI uses Machine Learning to analyze "
    "traffic patterns and predict congestion levels."
)

st.divider()


# ============================================================
# TRAFFIC OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">📊 Traffic Overview</div>',
    unsafe_allow_html=True
)

st.write("")


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "🚗 Total Records",
        len(df)
    )


with col2:

    st.metric(
        "🚘 Maximum Vehicles",
        int(df["vehicle_count"].max())
    )


with col3:

    avg_speed = df["average_speed"].mean()

    st.metric(
        "⚡ Average Speed",
        f"{avg_speed:.1f} km/h"
    )


with col4:

    peak_hour = (
        df.groupby("hour")["vehicle_count"]
        .mean()
        .idxmax()
    )

    st.metric(
        "⏰ Peak Traffic Hour",
        f"{int(peak_hour)}:00"
    )


st.divider()


# ============================================================
# TRAFFIC PREDICTION SECTION
# ============================================================

st.markdown(
    '<div class="section-title">🔮 Traffic Prediction</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter the traffic information below."
)

left_col, right_col = st.columns(2)


# ============================================================
# LEFT INPUTS
# ============================================================

with left_col:

    vehicle_count = st.number_input(
        "🚗 Vehicle Count",
        min_value=0,
        max_value=5000,
        value=500,
        step=10
    )

    average_speed = st.number_input(
        "⚡ Average Speed (km/h)",
        min_value=0.0,
        max_value=150.0,
        value=30.0,
        step=1.0
    )

    traffic_density = st.selectbox(
        "📊 Traffic Density",
        [
            "Low",
            "Medium",
            "High"
        ]
    )


# ============================================================
# RIGHT INPUTS
# ============================================================

with right_col:

    hour = st.slider(
        "🕐 Hour of Day",
        min_value=0,
        max_value=23,
        value=18
    )

    day_of_week = st.selectbox(
        "📅 Day of Week",
        [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]
    )

    road_type = st.selectbox(
        "🛣️ Road Type",
        [
            "Urban",
            "Highway"
        ]
    )


st.write("")


# ============================================================
# PREDICTION BUTTON
# ============================================================

predict_button = st.button(
    "🔮 PREDICT TRAFFIC",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    try:

        prediction, confidence = predict_traffic(
            vehicle_count,
            average_speed,
            traffic_density,
            hour,
            day_of_week,
            road_type
        )

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '🤖 Machine Learning Result'
            '</div>',
            unsafe_allow_html=True
        )

        st.write("")


        result_col1, result_col2 = st.columns(2)


        # ----------------------------------------------------
        # TRAFFIC RESULT
        # ----------------------------------------------------

        with result_col1:

            if prediction == "Low":

                st.success(
                    f"🟢 TRAFFIC LEVEL: "
                    f"{prediction.upper()}"
                )

            elif prediction == "Medium":

                st.warning(
                    f"🟡 TRAFFIC LEVEL: "
                    f"{prediction.upper()}"
                )

            elif prediction == "High":

                st.error(
                    f"🔴 TRAFFIC LEVEL: "
                    f"{prediction.upper()}"
                )

            else:

                st.info(
                    f"Traffic Level: "
                    f"{prediction.upper()}"
                )


        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        with result_col2:

            st.metric(
                "🎯 Prediction Confidence",
                f"{confidence:.2f}%"
            )


        st.write("")


        # ----------------------------------------------------
        # PREDICTION DETAILS
        # ----------------------------------------------------

        st.subheader("📋 Prediction Details")

        detail1, detail2, detail3 = st.columns(3)


        with detail1:

            st.write(
                f"🚗 **Vehicles:** "
                f"{vehicle_count}"
            )

            st.write(
                f"⚡ **Speed:** "
                f"{average_speed} km/h"
            )


        with detail2:

            st.write(
                f"📊 **Density:** "
                f"{traffic_density}"
            )

            st.write(
                f"🕐 **Time:** "
                f"{hour}:00"
            )


        with detail3:

            st.write(
                f"📅 **Day:** "
                f"{day_of_week}"
            )

            st.write(
                f"🛣️ **Road:** "
                f"{road_type}"
            )


        # ----------------------------------------------------
        # RECOMMENDATION
        # ----------------------------------------------------

        st.subheader("💡 Traffic Recommendation")


        if prediction == "Low":

            st.success(
                "Traffic flow is smooth. "
                "Normal traffic monitoring is sufficient."
            )

        elif prediction == "Medium":

            st.warning(
                "Moderate congestion detected. "
                "Traffic monitoring is recommended."
            )

        elif prediction == "High":

            st.error(
                "Heavy congestion detected. "
                "Traffic management or signal optimization "
                "may be required."
            )


    except FileNotFoundError:

        st.error(
            "❌ ML model not found. "
            "Please train the model first using:"
        )

        st.code(
            r"..\venv\Scripts\python.exe src\train_model.py"
        )


    except Exception as error:

        st.error(
            f"❌ Prediction Error: {error}"
        )


# ============================================================
# TRAFFIC ANALYSIS
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '📈 Traffic Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


chart_col1, chart_col2 = st.columns(2)


# ============================================================
# CHART 1 - TRAFFIC DISTRIBUTION
# ============================================================

with chart_col1:

    st.subheader(
        "📊 Traffic Level Distribution"
    )

    traffic_counts = (
        df["traffic_level"]
        .value_counts()
    )

    fig1, ax1 = plt.subplots()

    ax1.bar(
        traffic_counts.index,
        traffic_counts.values
    )

    ax1.set_xlabel(
        "Traffic Level"
    )

    ax1.set_ylabel(
        "Number of Records"
    )

    ax1.set_title(
        "Traffic Level Distribution"
    )

    st.pyplot(
        fig1,
        use_container_width=True
    )

    plt.close(fig1)


# ============================================================
# CHART 2 - HOURLY TRAFFIC
# ============================================================

with chart_col2:

    st.subheader(
        "⏰ Traffic Flow by Hour"
    )

    hourly_data = (
        df.groupby("hour")["vehicle_count"]
        .mean()
    )

    fig2, ax2 = plt.subplots()

    ax2.plot(
        hourly_data.index,
        hourly_data.values,
        marker="o"
    )

    ax2.set_xlabel(
        "Hour"
    )

    ax2.set_ylabel(
        "Average Vehicle Count"
    )

    ax2.set_title(
        "Average Vehicles by Hour"
    )

    ax2.grid(True)

    st.pyplot(
        fig2,
        use_container_width=True
    )

    plt.close(fig2)


# ============================================================
# VEHICLE ANALYSIS
# ============================================================

st.divider()

st.subheader(
    "🚗 Vehicle Count Analysis"
)

fig3, ax3 = plt.subplots()

ax3.plot(
    range(len(df)),
    df["vehicle_count"],
    marker="o"
)

ax3.set_xlabel(
    "Record Number"
)

ax3.set_ylabel(
    "Vehicle Count"
)

ax3.set_title(
    "Vehicle Count Pattern"
)

ax3.grid(True)

st.pyplot(
    fig3,
    use_container_width=True
)

plt.close(fig3)


# ============================================================
# DATASET
# ============================================================

st.divider()

st.subheader(
    "📋 Traffic Dataset"
)

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center">

    🚦 <b>Flowora AI</b>

    <br>

    Intelligent Traffic Flow Analysis and
    Congestion Prediction System

    <br><br>

    <small>
    Developed using Python • Pandas • Scikit-learn •
    Random Forest • Streamlit
    </small>

    </div>
    """,
    unsafe_allow_html=True
)