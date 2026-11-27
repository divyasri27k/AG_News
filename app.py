
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Import original preprocessing function
# Required to load the saved model pipeline
from text_utils import clean_text


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="News Intelligence Dashboard",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. PROFESSIONAL CSS DESIGN
# =========================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F4F7FB;
    font-family: 'Inter', sans-serif;
}

/* Main content */
.main .block-container {
    max-width: 1200px;
    padding: 2rem 2.2rem;
    margin: auto;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #14243A;
    min-width: 260px;
    max-width: 260px;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] h1 {
    font-size: 25px !important;
    font-weight: 750;
}

[data-testid="stSidebar"] h3 {
    font-size: 14px !important;
}

/* Main heading */
.main-title {
    font-size: 30px;
    font-weight: 750;
    color: #172B4D;
    letter-spacing: -0.6px;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748B;
    font-size: 14px;
    margin-bottom: 25px;
}

/* Section headings */
.stMain h2 {
    font-size: 22px !important;
    color: #172B4D;
    font-weight: 650;
}

.stMain h3 {
    font-size: 18px !important;
    color: #263B59;
}

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    padding: 17px 18px;
    min-height: 105px;
    border-radius: 11px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(15,23,42,0.04);
}

.metric-title {
    color: #64748B;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.4px;
}

.metric-value {
    color: #2563EB;
    font-size: 26px;
    font-weight: 750;
    margin-top: 9px;
}

/* Information cards */
.section-card {
    background: #FFFFFF;
    padding: 20px;
    min-height: 190px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(15,23,42,0.04);
    line-height: 1.65;
    font-size: 14px;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    border-radius: 8px;
    min-height: 40px;
    font-size: 14px;
    font-weight: 600;
    border: 1px solid #DCE3ED;
    transition: 0.2s ease;
}

.stButton > button[kind="primary"] {
    background-color: #2563EB;
    border-color: #2563EB;
    color: white;
}

.stButton > button:hover {
    border-color: #2563EB;
}

/* Text input */
.stTextArea textarea {
    border-radius: 9px;
    border: 1px solid #CBD5E1;
    font-size: 14px;
    background: #FFFFFF;
}

/* Footer */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 12px;
    padding: 20px;
}

/* Dividers */
hr {
    border-color: #E2E8F0;
}

/* Responsive design */
@media (max-width: 768px) {

    .main .block-container {
        padding: 1rem;
    }

    .main-title {
        font-size: 23px;
    }

    .metric-value {
        font-size: 21px;
    }

    .metric-card {
        padding: 12px;
        min-height: 90px;
    }

    .section-card {
        min-height: auto;
    }

}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

MODEL_PATH = Path(__file__).parent / "best_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()

except Exception as e:
    st.error("Unable to load the trained model.")
    st.exception(e)
    st.stop()


# =========================================================
# 4. SAMPLE NEWS ARTICLES
# =========================================================

samples = {
    "Technology News": (
        "A leading technology company announced a new "
        "artificial intelligence platform designed to "
        "improve cloud computing and digital services."
    ),

    "Sports News": (
        "The national cricket team secured a thrilling "
        "victory in the international tournament after "
        "an outstanding performance by its players."
    ),

    "Business News": (
        "Global financial markets recorded significant "
        "changes as investors reacted to new economic "
        "policies and corporate earnings reports."
    ),

    "World News": (
        "International leaders met to discuss global "
        "security, diplomatic relations and economic "
        "cooperation between countries."
    )
}


# =========================================================
# 5. SESSION STATE CALLBACKS
# =========================================================

def load_sample():
    choice = st.session_state.sample_choice

    if choice in samples:
        st.session_state.news_input = samples[choice]


def clear_text():
    st.session_state.news_input = ""


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("# 📰 NEWS AI")

    st.markdown(
        "<p style='color:#94A3B8;font-size:12px;"
        "letter-spacing:1px;'>INTELLIGENCE DASHBOARD</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Select Page",
        [
            "Dashboard",
            "News Prediction",
            "Model Insights",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### MODEL STATUS")

    st.success("Model Loaded Successfully")

    st.markdown("### MODEL INFORMATION")

    st.write("**Algorithm:** Naive Bayes")
    st.write("**Vectorizer:** CountVectorizer")
    st.write("**Classes:** 4")
    st.write("**Accuracy:** 89.34%")

    st.divider()

    st.markdown(
        "<p style='color:#94A3B8;font-size:12px;'>"
        "NEWS INTELLIGENCE v1.0<br>"
        "Powered by Python & Streamlit"
        "</p>",
        unsafe_allow_html=True
    )


# =========================================================
# 7. DASHBOARD PAGE
# =========================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">'
        'News Intelligence Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'AI-powered news text classification system'
        '</div>',
        unsafe_allow_html=True
    )

    # Dashboard metrics

    c1, c2, c3, c4 = st.columns(4, gap="medium")

    metrics = [
        ("TOTAL ARTICLES", "7,600"),
        ("MODEL ACCURACY", "89.34%"),
        ("NEWS CATEGORIES", "4"),
        ("TRAINING RECORDS", "6,080")
    ]

    for col, (label, value) in zip(
        [c1, c2, c3, c4], metrics
    ):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")

    st.subheader("Project Overview")

    left, right = st.columns(2, gap="medium")

    with left:

        st.markdown("""
        <div class="section-card">

        <h3>🎯 Project Objective</h3>

        This application uses Natural Language Processing
        and Machine Learning to classify news articles
        into four categories based on their text content.

        <br><br>

        <b>Key Features</b>

        <ul>
            <li>Automatic text preprocessing</li>
            <li>News category prediction</li>
            <li>Probability visualization</li>
            <li>Interactive prediction interface</li>
        </ul>

        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("""
        <div class="section-card">

        <h3>🤖 Selected Machine Learning Model</h3>

        <h2 style="color:#2563EB;">
        Multinomial Naive Bayes
        </h2>

        <b>Feature Extraction:</b> CountVectorizer

        <br><br>

        <b>Test Accuracy:</b> 89.34%

        <br><br>

        <b>Weighted F1-score:</b> 89.29%

        <br><br>

        <b>Training Dataset:</b> 6,080 records

        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.subheader("Dataset Class Distribution")

    class_df = pd.DataFrame({
        "Category": [
            "Class 0",
            "Class 1",
            "Class 2",
            "Class 3"
        ],
        "Articles": [1900, 1900, 1900, 1900]
    })

    st.bar_chart(
        class_df.set_index("Category")
    )

    st.info(
        "Navigate to News Prediction to classify a new article."
    )


# =========================================================
# 8. NEWS PREDICTION PAGE
# =========================================================

elif page == "News Prediction":

    st.markdown(
        '<div class="main-title">'
        'News Category Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Enter a news article and let the ML model '
        'predict its category.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # Sample article selection

    st.subheader("Try a Sample Article")

    st.selectbox(
        "Choose an example",
        ["Select an example"] + list(samples.keys()),
        key="sample_choice"
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        st.button(
            "📄 Load Sample",
            on_click=load_sample,
            use_container_width=True
        )

    with col2:

        st.button(
            "🗑 Clear Text",
            on_click=clear_text,
            use_container_width=True
        )

    st.write("")

    # News input

    st.subheader("Enter News Article")

    news_text = st.text_area(
        "Paste or type your news article below:",
        height=220,
        placeholder="Paste your complete news article here...",
        key="news_input"
    )

    st.caption(
        f"Characters entered: {len(news_text)}"
    )

    # Prediction button

    predict_button = st.button(
        "🔍 Analyze News Article",
        type="primary",
        use_container_width=True
    )

    # Prediction logic

    if predict_button:

        if not news_text.strip():

            st.warning(
                "Please enter a news article before predicting."
            )

        else:

            with st.spinner("Analyzing news article..."):

                prediction = model.predict([news_text])[0]

                probabilities = model.predict_proba(
                    [news_text]
                )[0]

                classes = model.classes_

            st.divider()

            st.subheader("Prediction Results")

            result_col1, result_col2 = st.columns(2)

            confidence = max(probabilities) * 100

            with result_col1:

                st.success("Prediction completed successfully")

                st.markdown(
                    f"## 🏷️ Category {prediction}"
                )

            with result_col2:

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

            # Probability table

            st.subheader("Category Probability Analysis")

            probability_df = pd.DataFrame({
                "Category": [
                    f"Category {c}" for c in classes
                ],
                "Probability": probabilities
            })

            probability_df = probability_df.sort_values(
                by="Probability",
                ascending=False
            )

            # Probability chart

            chart_col, table_col = st.columns(
                [1.3, 1],
                gap="large"
            )

            with chart_col:

                st.markdown("#### Probability Chart")

                st.bar_chart(
                    probability_df.set_index("Category")
                )

            with table_col:

                st.markdown("#### Probability Details")

                st.dataframe(
                    probability_df.style.format({
                        "Probability": "{:.2%}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

            # Download report

            report = pd.DataFrame([{
                "Input Text": news_text,
                "Predicted Category": prediction,
                "Confidence": confidence
            }])

            st.download_button(
                "⬇ Download Prediction Report",
                data=report.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="news_prediction.csv",
                mime="text/csv",
                use_container_width=True
            )


# =========================================================
# 9. MODEL INSIGHTS PAGE
# =========================================================

elif page == "Model Insights":

    st.markdown(
        '<div class="main-title">'
        'Model Performance Insights</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Evaluation and comparison of machine learning models'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Model Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Count + Naive Bayes",
            "TF-IDF + Naive Bayes",
            "TF-IDF + Logistic Regression",
            "Count + Logistic Regression"
        ],

        "Accuracy": [
            0.8934,
            0.8882,
            0.8816,
            0.8717
        ],

        "F1 Score": [
            0.8929,
            0.8876,
            0.8810,
            0.8711
        ]
    })

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.2%}",
            "F1 Score": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Model Accuracy Comparison")

    st.bar_chart(
        comparison.set_index("Model")["Accuracy"]
    )

    st.subheader("Selected Model")

    st.success(
        "CountVectorizer + Multinomial Naive Bayes"
    )

    st.write(
        "The selected model achieved the highest "
        "accuracy and weighted F1-score among the "
        "four evaluated model combinations."
    )

    st.info(
        "Evaluation values are based on the held-out "
        "test dataset."
    )


# =========================================================
# 10. ABOUT PROJECT PAGE
# =========================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">'
        'About This Project</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Project information, dataset and technologies'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("📰 News Text Classification")

    st.write("""
    This project demonstrates an end-to-end Natural
    Language Processing and Machine Learning workflow.

    The application accepts new news article text and
    predicts its category using a trained classification
    pipeline.
    """)

    st.subheader("Dataset Information")

    dataset_info = pd.DataFrame({
        "Parameter": [
            "Total Records",
            "Input Feature",
            "Target Feature",
            "Number of Classes",
            "Missing Values",
            "Duplicate Records"
        ],

        "Value": [
            "7,600",
            "text",
            "label",
            "4",
            "0",
            "0"
        ]
    })

    st.dataframe(
        dataset_info,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "Pandas and NumPy",
        "Scikit-learn",
        "CountVectorizer",
        "Multinomial Naive Bayes",
        "Joblib",
        "Streamlit"
    ]

    cols = st.columns(3)

    for i, tech in enumerate(technologies):

        with cols[i % 3]:

            st.info(f"✓ {tech}")

    st.subheader("Machine Learning Workflow")

    workflow = [
        "Dataset Understanding",
        "Text Preprocessing",
        "Text Vectorization",
        "Model Training",
        "Model Evaluation",
        "Model Export",
        "Streamlit Deployment"
    ]

    for i, step in enumerate(workflow, 1):

        st.write(f"**{i}.** {step}")

    st.divider()

    st.success(
        "Selected model test accuracy: 89.34%"
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.markdown("""
<div class="footer">

    <b>NEWS INTELLIGENCE DASHBOARD</b>

    <br>

    Machine Learning | Natural Language Processing

    <br>

    Developed using Python, Scikit-learn and Streamlit

</div>
""", unsafe_allow_html=True)
