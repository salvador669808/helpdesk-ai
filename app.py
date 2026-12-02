from pathlib import Path
from io import StringIO
import hashlib

import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# App configuration
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="💬",
    layout="centered",
)

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner machine learning app that "
    "categorizes support requests into Technology, Billing, "
    "or Account Access. It learns from fictional examples "
    "and predicts the category that best matches a new request."
)

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may "
    "still receive a category."
)


# --------------------------------------------------
# Dataset location and validation
# --------------------------------------------------

DATA_PATH = Path(__file__).resolve().parent / "tickets.csv"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30,
}

EXPECTED_COLUMNS = {"request", "category"}


def validate_dataset(data):
    """Validate the dataset before training the model."""

    if not EXPECTED_COLUMNS.issubset(data.columns):
        return (
            False,
            "The CSV must contain columns named "
            "'request' and 'category'.",
        )

    # Work with the required columns without modifying the file.
    data = data[["request", "category"]].copy()

    if data.isna().any().any():
        return (
            False,
            "The CSV contains missing values. Please correct "
            "the dataset and try again.",
        )

    # Convert values to strings for reliable blank-value checks.
    for column in ["request", "category"]:
        if not data[column].map(
            lambda value: isinstance(value, str)
        ).all():
            return (
                False,
                f"The '{column}' column must contain text values.",
            )

        if data[column].str.strip().eq("").any():
            return (
                False,
                f"The '{column}' column contains blank values.",
            )

    if len(data) != 90:
        return (
            False,
            f"The dataset must contain exactly 90 requests. "
            f"Currently found: {len(data)}.",
        )

    counts = data["category"].value_counts().to_dict()

    if counts != EXPECTED_COUNTS:
        return (
            False,
            "The dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests.",
        )

    return True, data


# --------------------------------------------------
# Cached training and evaluation
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def train_and_evaluate(csv_contents):
    """
    Train and evaluate the model using CSV contents as
    the cache input. Changes to the CSV invalidate the cache.
    """

    data = pd.read_csv(StringIO(csv_contents))

    valid, result = validate_dataset(data)

    if not valid:
        return {
            "valid": False,
            "error": result,
        }

    data = result

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    # Fit the model on training data only.
    model.fit(X_train, y_train)

    # Evaluate on the held-out test data.
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return {
        "valid": True,
        "model": model,
        "counts": data["category"].value_counts().to_dict(),
        "accuracy": float(accuracy),
        "test_examples": len(X_test),
        "training_examples": len(X_train),
    }


# --------------------------------------------------
# Load existing CSV
# --------------------------------------------------

if not DATA_PATH.is_file():
    st.error(
        "I couldn't find tickets.csv. Please place your "
        "existing tickets.csv file in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_PATH.read_text(encoding="utf-8-sig")
    csv_hash = hashlib.sha256(
        csv_contents.encode("utf-8")
    ).hexdigest()

    results = train_and_evaluate(csv_contents)

except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as error:
    st.error(
        "The CSV could not be loaded or processed. "
        "Please check that tickets.csv is a valid CSV file "
        "with request and category columns."
    )
    st.stop()

if not results["valid"]:
    st.error(
        "Your dataset needs a small correction before the "
        "AI can start: " + results["error"]
    )
    st.stop()


# --------------------------------------------------
# Dataset overview
# --------------------------------------------------

st.header("Dataset Overview")

st.write(
    "The model learns from labeled fictional support requests."
)

counts = results["counts"]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Technology", counts["Technology"])

with col2:
    st.metric("Billing", counts["Billing"])

with col3:
    st.metric("Account Access", counts["Account Access"])

st.caption(
    f"Dataset fingerprint: {csv_hash[:12]} · "
    "Used to identify the current CSV contents."
)


# --------------------------------------------------
# Model evaluation
# --------------------------------------------------

st.header("Model Performance")

metric1, metric2 = st.columns(2)

with metric1:
    st.metric(
        "Test Accuracy",
        f"{results['accuracy']:.1%}",
    )

with metric2:
    st.metric(
        "Test Examples",
        results["test_examples"],
    )

st.write(
    f"The model trained on {results['training_examples']} "
    f"requests and was evaluated on {results['test_examples']} "
    "separate test requests."
)

st.caption(
    "Accuracy measures how often the model correctly classified "
    "the fictional test examples. It does not measure confidence "
    "in an individual prediction, guarantee future performance, "
    "or establish how well the model handles real support requests."
)


# --------------------------------------------------
# Request classification interface
# --------------------------------------------------

st.header("Classify a Support Request")

st.write(
    "Describe the issue in the box below, then click "
    "'Classify Request' to predict its category."
)

with st.form("classification_form"):
    user_request = st.text_area(
        "Enter the support request",
        height=180,
        placeholder=(
            "Example: My laptop keeps freezing when I open "
            "multiple applications."
        ),
    )

    classify_button = st.form_submit_button(
        "Classify Request",
        type="primary",
        use_container_width=True,
    )

if classify_button:
    cleaned_request = user_request.strip()

    if not cleaned_request:
        st.warning(
            "Please enter a support request before classifying it."
        )
    else:
        try:
            prediction = results["model"].predict(
                [cleaned_request]
            )[0]

            st.subheader("Predicted Category")

            if prediction == "Technology":
                st.success("Technology")

            elif prediction == "Billing":
                st.success("Billing")

            elif prediction == "Account Access":
                st.success("Account Access")

            else:
                st.write(prediction)

            st.caption(
                "This is a prediction, not a verified diagnosis. "
                "Review the request before taking action."
            )

        except (ValueError, TypeError):
            st.error(
                "Sorry, the request could not be classified. "
                "Please try describing the issue differently."
            )


# --------------------------------------------------
# Example requests
# --------------------------------------------------

st.header("Example Requests")

st.write(
    "Try these fictional examples to see how the classifier works."
)

examples = [
    (
        "Technology",
        "My computer freezes whenever I open several applications.",
    ),
    (
        "Billing",
        "I was charged twice for the same monthly subscription.",
    ),
    (
        "Account Access",
        "I forgot my password and cannot sign in.",
    ),
]

for category, request in examples:
    with st.container(border=True):
        st.write(f"**{category} example**")
        st.write(request)

        if st.button(
            f"Try this request",
            key=f"example_{category}",
            use_container_width=True,
        ):
            st.session_state["example_request"] = request
            st.rerun()


# --------------------------------------------------
# How it works
# --------------------------------------------------

st.header("How It Works")

st.markdown(
    """
    1. **Load the data:** The app reads the existing
       `tickets.csv` file and checks its structure and labels.

    2. **Split the dataset:** Scikit-learn divides the 90
       fictional requests into 72 training examples and
       18 test examples, preserving category proportions.

    3. **Convert text into features:** `TfidfVectorizer`
       converts words and two-word phrases into numerical
       features that a machine learning model can use.

    4. **Train the classifier:** `LogisticRegression`
       learns patterns connecting request text to categories.
       Training uses only the training split.

    5. **Evaluate the model:** Accuracy is calculated using
       the separate test split.

    6. **Classify new requests:** The trained pipeline predicts
       a category for the text entered by the user.
    """
)

st.caption(
    "Privacy: Requests entered in this app are processed "
    "locally by the application. This code does not save "
    "submitted requests or send them to external services."
)
