import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


st.set_page_config(
    page_title="PhonePrice AI | Used Smartphone Estimator",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------- Dataset and machine-learning helpers ----------
FEATURE_COLUMNS = ["Phone Age (years)", "Storage (GB)"]
TARGET_COLUMN = "Selling Price (INR)"
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]
STORAGE_OPTIONS = [32, 64, 128, 256, 512]


def create_synthetic_dataset(number_of_rows: int = 60) -> pd.DataFrame:
    """Create repeatable synthetic demonstration data for the first run."""
    random_generator = np.random.default_rng(42)
    ages = random_generator.uniform(0.2, 6.0, number_of_rows).round(1)
    storage = random_generator.choice(STORAGE_OPTIONS, number_of_rows)
    noise = random_generator.normal(0, 1800, number_of_rows)
    prices = 52000 - (ages * 5200) + (storage * 42) + noise

    return pd.DataFrame(
        {
            "Phone Age (years)": ages,
            "Storage (GB)": storage,
            "Selling Price (INR)": np.maximum(prices, 6500).round().astype(int),
        }
    )


def clean_uploaded_dataset(uploaded_file) -> tuple[pd.DataFrame | None, list[str]]:
    """Read and validate a user CSV, returning cleaned data and messages."""
    messages: list[str] = []
    try:
        uploaded_data = pd.read_csv(uploaded_file)
    except Exception as error:
        return None, [f"Could not read the CSV file: {error}"]

    # Match column names case-insensitively and accept beginner-friendly aliases.
    normalized_columns = {str(column).strip().lower(): column for column in uploaded_data.columns}
    aliases = {
        "phone age (years)": ["phone age (years)", "phone age", "age", "age (years)"],
        "storage (gb)": ["storage (gb)", "storage", "storage capacity", "storage gb"],
        "selling price (inr)": ["selling price (inr)", "selling price", "price", "selling_price"],
    }
    selected_columns = []
    for expected_name, possible_names in aliases.items():
        matching_name = next((normalized_columns[name] for name in possible_names if name in normalized_columns), None)
        if matching_name is None:
            return None, [f"Missing required column for '{expected_name}'."]
        selected_columns.append(matching_name)

    cleaned = uploaded_data[selected_columns].copy()
    cleaned.columns = REQUIRED_COLUMNS
    for column in REQUIRED_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    invalid_row_count = int(cleaned.isna().any(axis=1).sum())
    if invalid_row_count:
        cleaned = cleaned.dropna()
        messages.append(f"Removed {invalid_row_count} row(s) with missing or invalid numeric values.")

    before_range_filter = len(cleaned)
    cleaned = cleaned[
        (cleaned["Phone Age (years)"] >= 0)
        & (cleaned["Phone Age (years)"] <= 20)
        & (cleaned["Storage (GB)"].isin(STORAGE_OPTIONS))
        & (cleaned[TARGET_COLUMN] > 0)
    ].copy()
    removed_by_range = before_range_filter - len(cleaned)
    if removed_by_range:
        messages.append(f"Removed {removed_by_range} row(s) outside valid age, storage, or price ranges.")

    if len(cleaned) < 8:
        return None, messages + ["At least 8 valid rows are needed to train and evaluate the models."]

    cleaned["Storage (GB)"] = cleaned["Storage (GB)"].astype(int)
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].round().astype(int)
    return cleaned.reset_index(drop=True), messages


def train_models(dataset: pd.DataFrame) -> dict:
    """Train both requested models using the exact same train/test split."""
    features = dataset[FEATURE_COLUMNS]
    target = dataset[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    sklearn_model = LinearRegression()
    sklearn_model.fit(x_train, y_train)
    sklearn_predictions = sklearn_model.predict(x_test)

    # NumPy least squares: [1, age, storage] makes coefficient 0 the intercept.
    x_train_numpy = np.column_stack([np.ones(len(x_train)), x_train.to_numpy()])
    numpy_coefficients, _, _, _ = np.linalg.lstsq(x_train_numpy, y_train.to_numpy(), rcond=None)
    x_test_numpy = np.column_stack([np.ones(len(x_test)), x_test.to_numpy()])
    numpy_predictions = x_test_numpy @ numpy_coefficients

    return {
        "sklearn_model": sklearn_model,
        "numpy_coefficients": numpy_coefficients,
        "x_test": x_test,
        "y_test": y_test,
        "sklearn_predictions": sklearn_predictions,
        "numpy_predictions": numpy_predictions,
        "sklearn_mae": mean_absolute_error(y_test, sklearn_predictions),
        "numpy_mae": mean_absolute_error(y_test, numpy_predictions),
        "sklearn_r2": r2_score(y_test, sklearn_predictions),
        "numpy_r2": r2_score(y_test, numpy_predictions),
    }


def active_dataset() -> tuple[pd.DataFrame, str, list[str]]:
    """Return the uploaded dataset when available, otherwise synthetic data."""
    if "active_dataset" not in st.session_state:
        st.session_state["active_dataset"] = create_synthetic_dataset()
        st.session_state["dataset_source"] = "Synthetic demonstration data"
        st.session_state["dataset_messages"] = []
    return (
        st.session_state["active_dataset"],
        st.session_state.get("dataset_source", "Synthetic demonstration data"),
        st.session_state.get("dataset_messages", []),
    )


def train_active_models() -> tuple[pd.DataFrame, str, list[str], dict]:
    dataset, source, messages = active_dataset()
    return dataset, source, messages, train_models(dataset)


def format_inr(value: float) -> str:
    """Format a numeric value as a rounded Indian Rupee amount."""
    return f"₹{max(0, round(float(value))):,}"


# ---------- Styling ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
    :root { --ink:#10233f; --muted:#6b7b93; --blue:#2563eb; --green:#0d9f6e; --green-soft:#e8f8f1; --border:#e5ebf4; }
    .stApp { background:#f7faff; color:var(--ink); font-family:'DM Sans',sans-serif; }
    [data-testid="stHeader"] { background:rgba(247,250,255,.85); }
    [data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--border); }
    [data-testid="stSidebar"] > div:first-child { padding:1.7rem 1.15rem; }
    .block-container { padding:2.1rem 3.2rem 3rem; max-width:1500px; }
    h1,h2,h3,h4 { font-family:'Manrope',sans-serif; color:var(--ink); letter-spacing:-.035em; }
    h1 { font-size:2.4rem; margin-bottom:.3rem; } h2 { font-size:1.45rem; } h3 { font-size:1.02rem; letter-spacing:-.015em; }
    p { color:var(--muted); } .brand { padding:.3rem .4rem 1.8rem; }
    .brand-mark { display:inline-flex; align-items:center; justify-content:center; width:40px; height:40px; border-radius:13px; background:linear-gradient(135deg,#2563eb,#0d9f6e); color:#fff; font-size:21px; margin-right:10px; box-shadow:0 8px 18px rgba(37,99,235,.2); }
    .brand-name { font:800 1.08rem 'Manrope'; color:var(--ink); vertical-align:middle; } .brand-caption { margin:10px 0 0 2px; font-size:.73rem; color:#8a98ac; }
    .eyebrow { color:var(--blue); font-size:.74rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; margin-bottom:.55rem; }
    .subtitle { font-size:1.02rem; color:var(--muted); margin-bottom:1.8rem; }
    .hero { background:linear-gradient(110deg,#eff6ff 0%,#fff 72%); border:1px solid #dce9ff; border-radius:22px; padding:1.55rem 1.8rem; margin:.2rem 0 1.7rem; }
    .hero p { max-width:680px; margin-bottom:0; line-height:1.65; }
    .metric-card,.panel { background:#fff; border:1px solid var(--border); border-radius:18px; box-shadow:0 8px 24px rgba(31,64,112,.045); }
    .metric-card { padding:1.25rem 1.3rem; min-height:125px; } .metric-label { color:var(--muted); font-size:.82rem; font-weight:600; }
    .metric-value { color:var(--ink); font:800 1.72rem 'Manrope'; margin:.45rem 0 .2rem; } .metric-note { color:var(--green); font-size:.76rem; font-weight:700; }
    .panel { padding:1.25rem 1.35rem; margin-bottom:1rem; } .panel-title { display:flex; align-items:center; justify-content:space-between; margin-bottom:.8rem; } .panel-title h3 { margin:0; }
    .method-card { border:1px solid var(--border); border-radius:16px; padding:1.05rem 1.15rem; background:#fbfdff; min-height:140px; } .method-card.green { border-color:#ccefe0; background:#f4fcf8; }
    .method-name { font-size:.76rem; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; } .method-price { font:800 1.6rem 'Manrope'; color:var(--ink); margin-top:.55rem; } .method-detail { font-size:.78rem; color:var(--muted); margin-top:.4rem; }
    .tag { display:inline-block; border-radius:99px; padding:.25rem .55rem; background:var(--green-soft); color:var(--green); font-size:.7rem; font-weight:700; }
    .section-gap { height:.35rem; } [data-testid="stMetric"] { background:#fff; border:1px solid var(--border); padding:1rem; border-radius:16px; }
    .stButton > button { border-radius:11px; border:0; background:linear-gradient(135deg,#2563eb,#1d4ed8); color:#fff; font-weight:700; padding:.65rem 1rem; box-shadow:0 8px 18px rgba(37,99,235,.2); }
    .stButton > button:hover { background:#173f9e; color:#fff; border:0; } .stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"] > div { border-radius:10px; border-color:#dfe7f2; }
    .stDataFrame { border:1px solid var(--border); border-radius:12px; overflow:hidden; } .sidebar-footer { position:fixed; bottom:20px; color:#9aa7b8; font-size:.72rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="subtitle">{subtitle}</div>', unsafe_allow_html=True)


# ---------- Sidebar navigation ----------
with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark">📱</span><span class="brand-name">PhonePrice AI</span><div class="brand-caption">Used smartphone intelligence</div></div>',
        unsafe_allow_html=True,
    )
    st.caption("WORKSPACE")
    page = st.radio("Navigate", ["Home", "Price Estimator", "Model Comparison", "Dataset", "Performance"], label_visibility="collapsed")
    st.markdown('<div class="sidebar-footer">ML prototype · v2.0</div>', unsafe_allow_html=True)


dataset, source, dataset_messages, results = train_active_models()


# ---------- Pages ----------
if page == "Home":
    page_header("OVERVIEW", "Smart pricing, made simple.", "Estimate a fair second-hand smartphone price in seconds.")
    st.markdown(
        '<div class="hero"><div class="eyebrow">PHONEPRICE AI</div><h2>Make every used-phone deal a confident one.</h2><p>PhonePrice AI learns from the active sales dataset and produces explainable price estimates using two independent least-squares implementations.</p></div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(3, gap="medium")
    with cols[0]: metric_card("Total Phone Records", f"{len(dataset):,}", source)
    with cols[1]: metric_card("Prediction Models", "2", "Trained on the same data")
    with cols[2]: metric_card("Average Selling Price", format_inr(dataset[TARGET_COLUMN].mean()), "Active dataset average")
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    left, right = st.columns([1.25, 1], gap="medium")
    with left:
        st.markdown('<div class="panel"><div class="panel-title"><h3>How it works</h3><span class="tag">Real training pipeline</span></div>', unsafe_allow_html=True)
        st.markdown("**01  Add phone details**  \nEnter phone age and storage capacity.\n\n**02  Compare estimates**  \nReview Scikit-learn and NumPy predictions.\n\n**03  Check model health**  \nUse MAE, R², and validation charts to understand accuracy.")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><div class="panel-title"><h3>Average price by storage</h3><span class="tag">Active dataset</span></div>', unsafe_allow_html=True)
        storage_summary = dataset.groupby("Storage (GB)")[TARGET_COLUMN].mean().round().rename("Average price")
        st.bar_chart(storage_summary, color="#2563eb", height=220)
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "Price Estimator":
    page_header("ESTIMATOR", "Find a fair phone price.", "Enter a few details to generate predictions from both trained models.")
    form_col, result_col = st.columns([.9, 1.35], gap="large")
    with form_col:
        st.markdown('<div class="panel"><div class="panel-title"><h3>Phone details</h3><span class="tag">Live model</span></div>', unsafe_allow_html=True)
        age = st.number_input("Phone age (years)", min_value=0.0, max_value=20.0, value=2.0, step=0.1)
        storage = st.selectbox("Storage capacity", STORAGE_OPTIONS, index=2, format_func=lambda value: f"{value}GB")
        st.caption(f"Models are trained from: {source}")
        calculate = st.button("Calculate Estimated Price", width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)
    with result_col:
        # Keep both model inputs in the same feature order used during training.
        input_features = pd.DataFrame([[float(age), float(storage)]], columns=FEATURE_COLUMNS)
        sklearn_raw_prediction = results["sklearn_model"].predict(input_features)
        sklearn_prediction = float(np.asarray(sklearn_raw_prediction).reshape(-1).item())

        # NumPy expects [intercept, age, storage]. The matrix multiplication
        # returns a one-element array, so .item() safely extracts its scalar.
        numpy_coefficients = np.asarray(results["numpy_coefficients"], dtype=float).reshape(-1)
        numpy_input = np.array([[1.0, float(age), float(storage)]], dtype=float)
        numpy_raw_prediction = numpy_input @ numpy_coefficients
        numpy_prediction = float(np.asarray(numpy_raw_prediction).reshape(-1).item())
        prediction_difference = abs(sklearn_prediction - numpy_prediction)
        average_prediction = (sklearn_prediction + numpy_prediction) / 2
        if calculate:
            st.session_state["last_estimate"] = {"sklearn": sklearn_prediction, "numpy": numpy_prediction, "difference": prediction_difference, "average": average_prediction}
        estimate = st.session_state.get("last_estimate", {"sklearn": sklearn_prediction, "numpy": numpy_prediction, "difference": prediction_difference, "average": average_prediction})
        st.markdown(f'<div class="panel"><div class="eyebrow">AVERAGE ESTIMATED VALUE</div><div style="font:800 2.5rem Manrope;color:#10233f">{format_inr(estimate["average"])}</div><p style="margin:0">Average of both independently calculated predictions.</p></div>', unsafe_allow_html=True)
        a, b = st.columns(2, gap="medium")
        with a:
            st.markdown(f'<div class="method-card"><div class="method-name">Scikit-learn LinearRegression</div><div class="method-price">{format_inr(estimate["sklearn"])}</div><div class="method-detail">Prediction from the trained model</div></div>', unsafe_allow_html=True)
        with b:
            st.markdown(f'<div class="method-card green"><div class="method-name">NumPy np.linalg.lstsq</div><div class="method-price">{format_inr(estimate["numpy"])}</div><div class="method-detail">Independent least-squares prediction</div></div>', unsafe_allow_html=True)
        st.info(f"Difference between predictions: {format_inr(estimate['difference'])}")

elif page == "Model Comparison":
    page_header("MODEL LAB", "Compare prediction methods.", "Both models use the same features, target, and training rows.")
    sklearn_model = results["sklearn_model"]
    numpy_coefficients = results["numpy_coefficients"]
    comparison = pd.DataFrame(
        {
            "Value": ["Intercept", "Phone Age coefficient", "Storage coefficient"],
            "Scikit-learn LinearRegression": [sklearn_model.intercept_, sklearn_model.coef_[0], sklearn_model.coef_[1]],
            "NumPy np.linalg.lstsq": [numpy_coefficients[0], numpy_coefficients[1], numpy_coefficients[2]],
            "Absolute difference": [abs(sklearn_model.intercept_ - numpy_coefficients[0]), abs(sklearn_model.coef_[0] - numpy_coefficients[1]), abs(sklearn_model.coef_[1] - numpy_coefficients[2])],
        }
    )
    left, right = st.columns([1.25, .85], gap="medium")
    with left:
        st.markdown('<div class="panel"><div class="panel-title"><h3>Learned coefficients</h3><span class="tag">Active training run</span></div>', unsafe_allow_html=True)
        st.dataframe(comparison.style.format({"Scikit-learn LinearRegression": "₹{:,.4f}", "NumPy np.linalg.lstsq": "₹{:,.4f}", "Absolute difference": "₹{:,.8f}"}), width="stretch", hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        prediction_difference = float(np.mean(np.abs(results["sklearn_predictions"] - results["numpy_predictions"])))
        st.markdown(f'<div class="panel"><div class="eyebrow">TEST-SET PREDICTION DIFFERENCE</div><div style="font:800 2.2rem Manrope;color:#0d9f6e">{format_inr(prediction_difference)}</div><p style="margin:0">Mean absolute difference between both methods on the same test rows.</p></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel"><h3>Why are they nearly identical?</h3><p>Scikit-learn LinearRegression and NumPy least squares solve the same ordinary least-squares problem. Scikit-learn separates the intercept internally, while NumPy receives an explicit column of ones. With the same rows and features, their coefficients should differ only by tiny floating-point rounding.</p></div>', unsafe_allow_html=True)

elif page == "Dataset":
    page_header("DATA LIBRARY", "Explore the sales dataset.", "Use the included synthetic demonstration data or upload your own CSV.")
    st.warning("The included rows are synthetic demonstration data. They do not represent actual market prices.")
    if dataset_messages:
        for message in dataset_messages:
            st.info(message)
    st.markdown(f'<div class="panel"><div class="panel-title"><h3>Active training data</h3><span class="tag">{source}</span></div>', unsafe_allow_html=True)
    st.dataframe(dataset, width="stretch", hide_index=True, column_config={TARGET_COLUMN: st.column_config.NumberColumn(format="₹%d")})
    st.markdown('</div>', unsafe_allow_html=True)
    upload_col, info_col = st.columns([1, 1], gap="medium")
    with upload_col:
        st.markdown('<div class="panel"><h3>Upload a CSV</h3><p>Upload a file with age, storage, and selling price columns.</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded_file is not None:
            validated_data, validation_messages = clean_uploaded_dataset(uploaded_file)
            if validated_data is None:
                st.error("Upload was not used for training because it did not contain enough valid data.")
                for message in validation_messages:
                    st.warning(message)
            else:
                st.session_state["active_dataset"] = validated_data
                st.session_state["dataset_source"] = "Uploaded CSV dataset"
                st.session_state["dataset_messages"] = validation_messages
                st.success(f"Loaded {len(validated_data):,} valid rows. Models will use this data on the next refresh.")
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    with info_col:
        st.markdown('<div class="panel"><h3>Accepted columns</h3><p>Use these names, or the simple aliases shown below:</p><span class="tag">Phone Age (years)</span> <span class="tag">Storage (GB)</span> <span class="tag">Selling Price (INR)</span><p style="margin-top:1rem">Aliases include <code>age</code>, <code>storage</code>, <code>selling price</code>, and <code>price</code>. Age must be 0–20, storage must be 32/64/128/256/512, and price must be positive.</p></div>', unsafe_allow_html=True)

elif page == "Performance":
    page_header("MODEL HEALTH", "Understand model performance.", "Evaluate both models on the same held-out test set.")
    metric_cols = st.columns(4, gap="medium")
    with metric_cols[0]: st.metric("Scikit-learn MAE", format_inr(results["sklearn_mae"]))
    with metric_cols[1]: st.metric("Scikit-learn R²", f"{results['sklearn_r2']:.3f}")
    with metric_cols[2]: st.metric("NumPy MAE", format_inr(results["numpy_mae"]))
    with metric_cols[3]: st.metric("NumPy R²", f"{results['numpy_r2']:.3f}")
    actual_vs_predicted = pd.DataFrame(
        {
            "Actual Price": results["y_test"].to_numpy(),
            "Scikit-learn Prediction": results["sklearn_predictions"],
            "NumPy Prediction": results["numpy_predictions"],
        },
        index=[f"Test row {index + 1}" for index in range(len(results["y_test"]))],
    )
    st.markdown('<div class="panel"><div class="panel-title"><h3>Actual versus predicted price</h3><span class="tag">20% held-out test set</span></div>', unsafe_allow_html=True)
    st.line_chart(actual_vs_predicted, color=["#10233f", "#2563eb", "#0d9f6e"], height=360)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel"><div class="panel-title"><h3>Prediction comparison</h3><span class="tag">Same test rows</span></div>', unsafe_allow_html=True)
    comparison_chart = pd.DataFrame({"Scikit-learn": results["sklearn_predictions"], "NumPy": results["numpy_predictions"]}, index=actual_vs_predicted.index)
    st.bar_chart(comparison_chart, color=["#2563eb", "#0d9f6e"], height=300)
    st.markdown('</div>', unsafe_allow_html=True)
