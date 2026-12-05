import base64
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from database.database import (
    create_table,
    save_prediction,
    get_predictions,
    clear_predictions,
)

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Vehicle Price Intelligence | Sri Lanka",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "cleaned_vehicle_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "used_vehicle_price_model.pkl"
IMAGE_PATH = BASE_DIR / "assets" / "luxury_hero.png"

FEATURES = [
    "Brand", "Model", "YOM", "Engine (cc)", "Gear",
    "Fuel Type", "Town", "Leasing", "AIR CONDITION",
    "POWER STEERING", "POWER MIRROR", "POWER WINDOW"
]

# =========================================================
# LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)

    required = FEATURES + ["Condition", "Price"]
    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    data["Condition"] = (
        data["Condition"].astype(str).str.strip().str.upper()
    )

    # USED VEHICLES ONLY
    data = data[data["Condition"] == "USED"].copy()

    data["Price"] = pd.to_numeric(data["Price"], errors="coerce")
    data["YOM"] = pd.to_numeric(data["YOM"], errors="coerce")
    data["Engine (cc)"] = pd.to_numeric(
        data["Engine (cc)"], errors="coerce"
    )

    return data


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    df = load_data()
    model = load_model()
    create_table()

except Exception as error:
    st.error(f"Application loading error: {error}")
    st.stop()


if df.empty:
    st.error("No USED vehicle records were found.")
    st.stop()


# =========================================================
# LOAD HERO IMAGE
# =========================================================

hero_image = ""

if IMAGE_PATH.exists():
    try:
        hero_image = base64.b64encode(
            IMAGE_PATH.read_bytes()
        ).decode("utf-8")
    except OSError:
        hero_image = ""


# =========================================================
# LUXURY BLACK AND GOLD DESIGN
# =========================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #080808;
        color: #f5f1e8;
    }

    /* HEADER SPACING FIX */
    .block-container {
        max-width: 1600px;
        padding-top: 3.5rem !important;
        padding-bottom: 3rem;
    }

    header[data-testid="stHeader"] {
        background: #111111;
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    h1, h2, h3, h4 {
        color: #f5f1e8 !important;
    }

    p, label {
        color: #e9e3d7;
    }

    /* BRAND TITLE */
    .brand-title {
        font-family: Arial, sans-serif;
        font-size: 30px;
        font-weight: 800;
        letter-spacing: 5px;
        line-height: 1.4;
        padding-top: 5px;
        padding-bottom: 5px;
        color: #e6c36f;
        text-transform: uppercase;
    }

    .brand-subtitle {
        font-size: 12px;
        letter-spacing: 5px;
        color: #c4ad78;
        margin-top: 12px;
    }

    .premium-badge {
        border: 1px solid #bd963d;
        border-radius: 30px;
        padding: 13px 22px;
        color: #e6c36f;
        letter-spacing: 2px;
        font-size: 12px;
        text-align: center;
        white-space: nowrap;
    }

    /* BUTTONS */
    div.stButton > button {
        width: 100%;
        min-height: 48px;
        background: #171717;
        color: #f5f1e8;
        border: 1px solid #514126;
        border-radius: 9px;
        font-size: 13px;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    div.stButton > button:hover {
        background: #c8a34e;
        color: #080808;
        border-color: #e6c36f;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(110deg, #b58a36, #e6c36f);
        color: #090909;
        border: 1px solid #e6c36f;
    }

    /* HERO */
    .luxury-hero {
        min-height: 470px;
        border-radius: 18px;
        border: 1px solid #80632e;
        overflow: hidden;
        display: flex;
        flex-direction: column;
        justify-content: center;
        padding: 55px;
        background-color: #111111;
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }

    .hero-eyebrow {
        color: #e6b94f;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 5px;
        margin-bottom: 24px;
    }

    .hero-heading {
        font-family: Georgia, serif;
        font-size: 58px;
        line-height: 1.15;
        color: #ffffff;
        max-width: 650px;
        margin-bottom: 20px;
    }

    .hero-heading em {
        color: #e5b84d;
    }

    .hero-description {
        color: #f0eee9;
        font-size: 17px;
        line-height: 1.7;
        max-width: 620px;
    }

    .hero-tag {
        display: inline-block;
        width: fit-content;
        margin-top: 22px;
        padding: 14px 20px;
        border: 1px solid #b38b36;
        color: #f0ce78;
        font-size: 11px;
        letter-spacing: 4px;
    }

    /* CARDS */
    .luxury-card {
        background: linear-gradient(145deg, #191919, #101010);
        border: 1px solid #49402f;
        border-radius: 13px;
        padding: 23px;
        min-height: 125px;
    }

    .luxury-label {
        color: #e0d5bd;
        font-size: 12px;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .luxury-value {
        color: #f0cc73;
        font-family: Georgia, serif;
        font-size: 29px;
        font-weight: bold;
        margin-top: 12px;
    }

    .section-eyebrow {
        color: #d7ae52;
        font-size: 12px;
        letter-spacing: 5px;
        font-weight: bold;
        margin-bottom: 10px;
    }

    .section-heading {
        font-family: Georgia, serif;
        color: #f5f1e8;
        font-size: 36px;
        margin-bottom: 20px;
    }

    /* PREDICTION RESULT */
    .price-result {
        background: linear-gradient(120deg, #171717, #292011);
        border: 1px solid #d0a64c;
        border-radius: 15px;
        padding: 38px;
        text-align: center;
    }

    .price-result-label {
        color: #f0cf7e;
        font-size: 13px;
        letter-spacing: 4px;
    }

    .price-result-value {
        color: #f1d28b;
        font-family: Georgia, serif;
        font-size: 48px;
        font-weight: bold;
        margin: 18px 0;
    }

    .price-result-description {
        color: #f1ece1;
        font-size: 15px;
    }

    /* INPUTS */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #1b1b1b;
        border-color: #655333;
    }

    div[data-testid="stNumberInput"] button {
        background: #29251d;
        color: #e6c36f;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #514126;
        border-radius: 10px;
    }

    hr {
        border-color: #403521;
        margin-top: 30px;
        margin-bottom: 30px;
    }

    .luxury-footer {
        text-align: center;
        padding: 35px;
        border-top: 1px solid #514126;
        color: #d0b875;
        letter-spacing: 3px;
        font-size: 12px;
    }

    @media (max-width: 900px) {
        .hero-heading {
            font-size: 38px;
        }

        .luxury-hero {
            padding: 28px;
            min-height: 400px;
        }

        .brand-title {
            font-size: 20px;
            letter-spacing: 2px;
        }

        .brand-subtitle {
            letter-spacing: 2px;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def render_html(html):
    st.html(html)


def metric_card(label, value):
    render_html(
        f"""
        <div class="luxury-card">
            <div class="luxury-label">{label}</div>
            <div class="luxury-value">{value}</div>
        </div>
        """
    )


def predict_vehicle(vehicle_data):
    input_df = pd.DataFrame([vehicle_data], columns=FEATURES)
    return float(model.predict(input_df)[0])


def safe_options(column):
    return sorted(
        df[column].dropna().astype(str).unique().tolist()
    )


def format_price(value):
    """Format a model/dataset price stored in LKR millions as full Sri Lankan rupees."""
    if pd.isna(value):
        return "—"
    return f"Rs. {float(value) * 1_000_000:,.0f}"


def section_title(eyebrow, heading):
    render_html(
        f"""
        <div class="section-eyebrow">{eyebrow}</div>
        <div class="section-heading">{heading}</div>
        """
    )


# =========================================================
# NAVIGATION
# =========================================================

pages = [
    ("⌂ HOME", "Home"),
    ("⌕ EXPLORE", "Explore"),
    ("▥ ANALYTICS", "Analytics"),
    ("⇄ COMPARE", "Compare"),
    ("✦ PREDICT", "Predict"),
    ("▤ HISTORY", "History"),
    ("◈ INSIGHTS", "Insights"),
]

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Home"


# =========================================================
# HEADER
# =========================================================

header_left, header_right = st.columns([5, 1])

with header_left:
    render_html(
        """
        <div style="display:flex;align-items:center;gap:22px;">
            <div style="font-size:42px;color:#d9b35c;">♧</div>
            <div>
                <div class="brand-title">
                    VEHICLE PRICE INTELLIGENCE
                </div>
                <div class="brand-subtitle">
                    SRI LANKA &nbsp; | &nbsp; USED AUTOMOBILES
                </div>
            </div>
        </div>
        """
    )

with header_right:
    render_html(
        """
        <div class="premium-badge">
            ✦ PREMIUM EDITION
        </div>
        """
    )

st.divider()


# =========================================================
# NAVIGATION BUTTONS
# =========================================================

nav_columns = st.columns(7)

for index, (label, page_name) in enumerate(pages):
    with nav_columns[index]:
        if st.button(
            label,
            key=f"nav_{page_name}",
            width="stretch",
            type=(
                "primary"
                if st.session_state.selected_page == page_name
                else "secondary"
            ),
        ):
            st.session_state.selected_page = page_name
            st.rerun()

st.divider()

page = st.session_state.selected_page

# Keep the most recent prediction available throughout this Streamlit session.
# The database is also used as a fallback if the session state is reset.
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None


# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    if hero_image:
        hero_background = (
            "linear-gradient(90deg, rgba(0,0,0,0.88) 0%, "
            "rgba(0,0,0,0.68) 42%, rgba(0,0,0,0.10) 100%), "
            f"url('data:image/png;base64,{hero_image}')"
        )
    else:
        hero_background = "linear-gradient(120deg, #171717, #302411)"

    render_html(
        f"""
        <div class="luxury-hero"
             style="background-image:{hero_background};">

            <div class="hero-eyebrow">
                THE ART OF VEHICLE VALUATION
            </div>

            <div class="hero-heading">
                Discover the Value<br>
                Behind <em>Every Drive.</em>
            </div>

            <div class="hero-description">
                Explore used vehicles, understand dataset-based market
                patterns and discover intelligent vehicle valuations
                powered by Machine Learning.
            </div>

            <div class="hero-tag">
                INTELLIGENCE &nbsp; · &nbsp;
                TECHNOLOGY &nbsp; · &nbsp;
                AUTOMOTIVE
            </div>

        </div>
        """
    )

    st.write("")

    a, b, c, d = st.columns(4)

    with a:
        metric_card("USED VEHICLE RECORDS", f"{len(df):,}")

    with b:
        metric_card("BRANDS AVAILABLE", f"{df['Brand'].nunique():,}")

    with c:
        metric_card("VALUATION ENGINE", "Random Forest")

    with d:
        metric_card("MODEL R² SCORE", "79.08%")

    st.write("")
    st.divider()

    section_title(
        "DISCOVER THE PLATFORM",
        "Explore Vehicle Intelligence"
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### 🔍 Vehicle Explorer")
        st.write("Discover used vehicles and browse their specifications.")

        if st.button("EXPLORE VEHICLES", key="home_explore"):
            st.session_state.selected_page = "Explore"
            st.rerun()

    with c2:
        st.markdown("### ✦ Price Prediction")
        st.write("Estimate the value of a used vehicle with Machine Learning.")

        if st.button("ESTIMATE A PRICE", key="home_predict"):
            st.session_state.selected_page = "Predict"
            st.rerun()

    with c3:
        st.markdown("### 📊 Market Analytics")
        st.write("Understand vehicle price patterns from the dataset.")

        if st.button("VIEW ANALYTICS", key="home_analytics"):
            st.session_state.selected_page = "Analytics"
            st.rerun()

    st.divider()

    st.markdown("### Popular Brands")

    st.bar_chart(df["Brand"].value_counts().head(10))

    st.caption(
        "All figures are based on the project's USED vehicle dataset. "
        "They are not live marketplace statistics."
    )


# =========================================================
# VEHICLE EXPLORER
# =========================================================

elif page == "Explore":

    section_title("DISCOVER AUTOMOBILES", "Used Vehicle Explorer")

    st.write("Browse the used vehicle records available in the dataset.")

    f1, f2, f3 = st.columns(3)

    with f1:
        brand_filter = st.selectbox(
            "Manufacturer",
            ["All"] + safe_options("Brand")
        )

    with f2:
        model_search = st.text_input(
            "Search Model",
            placeholder="Enter vehicle model"
        )

    with f3:
        fuel_filter = st.selectbox(
            "Fuel Type",
            ["All"] + safe_options("Fuel Type")
        )

    filtered = df.copy()

    if brand_filter != "All":
        filtered = filtered[
            filtered["Brand"].astype(str) == brand_filter
        ]

    if model_search.strip():
        filtered = filtered[
            filtered["Model"].astype(str).str.contains(
                model_search.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    if fuel_filter != "All":
        filtered = filtered[
            filtered["Fuel Type"].astype(str) == fuel_filter
        ]

    st.divider()
    st.subheader(f"{len(filtered):,} Used Vehicles Found")

    display_columns = [
        "Brand", "Model", "YOM", "Engine (cc)", "Gear",
        "Fuel Type", "Town", "Price", "Condition"
    ]

    display_columns = [
        col for col in display_columns if col in filtered.columns
    ]

    explore_display = filtered[display_columns].copy()
    if "Price" in explore_display.columns:
        explore_display["Price"] = explore_display["Price"].apply(format_price)

    st.dataframe(
        explore_display,
        width="stretch",
        hide_index=True
    )


# =========================================================
# MARKET ANALYTICS
# =========================================================

elif page == "Analytics":

    section_title("MARKET INTELLIGENCE", "Used Vehicle Analytics")

    st.caption(
        "Analysis of the project's dataset, not live market information."
    )

    valid = df.dropna(subset=["Price"]).copy()

    if valid.empty:
        st.info("There are no valid price records to analyse.")

    else:
        a, b, c = st.columns(3)

        with a:
            metric_card(
                "AVERAGE DATASET PRICE",
                format_price(valid["Price"].mean())
            )

        with b:
            metric_card(
                "MEDIAN DATASET PRICE",
                format_price(valid["Price"].median())
            )

        with c:
            metric_card("PRICE RECORDS", f"{len(valid):,}")

        st.divider()
        st.subheader("Average Price by Manufacturer")
        st.caption("Prices are displayed in Sri Lankan rupees (LKR).")

        brand_average = (
            valid.groupby("Brand")["Price"]
            .mean()
            .mul(1_000_000)
            .sort_values(ascending=False)
        )

        max_brands = min(20, len(brand_average))

        if max_brands >= 5:
            number_of_brands = st.slider(
                "Number of brands",
                min_value=5,
                max_value=max_brands,
                value=min(10, max_brands)
            )
        else:
            number_of_brands = max_brands

        st.bar_chart(brand_average.head(number_of_brands))

        st.divider()
        st.subheader("Manufacturing Year vs Average Price")
        st.caption("Average prices are displayed in Sri Lankan rupees (LKR).")

        year_average = (
            valid.groupby("YOM")["Price"]
            .mean()
            .mul(1_000_000)
            .sort_index()
        )

        st.line_chart(year_average)

        st.divider()
        st.subheader("Price Distribution")
        st.caption("Price intervals are displayed in Sri Lankan rupees (LKR).")

        if valid["Price"].nunique() > 1:
            prices_in_rupees = valid["Price"] * 1_000_000
            distribution = pd.cut(
                prices_in_rupees,
                bins=min(20, prices_in_rupees.nunique())
            ).value_counts().sort_index()

            distribution.index = distribution.index.astype(str)
            st.bar_chart(distribution)
        else:
            st.info("Not enough price variation to display a distribution.")

        st.subheader("Vehicle Counts by Fuel Type")
        st.bar_chart(df["Fuel Type"].value_counts())


# =========================================================
# VEHICLE COMPARISON
# =========================================================

elif page == "Compare":

    section_title("SIDE BY SIDE EVALUATION", "Vehicle Comparison")

    st.write(
        "Compare two used vehicles using their specifications "
        "and model-based estimated prices."
    )

    base = df.dropna(subset=FEATURES).copy()

    if len(base) < 2:
        st.info("Not enough complete vehicle records to compare.")

    else:
        choices = base.index.tolist()

        def vehicle_label(index):
            row = base.loc[index]
            return (
                f"{row['Brand']} {row['Model']} "
                f"({int(row['YOM'])}) · {row['Engine (cc)']}cc"
            )

        left, right = st.columns(2)

        with left:
            index_a = st.selectbox(
                "Select Vehicle A",
                choices,
                format_func=vehicle_label,
                key="vehicle_a"
            )

        with right:
            index_b = st.selectbox(
                "Select Vehicle B",
                choices,
                index=1,
                format_func=vehicle_label,
                key="vehicle_b"
            )

        if st.button("COMPARE VEHICLES", width="stretch"):

            if index_a == index_b:
                st.warning("Please select two different vehicle records.")

            else:
                row_a = base.loc[index_a]
                row_b = base.loc[index_b]

                try:
                    prediction_a = predict_vehicle(
                        row_a[FEATURES].to_dict()
                    )

                    prediction_b = predict_vehicle(
                        row_b[FEATURES].to_dict()
                    )

                    comparison = pd.DataFrame({
                        "Specification": [
                            "Brand", "Model", "Year", "Engine (cc)",
                            "Gear", "Fuel Type", "Town",
                            "Dataset Price", "Estimated Price"
                        ],
                        "Vehicle A": [
                            row_a["Brand"], row_a["Model"], row_a["YOM"],
                            row_a["Engine (cc)"], row_a["Gear"],
                            row_a["Fuel Type"], row_a["Town"],
                            format_price(row_a["Price"]),
                            format_price(prediction_a)
                        ],
                        "Vehicle B": [
                            row_b["Brand"], row_b["Model"], row_b["YOM"],
                            row_b["Engine (cc)"], row_b["Gear"],
                            row_b["Fuel Type"], row_b["Town"],
                            format_price(row_b["Price"]),
                            format_price(prediction_b)
                        ]
                    })

                    st.subheader("Comparison Results")

                    st.dataframe(
                        comparison,
                        width="stretch",
                        hide_index=True
                    )

                    x, y = st.columns(2)

                    with x:
                        metric_card(
                            "VEHICLE A ESTIMATE",
                            format_price(prediction_a)
                        )

                    with y:
                        metric_card(
                            "VEHICLE B ESTIMATE",
                            format_price(prediction_b)
                        )

                except Exception as error:
                    st.error(f"Comparison failed: {error}")


# =========================================================
# PRICE PREDICTION
# =========================================================

elif page == "Predict":

    section_title("INTELLIGENT VALUATION", "Used Vehicle Price Estimator")

    st.write("Enter the vehicle specifications to estimate its price.")
    st.info("Vehicle condition is fixed to USED.")

    st.divider()
    st.subheader("Vehicle Specifications")

    left, right = st.columns(2, gap="large")
    brand_list = safe_options("Brand")

    with left:

        brand = st.selectbox("Manufacturer", brand_list)

        available_models = sorted(
            df.loc[
                df["Brand"].astype(str) == str(brand),
                "Model"
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        if not available_models:
            st.error("No models are available for this manufacturer.")
            st.stop()

        vehicle_model = st.selectbox("Vehicle Model", available_models)

        current_year = pd.Timestamp.now().year

        year = st.number_input(
            "Manufacturing Year",
            min_value=1900,
            max_value=current_year,
            value=min(2020, current_year),
            step=1
        )

        engine_cc = st.number_input(
            "Engine Capacity (cc)",
            min_value=1,
            max_value=10000,
            value=1500,
            step=1
        )

        gear = st.selectbox("Gear", safe_options("Gear"))
        fuel = st.selectbox("Fuel Type", safe_options("Fuel Type"))

    with right:

        town = st.selectbox("Town", safe_options("Town"))
        leasing = st.selectbox("Leasing", safe_options("Leasing"))

        st.selectbox("Vehicle Condition", ["USED"], disabled=True)

        air = st.selectbox("Air Condition", safe_options("AIR CONDITION"))
        steering = st.selectbox(
            "Power Steering", safe_options("POWER STEERING")
        )
        mirror = st.selectbox("Power Mirror", safe_options("POWER MIRROR"))
        window = st.selectbox("Power Window", safe_options("POWER WINDOW"))

    st.divider()

    render_html(
        """
        <div class="luxury-card">
            <div class="luxury-value" style="font-size:23px;">
                Ready to estimate?
            </div>
            <p style="color:#e9e3d7;margin-top:12px;">
                Review the specifications and generate an estimated
                price using the trained Random Forest model.
            </p>
        </div>
        """
    )

    st.write("")

    if st.button(
        "✦ ESTIMATE VEHICLE PRICE",
        type="primary",
        width="stretch",
        key="estimate_vehicle_price"
    ):
        vehicle = {
            "Brand": brand,
            "Model": vehicle_model,
            "YOM": int(year),
            "Engine (cc)": int(engine_cc),
            "Gear": gear,
            "Fuel Type": fuel,
            "Town": town,
            "Leasing": leasing,
            "AIR CONDITION": air,
            "POWER STEERING": steering,
            "POWER MIRROR": mirror,
            "POWER WINDOW": window
        }

        try:
            prediction = predict_vehicle(vehicle)

            # Save once for this button submission, then retain the result
            # separately so ordinary Streamlit reruns do not erase it.
            save_prediction(
                brand,
                vehicle_model,
                int(year),
                int(engine_cc),
                gear,
                fuel,
                town,
                prediction
            )

            st.session_state.last_prediction = {
                "price": prediction,
                "brand": brand,
                "model": vehicle_model,
                "year": int(year),
                "engine": int(engine_cc),
                "gear": gear,
                "fuel": fuel,
                "town": town,
            }

        except Exception as error:
            st.error(f"Prediction failed: {error}")

    # Render the latest prediction on every rerun.
    # If session state is unavailable, recover the latest saved prediction
    # from SQLite so the result does not vanish after a session refresh.
    result = st.session_state.get("last_prediction")

    if result is None:
        saved_records = get_predictions()
        if saved_records:
            latest = saved_records[0]
            result = {
                "price": float(latest[10]),
                "brand": latest[2],
                "model": latest[3],
                "year": int(latest[4]),
                "engine": int(latest[5]),
                "gear": latest[6],
                "fuel": latest[7],
                "town": latest[8],
            }
            st.session_state["last_prediction"] = result

    if result is not None:
        st.divider()
        section_title("YOUR VEHICLE VALUATION", "Estimated Price")

        render_html(
            f"""
            <div class="price-result">
                <div class="price-result-label">
                    ESTIMATED VEHICLE PRICE
                </div>
                <div class="price-result-value">
                    {format_price(result['price'])}
                </div>
                <div class="price-result-description">
                    {result['brand']} {result['model']} &nbsp; · &nbsp;
                    {result['year']} &nbsp; · &nbsp; USED
                </div>
            </div>
            """
        )

        st.success("Your prediction has been saved to Prediction History.")
        st.subheader("Vehicle Overview")

        a, b = st.columns(2)
        with a:
            st.write(f"**Manufacturer:** {result['brand']}")
            st.write(f"**Model:** {result['model']}")
            st.write(f"**Year:** {result['year']}")
            st.write(f"**Engine:** {result['engine']} cc")
        with b:
            st.write(f"**Gear:** {result['gear']}")
            st.write(f"**Fuel:** {result['fuel']}")
            st.write(f"**Town:** {result['town']}")
            st.write("**Condition:** USED")


# =========================================================
# PREDICTION HISTORY
# =========================================================

elif page == "History":

    section_title("VALUATION RECORDS", "Prediction History")

    records = get_predictions()

    if records:

        history = pd.DataFrame(
            records,
            columns=[
                "ID", "Prediction Date", "Brand", "Model",
                "Year", "Engine (cc)", "Gear", "Fuel Type",
                "Town", "Condition", "Predicted Price"
            ]
        )

        history = history[
            history["Condition"].astype(str).str.strip().str.upper()
            == "USED"
        ]

        st.write(
            f"Total saved USED vehicle predictions: {len(history)}"
        )

        history_display = history.drop(columns=["ID"]).copy()
        history_display["Predicted Price"] = history_display[
            "Predicted Price"
        ].apply(format_price)

        st.dataframe(
            history_display,
            width="stretch",
            hide_index=True
        )

        st.divider()

        if st.button("CLEAR PREDICTION HISTORY", width="stretch"):
            clear_predictions()
            st.success("Prediction history cleared.")
            st.rerun()

    else:
        st.info(
            "No prediction records available yet. "
            "Make your first vehicle prediction to see it here."
        )


# =========================================================
# MODEL INSIGHTS
# =========================================================

elif page == "Insights":

    section_title("MACHINE LEARNING PERFORMANCE", "Model Insights")

    st.write(
        "The application uses a Random Forest Regression model "
        "trained using USED vehicle records."
    )

    a, b, c = st.columns(3)

    with a:
        metric_card("MEAN ABSOLUTE ERROR", "5.229")

    with b:
        metric_card("ROOT MEAN SQUARED ERROR", "21.226")

    with c:
        metric_card("R² SCORE", "79.08%")

    st.divider()
    st.subheader("Understanding the Model")

    st.markdown(
        """
        **Algorithm:** Random Forest Regressor

        **Training dataset:** 9,672 USED vehicle records

        **Training records:** 7,737

        **Testing records:** 1,935

        **Data split:** 80% training and 20% testing

        **Condition:** Only USED vehicles are included.
        """
    )

    st.info(
        "An R² score of 0.7908 means the model explains approximately "
        "79.08% of the variation in vehicle prices in the test data. "
        "It is not prediction accuracy."
    )

    st.divider()
    st.subheader("Model Limitations")

    st.markdown(
        """
        - Predictions depend on the quality and coverage of the dataset.
        - The system does not access live marketplace listings.
        - Unusual vehicle specifications may produce less reliable estimates.
        - The estimated price should be treated as an indicative valuation.
        """
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

render_html(
    """
    <div class="luxury-footer">
        VEHICLE PRICE INTELLIGENCE
        <br><br>
        SRI LANKA &nbsp; | &nbsp; USED VEHICLE VALUATION
        <br><br>
        POWERED BY MACHINE LEARNING
    </div>
    """
)

