"""Render analysis pages using the saved project data and trained model."""

import re
import html as html_lib
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from plotly.subplots import make_subplots
import db
import ui

# Make the src/ folder importable so we reuse config.py and utils.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import config  # noqa: E402
import utils   # noqa: E402

# ---------------------------------------------------------------
# Shared chart colours
# ---------------------------------------------------------------
BLUE = "#20B2AA"
ORANGE = "#D49B48"
AQUA = "#0F766E"
MUTED_BLUE = "rgba(32, 178, 170, 0.28)"
CATEGORY_COLORS = {"Cheap": "#20B2AA", "Mid-range": "#0F766E", "Premium": "#D49B48"}
TYPE_COLORS = {"House": "#20B2AA", "Flat": "#85CFC6"}
VERDICT_COLORS = {"Underpriced": "#16856F", "Fair": "#0F766E", "Overpriced": "#C66556"}
FRIENDLY_NAMES = {
    "area_sqft": "Size (sq ft)",
    "bathrooms": "Bathrooms",
    "bedrooms": "Bedrooms",
    "area_name": "Area / neighbourhood",
    "city": "City",
    "property_type": "House or flat",
}
CHART_CONFIG = {"displayModeBar": False, "responsive": True}
OTHER_AREA = "Other / not listed"


# ---------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------
def html(markup):
    """Render HTML safely: strip line indentation so Markdown does not turn it into code."""
    ui.html(markup)


def count_up(value, decimals=0, prefix="", suffix=""):
    """
    HTML for a number that counts up from 0 using pure CSS.
    If the browser does not support the animation, the final number is shown.
    """
    text = f"{value:.{decimals}f}"
    if decimals > 0:
        whole, fraction = text.split(".")
    else:
        whole, fraction = text, None
    markup = f'<span class="count" style="--target:{int(whole)}"></span>'
    if fraction is not None:
        pad_class = " pad2" if decimals == 2 else ""
        markup += f'.<span class="count{pad_class}" style="--target:{int(fraction)}"></span>'
    label = f"{prefix}{text}{suffix}"
    return f'<span aria-label="{label}">{prefix}{markup}{suffix}</span>'


def price_parts(amount):
    """Split rupees into a number and a word: 23500000 -> (2.35, ' Crore')."""
    if amount >= 1e7:
        return amount / 1e7, " Crore"
    if amount >= 1e5:
        return amount / 1e5, " Lakh"
    return amount, ""


def parse_price_text(text):
    """
    Read an asking price typed in many friendly ways:
    '2.5 crore', '85 lakh', '85 lac', '25,000,000', 'PKR 3 cr'.
    Returns rupees as a float, None if empty, or raises ValueError.
    """
    if text is None or not text.strip():
        return None
    clean = text.lower().replace(",", "").replace("pkr", "").replace("rs.", "").replace("rs", "").strip()
    match = re.match(r"^([\d.]+)\s*([a-z]*)$", clean)
    if not match:
        raise ValueError("Could not read the asking price.")
    number = float(match.group(1))
    word = match.group(2)
    multipliers = {
        "": 1, "crore": 1e7, "crores": 1e7, "cr": 1e7,
        "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "l": 1e5,
        "k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "mn": 1e6,
    }
    if word not in multipliers:
        raise ValueError(f"Unknown unit '{word}'. Use crore, lakh or a plain number.")
    return number * multipliers[word]


def style_figure(fig, height=420, title=None):
    """Apply the shared clean white-and-teal chart theme."""
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title or "", x=0.01, font=dict(size=16)),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, system-ui, Segoe UI, sans-serif", color="#0F2D2A", size=13),
        margin=dict(l=48, r=48, t=64 if title else 32, b=42),
        height=height,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#D5EAE6",
                        font=dict(color="#0F2D2A", family="Inter, system-ui, sans-serif")),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0,
                    xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="#EAF3F1", zerolinecolor="#D5EAE6", linecolor="#D5EAE6")
    fig.update_yaxes(gridcolor="#EAF3F1", zerolinecolor="#D5EAE6", linecolor="#D5EAE6")
    return fig


def show_chart(fig):
    st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)


# ---------------------------------------------------------------
# Cached loaders (files are read once, then reused)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    """Load the saved sklearn Pipeline. Returns (model, error_message)."""
    try:
        return joblib.load(config.MODEL_FILE), None
    except Exception as error:   # missing file or version problem
        return None, str(error)


@st.cache_data(show_spinner=False)
def load_json_file(path_text):
    try:
        return utils.load_json(Path(path_text))
    except (OSError, ValueError):
        return {}


@st.cache_data(show_spinner=False)
def load_csv_file(path_text):
    try:
        return pd.read_csv(path_text)
    except (OSError, ValueError):
        return pd.DataFrame()


# ---------------------------------------------------------------
# PREDICT TAB
# ---------------------------------------------------------------
def render_ai_steps(placeholder, active_index):
    """Show the 'AI analysing' checklist with one step active."""
    steps = ["Reading inputs", "Matching area", "Estimating price", "Checking market"]
    rows = ""
    for index, step in enumerate(steps):
        if index < active_index:
            state, icon = "done", "✓"
        elif index == active_index:
            state, icon = "active", ""
        else:
            state, icon = "", ""
        rows += f'<div class="ai-step {state}"><span class="ai-icon">{icon}</span>{step}</div>'
    markup = (f'<div class="glass ai-steps"><div class="section-title">AI analysing your property</div>'
              f'{rows}<div class="scan-bar"></div></div>')
    placeholder.markdown(markup, unsafe_allow_html=True)


def area_category(city, area_name, predicted_ppsf, clusters, cluster_info):
    """Category from the clustering. Unknown/small areas fall back to price-per-sq-ft limits."""
    if not clusters.empty:
        match = clusters[(clusters["city"] == city) & (clusters["area_name"] == area_name)]
        if not match.empty:
            row = match.iloc[0]
            return row["category"], f"From {int(row['listings'])} listings in this area (K-Means cluster)"
    limits = cluster_info.get("thresholds", {})
    if not limits:
        return "Mid-range", "Category not available"
    if predicted_ppsf < limits["cheap_below"]:
        category = "Cheap"
    elif predicted_ppsf > limits["premium_above"]:
        category = "Premium"
    else:
        category = "Mid-range"
    return category, "Estimated from predicted price per sq ft (area has few listings)"


def make_gauge(difference_percent, band):
    """Plotly gauge: how far the asking price is from the fair estimate (in %)."""
    lower_limit, upper_limit = -60, 60
    low_edge = max(lower_limit, (band["q25"] - 1) * 100)
    high_edge = min(upper_limit, (band["q75"] - 1) * 100)
    shown = int(round(max(min(difference_percent, upper_limit), lower_limit)))
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=shown,
        number=dict(suffix="%", valueformat="+d", font=dict(size=30)),
        gauge=dict(
            axis=dict(range=[lower_limit, upper_limit], tickvals=[-60, -30, 0, 30, 60],
                      ticksuffix="%", tickcolor="#5B7A76", tickfont=dict(color="#5B7A76")),
            bar=dict(color="#0F766E", thickness=0.22),
            bgcolor="#E6F7F4",
            borderwidth=0,
            steps=[
                dict(range=[lower_limit, low_edge], color="#CFF1EA"),
                dict(range=[low_edge, high_edge], color="#D9F0EC"),
                dict(range=[high_edge, upper_limit], color="#F6E8E3"),
            ],
        ),
        title=dict(text="Asking price vs fair estimate", font=dict(size=15, color="#0F2D2A")),
    ))
    style_figure(fig, height=280)
    fig.update_layout(margin=dict(l=58, r=58, t=58, b=38), transition=dict(duration=0))
    if difference_percent < lower_limit:
        fig.add_annotation(text="▼ Below gauge range", x=0.5, y=0.05, showarrow=False,
                           font=dict(color="#5B7A76", size=12))
    elif difference_percent > upper_limit:
        fig.add_annotation(text="▲ Above gauge range", x=0.5, y=0.05, showarrow=False,
                           font=dict(color="#5B7A76", size=12))
    return fig


def make_importance_chart(importance):
    """Horizontal bar chart of Random Forest importance, with a replay animation."""
    items = list(importance.items())[::-1]
    labels = [FRIENDLY_NAMES.get(name, name) for name, _ in items]
    values = [value * 100 for _, value in items]
    top_value = max(values)
    colors = [BLUE if v == top_value else MUTED_BLUE for v in values]

    def bar(scale):
        return go.Bar(x=[v * scale for v in values], y=labels, orientation="h",
                      marker=dict(color=colors, cornerradius=4),
                      text=[f"{v:.0f}%" for v in values], textposition="outside",
                      hovertemplate="%{y}: %{x:.1f}%<extra></extra>")

    frames = [go.Frame(data=[bar(step / 10)], name=str(step)) for step in range(0, 11)]
    fig = go.Figure(data=[bar(1)], frames=frames)
    fig.update_layout(
        xaxis=dict(range=[0, top_value * 1.25], title="Share of the model's decisions (%)"),
        updatemenus=[dict(
            type="buttons", showactive=False, x=1, y=1.18, xanchor="right",
            bgcolor="#F4FAF9", bordercolor="#D5EAE6",
            font=dict(color="#0F766E"),
            buttons=[dict(label="▶ Replay", method="animate",
                          args=[None, dict(frame=dict(duration=60, redraw=True),
                                           transition=dict(duration=60), fromcurrent=False,
                                           mode="immediate")])],
        )],
    )
    return style_figure(fig, height=340, title="Why this price? What the model looks at")


def make_what_if_chart(model, base_row, unit_label, unit_factor):
    """Predicted price for the same home at different sizes (from our own model)."""
    multipliers = np.linspace(0.5, 2.0, 16)
    rows = pd.DataFrame([base_row] * len(multipliers))
    rows["area_sqft"] = base_row["area_sqft"] * multipliers
    prices = model.predict(rows)
    sizes = rows["area_sqft"] / unit_factor
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sizes, y=prices / 1e7, mode="lines", line=dict(color=BLUE, width=2.5),
        customdata=[utils.format_pkr(p) for p in prices],
        hovertemplate=f"%{{x:.1f}} {unit_label}<br>%{{customdata}}<extra></extra>", name="Estimate"))
    current_price = model.predict(pd.DataFrame([base_row]))[0]
    fig.add_trace(go.Scatter(
        x=[base_row["area_sqft"] / unit_factor], y=[current_price / 1e7], mode="markers",
        marker=dict(size=13, color=ORANGE, line=dict(color="#FFFFFF", width=2)),
        hovertemplate="Your home<br>%{y:.2f} Crore<extra></extra>", name="Your home"))
    fig.update_xaxes(title=f"Size ({unit_label})")
    fig.update_yaxes(title="Estimated price (Crore)")
    return style_figure(fig, height=340, title="What if the size changed?")


def predict_tab(model, metrics, city_areas, listings, clusters, cluster_info, importance, user):
    left, right = st.columns([5, 7], gap="large")

    with left:
        with st.container(key="input_panel"):
            html('<div class="section-title">Property details</div>'
                 '<div class="section-sub">Fill in what you know. The area list follows the city.</div>')
            cities = sorted(city_areas.keys()) or ["Lahore"]
            defaults = st.session_state.pop("quick_prefill", {})
            if defaults:
                for key, value in defaults.items():
                    st.session_state[f"predict_{key}"] = value
            with st.form("predict_form"):
                city = st.selectbox("City", cities,
                                    index=cities.index("Lahore") if "Lahore" in cities else 0,
                                    key="predict_city")
                area_options = city_areas.get(city, []) + [OTHER_AREA]
                area_choice = st.selectbox("Area / society", area_options,
                                           help="Pick Other if yours is missing.", key="predict_area")
                typed_area = ""
                if area_choice == OTHER_AREA:
                    typed_area = st.text_input("Type the area name", placeholder="e.g. Bahria Orchard",
                                               key="predict_typed_area")
                property_type = st.radio("Property type", ["House", "Flat"], horizontal=True,
                                         key="predict_property_type")
                size_col, unit_col = st.columns([3, 2])
                with size_col:
                    size_value = st.number_input("Size", min_value=0.0, value=5.0, step=0.5,
                                                 format="%.1f", key="predict_size")
                with unit_col:
                    unit = st.selectbox("Unit", ["Marla", "Kanal", "Sq ft"], key="predict_unit")
                bed_col, bath_col = st.columns(2)
                with bed_col:
                    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=15, value=3,
                                                step=1, key="predict_bedrooms")
                with bath_col:
                    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=15, value=3,
                                                step=1, key="predict_bathrooms")
                asking_text = st.text_input("Asking price (optional)",
                                            placeholder="e.g. 2.5 crore, 85 lakh or 25000000",
                                            key="predict_asking")
                analyse = st.form_submit_button("Analyse price", type="primary", width="stretch")

    with right:
        if analyse:
            st.session_state.pop("result", None)
            run_analysis(model, metrics, city, area_choice, typed_area, property_type, size_value,
                         unit, bedrooms, bathrooms, asking_text, city_areas, listings,
                         clusters, cluster_info, user)
        result = st.session_state.get("result")
        if result is None:
            html("""
            <div class="glass" style="padding:2rem 1.6rem;">
              <div class="section-title">Your fair-price report will appear here</div>
              <div class="section-sub">Pick a city and area, enter the size, then press <b>Analyse price</b>.
              Add an asking price to get an Underpriced / Fair / Overpriced verdict.</div>
              <div class="note-pill">Tip: you can type prices like "2.5 crore" or "85 lakh"</div>
            </div>
            """)
        else:
            render_result_cards(result, metrics)

    result = st.session_state.get("result")
    if result is not None and model is not None:
        chart_left, chart_right = st.columns(2, gap="large")
        with chart_left:
            if importance:
                show_chart(make_importance_chart(importance["by_input"]))
                html(f'<div class="section-sub">{importance_sentence(importance["by_input"], result)}</div>')
        with chart_right:
            show_chart(make_what_if_chart(model, result["model_row"], result["unit_label"],
                                          result["unit_factor"]))
            html('<div class="section-sub">Same city, area, type and rooms. Only the size changes, '
                 'so you can see how much each extra marla adds.</div>')


def importance_sentence(importance, result):
    """Plain-English explanation built from the feature importance numbers."""
    names = list(importance.keys())
    first, second = names[0], names[1]
    property_type = html_lib.escape(result["property_type"].lower())
    area_name = html_lib.escape(result["area_name"])
    city = html_lib.escape(result["city"])
    return (f"The Random Forest relies most on <b>{FRIENDLY_NAMES[first].lower()}</b> "
            f"({importance[first] * 100:.0f}% of its decisions), then <b>{FRIENDLY_NAMES[second].lower()}</b> "
            f"({importance[second] * 100:.0f}%). So the size of this {property_type} "
            f"({result['area_sqft']:,.0f} sq ft) drives most of the estimate, and "
            f"{area_name} adjusts it up or down compared with the rest of {city}.")


def validate_inputs(size_value, area_choice, typed_area, asking_text, unit, bedrooms, bathrooms, metrics):
    """Return (list of error messages, asking price or None)."""
    errors = []
    if size_value <= 0:
        errors.append("Size must be greater than zero.")
    if bedrooms < 1 or bedrooms > 15:
        errors.append("Bedrooms must be between 1 and 15.")
    if bathrooms < 1 or bathrooms > 15:
        errors.append("Bathrooms must be between 1 and 15.")
    area_sqft = utils.to_sqft(size_value, unit)
    size_min, size_max = metrics.get("area_sqft_range", [0, float("inf")])
    if not np.isfinite(area_sqft) or not size_min <= area_sqft <= size_max:
        errors.append(f"Choose a size that converts to {size_min:,.0f}–{size_max:,.0f} sq ft, "
                      "the range represented in the model's training data.")
    if area_choice == OTHER_AREA and not typed_area.strip():
        errors.append("Please type the area name, or pick one from the list.")
    asking_price = None
    try:
        asking_price = parse_price_text(asking_text)
        if asking_price is not None and (not np.isfinite(asking_price) or asking_price <= 0):
            errors.append("Asking price must be more than zero.")
            asking_price = None
    except ValueError as error:
        errors.append(f"{error} Example: 2.5 crore, 85 lakh, or 25000000.")
    return errors, asking_price


def run_analysis(model, metrics, city, area_choice, typed_area, property_type, size_value, unit,
                 bedrooms, bathrooms, asking_text, city_areas, listings, clusters, cluster_info, user):
    """Validate, show the AI steps animation, predict and store the result."""
    if model is None:
        st.error("The model file could not be loaded. Run `python src/run_pipeline.py` first.")
        return
    errors, asking_price = validate_inputs(size_value, area_choice, typed_area, asking_text,
                                           unit, bedrooms, bathrooms, metrics)
    if errors:
        messages = "".join(f"<li>{html_lib.escape(message)}</li>" for message in errors)
        html(f'<div class="validation-card"><b>Please check these property details</b><ul>{messages}</ul></div>')
        return

    placeholder = st.empty()
    render_ai_steps(placeholder, 0)
    unit_factor = utils.to_sqft(1, unit)
    area_sqft = size_value * unit_factor
    time.sleep(0.2)

    # Match the area name (case-insensitive) to a known area
    render_ai_steps(placeholder, 1)
    area_name = area_choice
    known_area = True
    if area_choice == OTHER_AREA:
        lookup = {name.lower(): name for name in city_areas.get(city, [])}
        area_name = lookup.get(typed_area.strip().lower(), typed_area.strip())
        known_area = typed_area.strip().lower() in lookup
    time.sleep(0.2)

    render_ai_steps(placeholder, 2)
    model_row = {"city": city, "area_name": area_name, "property_type": property_type,
                 "area_sqft": area_sqft, "bedrooms": int(bedrooms), "bathrooms": int(bathrooms)}
    try:
        predicted = float(model.predict(pd.DataFrame([model_row]))[0])
    except Exception as error:
        placeholder.empty()
        st.error(f"Sorry, the model could not make a prediction for these inputs ({error}).")
        return
    time.sleep(0.2)

    render_ai_steps(placeholder, 3)
    band = metrics["error_band"]
    predicted_ppsf = predicted / area_sqft
    category, category_note = area_category(city, area_name, predicted_ppsf, clusters, cluster_info)
    same_area = listings[(listings["city"] == city) & (listings["area_name"] == area_name)
                         & (listings["property_type"] == property_type)]
    area_median_ppsf = float(same_area["price_per_sqft"].median()) if len(same_area) >= 5 else None
    size_min, size_max = metrics.get("area_sqft_range", [0, float("inf")])
    time.sleep(0.2)
    placeholder.empty()

    st.session_state["result"] = {
        "city": city, "area_name": area_name, "known_area": known_area,
        "property_type": property_type, "area_sqft": area_sqft, "size_text": f"{size_value:g} {unit}",
        "unit_label": unit, "unit_factor": unit_factor,
        "predicted": predicted, "low": predicted * band["q10"], "high": predicted * band["q90"],
        "predicted_ppsf": predicted_ppsf, "category": category, "category_note": category_note,
        "area_median_ppsf": area_median_ppsf, "similar_listings": len(same_area),
        "asking_price": asking_price, "out_of_range": not (size_min <= area_sqft <= size_max),
        "size_range": (size_min, size_max), "model_row": model_row,
    }
    try:
        db.save_prediction(user["key"], st.session_state["result"])
    except __import__("sqlite3").Error as error:
        st.error(f"Your estimate was created, but its history could not be saved ({error}).")


def render_result_cards(result, metrics):
    """Animated result cards, category badge and the verdict gauge."""
    band = metrics["error_band"]
    value, word = price_parts(result["predicted"])
    decimals = 2 if word else 0
    badge_class = "badge-" + result["category"].lower()

    if not result["known_area"]:
        st.info(f"'{result['area_name']}' is not in our data, so the estimate uses the city "
                "average for unknown areas. Treat it as a rough guide.")
    if result["area_median_ppsf"]:
        difference = (result["predicted_ppsf"] / result["area_median_ppsf"] - 1) * 100
        direction = "above" if difference >= 0 else "below"
        market_note = (f"{abs(difference):.0f}% {direction} the area median of "
                       f"PKR {result['area_median_ppsf']:,.0f}/sq ft ({result['similar_listings']} listings)")
    else:
        market_note = "Too few similar listings in this area for a direct comparison"

    html(f"""
    <div class="result-grid">
      <div class="result-card hero-card">
        <div class="card-label">Expected price · {result['property_type']} · {result['size_text']} ·
        {html_lib.escape(result['area_name'])}, {html_lib.escape(result['city'])}</div>
        <div class="card-value price-number">{count_up(value, decimals, prefix="PKR ", suffix=word)}</div>
        <div class="card-note">{utils.format_number(result['predicted'])} rupees (estimated asking price)</div>
      </div>
      <div class="result-card">
        <div class="card-label">Honest price range</div>
        <div class="card-value small price-number">{utils.format_pkr(result['low'], prefix='')} – {utils.format_pkr(result['high'], prefix='')}</div>
        <div class="card-note">80% of similar test homes were listed inside this range</div>
      </div>
      <div class="result-card">
        <div class="card-label">Price per sq ft</div>
        <div class="card-value">PKR {result['predicted_ppsf']:,.0f}</div>
        <div class="card-note">{market_note}</div>
      </div>
      <div class="result-card">
        <div class="card-label">Area category</div>
        <div><span class="badge {badge_class}">{result['category']}</span></div>
        <div class="card-note">{result['category_note']}</div>
      </div>
    </div>
    """)

    if result["asking_price"]:
        ratio = result["asking_price"] / result["predicted"]
        if ratio < 0.1 or ratio > 5:
            html('<div class="validation-card"><b>This asking price looks unrealistic, please check it</b>'
                 '<div class="card-note">No fair-price verdict is shown for an asking price this far from the estimate.</div></div>')
            return
        if ratio < band["q25"]:
            verdict, advice = "Underpriced", "Cheaper than most similar listings. Worth a closer look (check for hidden issues)."
        elif ratio > band["q75"]:
            verdict, advice = "Overpriced", "Higher than most similar listings. There may be room to negotiate."
        else:
            verdict, advice = "Fair", "In line with what similar homes are listed for."
        gauge_col, text_col = st.columns([3, 2])
        with gauge_col:
            show_chart(make_gauge((ratio - 1) * 100, band))
        with text_col:
            icon = {"Underpriced": "▼", "Fair": "●", "Overpriced": "▲"}[verdict]
            html(f"""
            <div class="result-card verdict-card">
              <div class="card-label">Fair-price verdict</div>
              <div class="card-value verdict-{verdict.lower()}">{icon} {verdict}</div>
              <div class="card-note">Asking {utils.format_pkr(result['asking_price'])} is
              {abs(ratio - 1) * 100:.0f}% {'above' if ratio >= 1 else 'below'} our estimate. {advice}</div>
              <div class="note-pill">Fair zone: {(band['q25'] - 1) * 100:+.0f}% to {(band['q75'] - 1) * 100:+.0f}%</div>
            </div>
            """)


# ---------------------------------------------------------------
# MARKET EXPLORER TAB
# ---------------------------------------------------------------
def explorer_tab(listings):
    with st.container(key="explorer_filters"):
        filter_a, filter_b = st.columns([3, 2])
        with filter_a:
            cities = sorted(listings["city"].unique())
            chosen_cities = st.multiselect("Cities", cities, default=cities)
        with filter_b:
            chosen_type = st.radio("Property type", ["All", "House", "Flat"], horizontal=True,
                                   key="explorer_type")
    data = listings[listings["city"].isin(chosen_cities)]
    if chosen_type != "All":
        data = data[data["property_type"] == chosen_type]
    if data.empty:
        st.info("No listings match these filters. Select at least one city.")
        return

    left, right = st.columns(2, gap="large")
    with left:
        by_city = data.groupby("city")["price"].median().sort_values().reset_index()
        fig = go.Figure(go.Bar(
            x=by_city["price"] / 1e7, y=by_city["city"], orientation="h",
            marker=dict(color=BLUE, cornerradius=4),
            text=[f"{p / 1e7:.2f} Cr" for p in by_city["price"]], textposition="outside",
            hovertemplate="%{y}: %{x:.2f} Crore (median)<extra></extra>"))
        fig.update_xaxes(title="Median price (Crore)", range=[0, by_city["price"].max() / 1e7 * 1.25])
        show_chart(style_figure(fig, 380, "Median price by city"))
    with right:
        order = data.groupby("city")["price_per_sqft"].median().sort_values().index.tolist()
        fig = go.Figure()
        for city in order:
            fig.add_trace(go.Box(x=data.loc[data["city"] == city, "price_per_sqft"], name=city,
                                 marker_color=BLUE, line=dict(width=1.5), boxpoints=False,
                                 hovertemplate=f"{city}<br>%{{x:,.0f}} PKR/sq ft<extra></extra>"))
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="PKR per sq ft")
        show_chart(style_figure(fig, 380, "Price per sq ft by city"))

    left, right = st.columns(2, gap="large")
    with left:
        sample = data.sample(n=min(5000, len(data)), random_state=config.RANDOM_STATE).copy()
        sample["price_text"] = sample["price"].apply(utils.format_pkr)
        fig = px.scatter(sample, x="area_sqft", y="price", color="property_type",
                         color_discrete_map=TYPE_COLORS, opacity=0.45, log_x=True, log_y=True,
                         custom_data=["area_name", "city", "price_text"],
                         category_orders={"property_type": ["House", "Flat"]})
        fig.update_traces(marker=dict(size=6),
                          hovertemplate="%{customdata[0]}, %{customdata[1]}<br>%{x:,.0f} sq ft"
                                        "<br>%{customdata[2]}<extra></extra>")
        fig.update_xaxes(title="Size (sq ft, log)")
        fig.update_yaxes(title="Price (PKR, log)")
        fig.update_layout(legend_title_text="")
        show_chart(style_figure(fig, 420, "Price vs size (5,000 random listings)"))
    with right:
        metric = st.radio("Rank areas by", ["Median price", "Median price per sq ft"],
                          horizontal=True, key="top_metric")
        column = "price" if metric == "Median price" else "price_per_sqft"
        top = data.groupby(["city", "area_name"]).agg(value=(column, "median"), listings=("price", "size"))
        top = top[top["listings"] >= 30].sort_values("value", ascending=False).head(10).reset_index()
        if top.empty:
            st.info("Not enough listings per area for these filters.")
        else:
            top = top.iloc[::-1]
            labels = top["area_name"] + ", " + top["city"]
            if column == "price":
                shown, text, axis_title = top["value"] / 1e7, [f"{v / 1e7:.1f} Cr" for v in top["value"]], "Crore"
            else:
                shown, text, axis_title = top["value"], [f"{v:,.0f}" for v in top["value"]], "PKR per sq ft"
            fig = go.Figure(go.Bar(x=shown, y=labels, orientation="h",
                                   marker=dict(color=BLUE, cornerradius=4), text=text,
                                   textposition="outside", customdata=top["listings"],
                                   hovertemplate="%{y}<br>%{text}<br>%{customdata} listings<extra></extra>"))
            fig.update_xaxes(title=axis_title, range=[0, shown.max() * 1.25])
            show_chart(style_figure(fig, 420, "Top 10 areas (at least 30 listings)"))


# ---------------------------------------------------------------
# AREA CLUSTERS TAB
# ---------------------------------------------------------------
def clusters_tab(clusters, cluster_info):
    if clusters.empty:
        st.info("Cluster file not found. Run `python src/run_pipeline.py` first.")
        return
    summary = clusters.groupby("category").agg(areas=("area_name", "size"),
                                               ppsf=("avg_price_per_sqft", "mean"),
                                               price=("median_price", "median"))
    cards = ""
    for category in config.CLUSTER_NAMES:
        if category in summary.index:
            row = summary.loc[category]
            cards += f"""
            <div class="result-card">
              <span class="badge badge-{category.lower()}">{category}</span>
              <div class="card-value">{int(row['areas'])} areas</div>
              <div class="card-note">Avg PKR {row['ppsf']:,.0f}/sq ft · typical home {utils.format_pkr(row['price'])}</div>
            </div>"""
    html(f'<div class="result-grid">{cards}</div>')

    with st.container(key="cluster_filters"):
        cities = sorted(clusters["city"].unique())
        chosen = st.multiselect("Show cities", cities, default=cities, key="cluster_cities")
    data = clusters[clusters["city"].isin(chosen)].copy()
    if data.empty:
        st.info("Select at least one city.")
        return
    data["price_text"] = data["median_price"].apply(utils.format_pkr)
    fig = px.scatter(data, x="pc1", y="pc2", color="category", size="listings", size_max=26,
                     color_discrete_map=CATEGORY_COLORS,
                     category_orders={"category": config.CLUSTER_NAMES},
                     custom_data=["area_name", "city", "listings", "avg_price_per_sqft", "price_text"])
    fig.update_traces(marker=dict(line=dict(color="#FFFFFF", width=1), opacity=0.85),
                      hovertemplate="<b>%{customdata[0]}</b>, %{customdata[1]}<br>"
                                    "%{customdata[2]} listings<br>Avg %{customdata[3]:,.0f} PKR/sq ft"
                                    "<br>Median price %{customdata[4]}<extra></extra>")
    explained = cluster_info.get("pca_explained_variance", [0, 0])
    fig.update_xaxes(title=f"PC1 ({explained[0] * 100:.0f}% of variance, mostly price level)")
    fig.update_yaxes(title=f"PC2 ({explained[1] * 100:.0f}% of variance)")
    fig.update_layout(legend_title_text="")
    show_chart(style_figure(fig, 520, "Areas grouped by K-Means (PCA 2D view, bubble = listings)"))
    html(f"""<div class="section-sub">K-Means grouped {cluster_info.get('n_areas', len(clusters))} areas
    (each with at least {config.MIN_LISTINGS_PER_AREA} listings) using average price per sq ft and median
    price. The elbow method pointed to k = {cluster_info.get('elbow_k', '?')}, and the best silhouette score
    near it was at k = {cluster_info.get('chosen_k', '?')} (silhouette {cluster_info.get('silhouette_at_k', 0):.2f}).
    Clusters are named by their average price per sq ft.</div>""")

    with st.expander("Search all clustered areas"):
        query = st.text_input("Search area", placeholder="e.g. DHA, Bahria, G-11")
        table = data[["city", "area_name", "category", "listings", "avg_price_per_sqft", "median_price"]]
        if query.strip():
            table = table[table["area_name"].str.contains(query.strip(), case=False, regex=False)]
        st.dataframe(table.sort_values("avg_price_per_sqft", ascending=False), hide_index=True,
                     width="stretch",
                     column_config={
                         "area_name": "Area", "city": "City", "category": "Category",
                         "listings": "Listings",
                         "avg_price_per_sqft": st.column_config.NumberColumn("Avg PKR/sq ft", format="localized"),
                         "median_price": st.column_config.NumberColumn("Median price (PKR)", format="localized"),
                     })


# ---------------------------------------------------------------
# MODEL REPORT TAB
# ---------------------------------------------------------------
def model_report_tab(metrics, hypothesis, journey, comparison):
    models = pd.DataFrame(metrics.get("models", []))
    if models.empty:
        st.info("metrics.json not found. Run `python src/run_pipeline.py` first.")
        return
    best = metrics["best_model"]
    html(f"""<div class="glass"><div class="section-title">Model comparison on {metrics['n_test']:,} unseen test homes</div>
    <div class="section-sub">80/20 split (random_state = 42). Models 2-4 learn log(price). Best model:
    <b>{best}</b>, saved as one sklearn Pipeline ({metrics.get('model_size_mb', 0):.1f} MB).</div></div>""")

    table = pd.DataFrame({
        "Model": models["model"],
        "MAE": models["MAE"].apply(utils.format_pkr),
        "RMSE": models["RMSE"].apply(utils.format_pkr),
        "R²": models["R2"].round(3),
        "MAPE": models["MAPE_percent"].round(1).astype(str) + "%",
        "Train R²": models["train_R2"].round(3),
    })
    st.dataframe(table, hide_index=True, width="stretch")

    fig = make_subplots(rows=1, cols=3, subplot_titles=("MAE (lower is better)", "RMSE (lower is better)",
                                                        "R² (higher is better)"), horizontal_spacing=0.08)
    for position, metric in enumerate(["MAE", "RMSE", "R2"], start=1):
        values = models[metric] / 1e7 if metric != "R2" else models[metric]
        colors = [BLUE if name == best else MUTED_BLUE for name in models["model"]]
        text = [f"{v:.2f} Cr" if metric != "R2" else f"{v:.3f}" for v in values]
        fig.add_trace(go.Bar(x=values, y=models["model"], orientation="h", text=text, textposition="outside",
                             textfont=dict(color="#0F2D2A"), cliponaxis=False,
                             marker=dict(color=colors, cornerradius=4), showlegend=False,
                             hovertemplate="%{y}: %{text}<extra></extra>"), row=1, col=position)
        fig.update_xaxes(range=[min(0, values.min()), values.max() * 1.35], row=1, col=position)
        if position > 1:
            fig.update_yaxes(showticklabels=False, row=1, col=position)
    style_figure(fig, 340)
    fig.update_layout(margin=dict(t=50))
    show_chart(fig)

    band = metrics["error_band"]
    html(f"""<div class="section-sub">Typical error (MAPE) of the best model is about
    {metrics['best_metrics']['MAPE_percent']:.0f}%. 80% of test homes were listed between
    {band['q10']:.2f}× and {band['q90']:.2f}× the predicted price. This is the "honest range" shown on the
    Predict tab.</div>""")

    if hypothesis:
        p_value = hypothesis["p_value"]
        not_normal = [row["city"] for row in hypothesis["normality_check"] if not row["looks_normal"]]
        normal_text = (f"normality rejected in {len(not_normal)} of {len(hypothesis['normality_check'])} cities"
                       if not_normal else "all cities look normal")
        p_text = "< 0.001" if p_value < 0.001 else f"{p_value:.4f}"
        html(f"""
        <div class="glass">
          <div class="section-title">Hypothesis test: does price per sq ft differ between cities?</div>
          <div class="section-sub"><b>H0:</b> {hypothesis['h0']}<br><b>H1:</b> {hypothesis['h1']}<br>
          <b>Checks:</b> {normal_text} (Shapiro-Wilk / D'Agostino);
          Levene p = {hypothesis['levene_p_value']:.3g} so variances are {'equal' if hypothesis['equal_variances'] else 'not equal'}.<br>
          <b>Test used:</b> {hypothesis['test_used']}, statistic = {hypothesis['statistic']:,.1f},
          p {p_text}, {hypothesis['effect_size_name']} = {hypothesis['effect_size']:.3f}
          ({hypothesis['effect_size_label']} effect), alpha = {hypothesis['alpha']}.</div>
          <div style="margin-top:0.4rem;">{hypothesis['conclusion']}</div>
        </div>""")

    left, right = st.columns(2, gap="large")
    with left:
        if not journey.empty:
            html('<div class="section-title">Data journey (rows after each cleaning step)</div>')
            journey_table = journey[["step", "rows_after", "rows_removed"]].rename(
                columns={"step": "Cleaning step", "rows_after": "Rows left", "rows_removed": "Removed"})
            st.dataframe(journey_table, hide_index=True, width="stretch", height=360)
    with right:
        if not comparison.empty:
            html('<div class="section-title">Primary (2018-19) vs secondary (June 2023) data</div>')
            fig = go.Figure()
            fig.add_trace(go.Bar(x=comparison["city"], y=comparison["primary_median_ppsf"],
                                 name="Primary 2018-19", marker=dict(color=BLUE, cornerradius=4)))
            fig.add_trace(go.Bar(x=comparison["city"], y=comparison["secondary_median_ppsf"],
                                 name="Secondary June 2023", marker=dict(color=ORANGE, cornerradius=4)))
            fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
            fig.update_yaxes(title="Median PKR per sq ft")
            show_chart(style_figure(fig, 330))

    html("""
    <div class="glass">
      <div class="section-title">Dataset notes and limitations</div>
      <div class="section-sub">
      • Prices are <b>asking prices</b> from listings, not final sale prices. Real deals often close lower.<br>
      • The main dataset was collected in 2018-2019. The June 2023 data shows prices per sq ft roughly 70-90%
        higher, so estimates are best read as <b>relative</b> values (cheap vs expensive), not today's market price.<br>
      • In this copy of the data many sizes lost their decimal point (4.8 marla stored as 48). We repaired them
        with two documented rules, checked against sizes written in listing URLs, but some errors may remain.<br>
      • Only five cities (Karachi, Lahore, Islamabad, Rawalpindi, Faisalabad), houses and flats, sale listings.<br>
      • Features such as age, condition, corner plot or furnishing are not in the data, which explains part of the error.
      </div>
    </div>
    """)


# ---------------------------------------------------------------
# ABOUT TAB
# ---------------------------------------------------------------
def about_tab(metrics):
    html(f"""
    <div class="glass">
      <div class="section-title">About this project</div>
      <div class="section-sub">
      <b>Zameen.com House Price Analyzer: Fair Price Estimation for Pakistani Properties</b><br>
      Introduction to Data Science Lab · BS IT · Fall 2026<br><br>
      The app estimates a fair asking price for a house or flat from its city, area, size and rooms,
      shows an honest price range, labels the neighbourhood as Cheap, Mid-range or Premium, and checks
      whether an asking price is Underpriced, Fair or Overpriced. All insights come from our own trained
      models. There is no chatbot and no paid API.
      </div>
    </div>
    <div class="result-grid">
      <div class="result-card"><div class="card-label">1 · Acquisition</div><div class="card-note">Two public Kaggle
        datasets of Zameen.com listings loaded with Pandas (no web scraping).</div></div>
      <div class="result-card"><div class="card-label">2 · Cleaning</div><div class="card-note">Sale only, houses and
        flats, units to sq ft, duplicates, decimal repair, 1.5×IQR outlier rule per city.</div></div>
      <div class="result-card"><div class="card-label">3 · Features</div><div class="card-note">Size in sq ft, price per
        sq ft, one-hot encoding, scaling, 80/20 split (random_state 42).</div></div>
      <div class="result-card"><div class="card-label">4 · EDA</div><div class="card-note">Distributions, city
        comparisons, price vs size, top areas, correlation heatmap.</div></div>
      <div class="result-card"><div class="card-label">5 · Hypothesis test</div><div class="card-note">Normality and
        Levene checks, then Kruskal-Wallis on price per sq ft across cities.</div></div>
      <div class="result-card"><div class="card-label">6 · Models</div><div class="card-note">Baseline, Linear Regression,
        Decision Tree, Random Forest. Best R² = {metrics.get('best_metrics', {}).get('R2', 0):.3f}.</div></div>
      <div class="result-card"><div class="card-label">7 · Clustering</div><div class="card-note">K-Means on area-level
        prices, elbow + silhouette, PCA 2D view.</div></div>
      <div class="result-card"><div class="card-label">8 · Web app</div><div class="card-note">This Streamlit app,
        deployable free on Streamlit Community Cloud.</div></div>
    </div>
    <div class="glass">
      <div class="section-title">Data sources</div>
      <div class="section-sub">
      • Primary: "Pakistan House Price Prediction" by Ebrahim Haque Bhatti (Kaggle), about 168,000 listings.<br>
      • Secondary: "Zameen.com Property Data Pakistan" by Saad Aziz (Kaggle), about 92,800 listings from June 2023,
        used only to compare city-level price per sq ft.<br>
      • Units: 1 marla = 272.25 sq ft, 1 kanal = 20 marla = 5,445 sq ft, 1 sq yd = 9 sq ft.
      </div>
    </div>
    """)


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
def load_dashboard_data():
    model, model_error = load_model()
    metrics = load_json_file(str(config.METRICS_FILE))
    city_areas = load_json_file(str(config.CITY_AREAS_FILE))
    importance = load_json_file(str(config.FEATURE_IMPORTANCE_FILE))
    hypothesis = load_json_file(str(config.HYPOTHESIS_FILE))
    cluster_info = load_json_file(str(config.CLUSTER_INFO_FILE))
    listings = load_csv_file(str(config.CLEAN_DATA_FILE))
    clusters = load_csv_file(str(config.AREA_CLUSTERS_FILE))
    journey = load_csv_file(str(config.DATA_JOURNEY_FILE))
    comparison = load_csv_file(str(config.CITY_COMPARISON_FILE))

    return {
        "model": model, "model_error": model_error, "metrics": metrics,
        "city_areas": city_areas, "importance": importance, "hypothesis": hypothesis,
        "cluster_info": cluster_info, "listings": listings, "clusters": clusters,
        "journey": journey, "comparison": comparison,
    }


def render_page(page, data, user):
    """Render one page inside the authenticated dashboard."""
    model = data["model"]
    metrics = data["metrics"]
    listings = data["listings"]
    if page == "Dashboard":
        dashboard_home(data, user)
    elif page == "Price Predictor":
        if model is None:
            st.warning(f"The model could not be loaded ({data['model_error']}). Predictions are disabled.")
        predict_tab(model, metrics, data["city_areas"], listings, data["clusters"],
                    data["cluster_info"], data["importance"], user)
    elif page == "Market Explorer":
        explorer_tab(listings)
    elif page == "Area Clusters":
        clusters_tab(data["clusters"], data["cluster_info"])
    elif page == "Model Report":
        model_report_tab(metrics, data["hypothesis"], data["journey"], data["comparison"])
    elif page == "My History":
        history_page(user)
    elif page == "About":
        about_tab(metrics)

    html("""<div class="disclaimer">Estimates are based on <b>asking prices</b> from Zameen.com listings, not final
    sale prices, and reflect the market at the time the data was collected (mainly 2018-2019). Use them as a
    guide, not as a valuation.</div>""")


def dashboard_home(data, user):
    metrics = data["metrics"]
    listings = data["listings"]
    user_name = html_lib.escape(user.get("name") or "there")
    ui.html(f'<div class="page-intro"><div><div class="eyebrow">YOUR PROPERTY OVERVIEW</div>'
            f'<h1>Dashboard</h1><p>Welcome back, {user_name}. Here’s your market snapshot.</p></div></div>')
    best = metrics.get("best_metrics", {})
    kpis = [
        ("Listings analysed", f"{metrics.get('n_listings', len(listings)):,}", "Across the available dataset"),
        ("Cities covered", f"{metrics.get('n_cities', 0)}", "Pakistan’s major urban markets"),
        ("Best model", metrics.get("best_model", "—"), "Selected on unseen test homes"),
        ("Model R²", f"{best.get('R2', 0):.3f}", "Test-set predictive fit"),
    ]
    cards = "".join(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}</div></div>' for label, value, note in kpis
    )
    ui.html(f'<div class="kpi-grid">{cards}</div>')

    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        ui.html('<div class="panel-heading"><h2>Market overview</h2><p>Typical asking prices by city</p></div>')
        if not listings.empty and {"city", "price"}.issubset(listings.columns):
            city_data = listings.groupby("city")["price"].median().sort_values().reset_index()
            fig = go.Figure(go.Bar(
                x=city_data["price"] / 1e7, y=city_data["city"], orientation="h",
                marker=dict(color=["#CFF1EA", "#A9E2D9", "#75CEC2", "#3DB9AC", "#0F766E"][:len(city_data)],
                            cornerradius=5),
                hovertemplate="%{y}: PKR %{x:.2f} Crore<extra></extra>",
            ))
            fig.update_xaxes(title="Median asking price (Crore)")
            show_chart(style_figure(fig, 340, "Median asking price by city"))
        else:
            st.info("Market listings are not available. Run the project pipeline to create them.")
    with right:
        ui.html('<div class="panel-heading"><h2>Quick predict</h2><p>Start with a few details</p></div>')
        cities = sorted(data["city_areas"].keys()) or ["Lahore"]
        with st.form("quick_predict_form"):
            city = st.selectbox("City", cities, key="quick_city")
            size = st.number_input("Approximate size", min_value=0.0, value=5.0, step=0.5,
                                   key="quick_size")
            unit = st.selectbox("Unit", ["Marla", "Kanal", "Sq ft"], key="quick_unit")
            submitted = st.form_submit_button("Continue to predictor", type="primary", width="stretch")
        if submitted:
            st.session_state["quick_prefill"] = {"city": city, "size": size, "unit": unit}
            st.session_state["selected_page"] = "Price Predictor"
            st.rerun()

    ui.html('<div class="panel-heading history-heading"><h2>Recent predictions</h2><p>Your last five estimates</p></div>')
    rows = db.get_predictions(user["key"], limit=5)
    if rows:
        table = pd.DataFrame(rows)
        table["price"] = table["price"].apply(utils.format_pkr)
        table["created_at"] = pd.to_datetime(table["created_at"]).dt.strftime("%b %d, %Y · %H:%M")
        table = table.rename(columns={"city": "City", "area": "Area", "size_label": "Size",
                                      "price": "Estimated price", "created_at": "Created"})
        st.dataframe(table[["City", "Area", "Size", "Estimated price", "Created"]],
                     hide_index=True, width="stretch")
    else:
        ui.html('<div class="empty-state">Your recent estimates will appear here after your first prediction.</div>')


def history_page(user):
    ui.html('<div class="page-intro"><div><div class="eyebrow">YOUR ESTIMATES</div><h1>My History</h1>'
            '<p>Review and download your saved prediction history.</p></div></div>')
    rows = db.get_predictions(user["key"])
    if not rows:
        ui.html('<div class="empty-state">No estimates yet. Your predictions will be saved here.</div>')
        return
    table = pd.DataFrame(rows)
    csv = table.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", csv, file_name="zameen_prediction_history.csv",
                       mime="text/csv", type="primary")
    table["price"] = table["price"].apply(utils.format_pkr)
    table["asking_price"] = table["asking_price"].apply(
        lambda value: utils.format_pkr(value) if pd.notna(value) else "—"
    )
    table["created_at"] = pd.to_datetime(table["created_at"]).dt.strftime("%b %d, %Y · %H:%M")
    table = table.rename(columns={"city": "City", "area": "Area", "size_label": "Size",
                                 "size_sqft": "Size (sq ft)", "price": "Estimated price",
                                 "asking_price": "Asking price", "created_at": "Created"})
    st.dataframe(table, hide_index=True, width="stretch")
