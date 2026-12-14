"""Public, data-led project showcase and entry point to the analyzer."""

import html
import json
import math
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

import auth
import ui


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FEATURE_LABELS = {
    "area_sqft": "Property size",
    "bathrooms": "Bathrooms",
    "bedrooms": "Bedrooms",
    "area_name": "Neighbourhood",
    "city": "City",
    "property_type": "Property type",
}


def _read_json(path):
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_project_data():
    return {
        "metrics": _read_json(MODELS_DIR / "metrics.json"),
        "hypothesis": _read_json(MODELS_DIR / "hypothesis_result.json"),
        "importance": _read_json(MODELS_DIR / "feature_importance.json"),
        "clusters": _read_json(MODELS_DIR / "cluster_info.json"),
        "areas": _read_json(MODELS_DIR / "city_areas.json"),
        "insights": _read_json(PROJECT_ROOT / "reports" / "eda_insights.json"),
    }


def _number(value, decimals=0, fallback="—"):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(number):
        return fallback
    return f"{number:,.{decimals}f}"


def _pkr(value):
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(amount):
        return "—"
    if amount >= 10_000_000:
        return f"PKR {amount / 10_000_000:.1f} Cr"
    if amount >= 100_000:
        return f"PKR {amount / 100_000:.1f} Lakh"
    return f"PKR {amount:,.0f}"


def _city_rows(hypothesis):
    records = hypothesis.get("normality_check", [])
    if not isinstance(records, list):
        return []
    rows = []
    for record in records:
        if not isinstance(record, dict):
            continue
        city = record.get("city")
        try:
            median = float(record["median_ppsf"])
        except (KeyError, TypeError, ValueError):
            continue
        if city and math.isfinite(median):
            rows.append((str(city), median))
    return sorted(rows, key=lambda row: row[1], reverse=True)


def _city_bars(rows):
    if not rows:
        return '<div class="editorial-empty">City-level results are unavailable in the saved project artifacts.</div>'
    largest = max(value for _, value in rows)
    bars = []
    for city, value in rows:
        width = max(0, min(100, value / largest * 100)) if largest else 0
        bars.append(
            f'<div class="city-bar-row"><div class="city-bar-label">'
            f'<span>{html.escape(city)}</span><b>PKR {_number(value)} / sq ft</b></div>'
            f'<div class="city-bar-track"><i style="width:{width:.1f}%"></i></div></div>'
        )
    return "".join(bars)


def _feature_bars(importance):
    values = importance.get("by_input", {})
    if not isinstance(values, dict) or not values:
        return '<div class="editorial-empty">Feature importance is unavailable in the saved project artifacts.</div>'
    numeric_values = []
    for key, value in values.items():
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            numeric_values.append((key, numeric))
    rows = []
    for key, value in sorted(numeric_values, key=lambda item: item[1], reverse=True)[:4]:
        percent = max(0, min(100, value * 100))
        label = FEATURE_LABELS.get(key, key.replace("_", " ").title())
        rows.append(
            f'<div class="importance-row"><div><span>{html.escape(label)}</span>'
            f'<b>{percent:.0f}%</b></div><i><span style="width:{percent:.1f}%"></span></i></div>'
        )
    return "".join(rows) or '<div class="editorial-empty">Feature importance is unavailable.</div>'


def _cluster_cards(clusters):
    summary = clusters.get("summary", [])
    if not isinstance(summary, list) or not summary:
        return '<div class="editorial-empty">Area cluster summaries are unavailable in the saved project artifacts.</div>'
    cards = []
    for item in summary:
        if not isinstance(item, dict):
            continue
        category = str(item.get("category", "Area tier"))
        safe_category = html.escape(category)
        cards.append(
            f'<article class="tier-card tier-{html.escape(category.lower().replace(" ", "-"))}">'
            f'<span class="tier-kicker">{safe_category} · {html.escape(_number(item.get("areas"))) } areas</span>'
            f'<strong>{html.escape(_pkr(item.get("median_price")))}</strong>'
            f'<span>median listed home price</span>'
            f'<small>PKR {html.escape(_number(item.get("avg_price_per_sqft")))} / sq ft average</small>'
            f'</article>'
        )
    return "".join(cards) or '<div class="editorial-empty">Area cluster summaries are unavailable.</div>'


def _show_figure(name, caption):
    path = FIGURES_DIR / name
    if path.is_file():
        st.image(str(path), caption=caption, width="stretch")
    else:
        ui.html(
            '<div class="figure-fallback"><span>Project figure</span>'
            f'<p>{html.escape(caption)}</p><small>{html.escape(name)} is not available in this copy.</small></div>'
        )


def _title_scene(metrics, clusters, importance, hypothesis, insights):
    best = metrics.get("best_metrics", {})
    if not isinstance(best, dict):
        best = {}
    summary = clusters.get("summary", [])
    tiers = []
    tier_counts = {}
    if isinstance(summary, list):
        for item in summary:
            if not isinstance(item, dict):
                continue
            category_value = str(item.get("category", "Area tier"))
            category = html.escape(category_value)
            areas = html.escape(_number(item.get("areas")))
            tier_counts[category_value] = areas
            tiers.append(f'<span><i></i>{category} <b>{areas}</b></span>')
    tier_markup = "".join(tiers) or "<span>Area price tiers</span>"
    listing_count = html.escape(_number(metrics.get("n_listings")))
    city_count = html.escape(_number(metrics.get("n_cities")))
    area_count = html.escape(_number(clusters.get("n_areas")))
    model_name = html.escape(str(metrics.get("best_model", "Saved model")))
    r2 = html.escape(_number(best.get("R2"), 3))
    mae = html.escape(_pkr(best.get("MAE")))
    feature_values = importance.get("by_input", {})
    if not isinstance(feature_values, dict):
        feature_values = {}
    try:
        size_importance = _number(float(feature_values["area_sqft"]) * 100)
    except (KeyError, TypeError, ValueError):
        size_importance = "—"
    city_rows = _city_rows(hypothesis)
    city_finding = (
        f'{html.escape(city_rows[0][0])} leads at PKR {html.escape(_number(city_rows[0][1]))}/sq ft; '
        f'{html.escape(city_rows[-1][0])} is lowest at PKR {html.escape(_number(city_rows[-1][1]))}/sq ft.'
        if city_rows else
        "City-level price-per-square-foot comparisons are unavailable."
    )
    p_value = hypothesis.get("p_value")
    p_text = "< 0.001" if isinstance(p_value, (int, float)) and p_value < 0.001 else _number(p_value, 3)
    pair_rows = hypothesis.get("posthoc_pairs", [])
    significant_pairs = (
        sum(bool(pair.get("significant")) for pair in pair_rows if isinstance(pair, dict))
        if isinstance(pair_rows, list) else 0
    )
    pair_count = len(pair_rows) if isinstance(pair_rows, list) else 0
    area_finding = insights.get("05_top10_expensive_areas.png")
    if not isinstance(area_finding, str) or not area_finding.strip():
        area_finding = "Neighbourhood-level findings are unavailable in the saved EDA report."
    tier_fallback = (
        f'Cheap {tier_counts.get("Cheap", "—")} · Mid-range {tier_counts.get("Mid-range", "—")} · '
        f'Premium {tier_counts.get("Premium", "—")}'
    )
    step_copy = (
        '<section class="step-copy is-active" data-step-copy="0" aria-hidden="false">'
        '<span class="step-kicker">01 / THE FAIR-PRICE QUESTION</span>'
        '<h2>A listing price needs context.</h2>'
        '<p>City, neighbourhood, property type, size and rooms all shape an asking price. This project turns '
        'public sale listings into a historic reference — not a live valuation or a promise of sale value.</p>'
        f'<div class="step-stat"><strong>{listing_count}</strong><span>cleaned sale listings</span></div>'
        f'<div class="step-footnote">{city_count} cities · Houses and flats · Public Kaggle data, no scraping</div>'
        '</section>'
        '<section class="step-copy" data-step-copy="1" aria-hidden="true">'
        '<span class="step-kicker">02 / THE MODEL</span>'
        '<h2>Size sets the baseline.<br>Place adds nuance.</h2>'
        '<p>The saved Random Forest learns from the six project inputs: city, area, property type, size, bedrooms '
        'and bathrooms. Feature importance describes this fitted model, not a causal effect.</p>'
        f'<div class="step-stat"><strong>R² {r2}</strong><span>{model_name} · held-out homes</span></div>'
        f'<div class="step-footnote">Property size: {html.escape(size_importance)}% importance · MAE {mae}</div>'
        '</section>'
        '<section class="step-copy" data-step-copy="2" aria-hidden="true">'
        '<span class="step-kicker">03 / THE NEIGHBOURHOOD MAP</span>'
        '<h2>One market.<br>Distinct local tiers.</h2>'
        '<p>K-Means groups area-level price signals into readable bands. The city test also found a small but '
        'significant difference in median price per square foot.</p>'
        f'<div class="step-stat"><strong>{area_count}</strong><span>clustered areas · k = {html.escape(_number(clusters.get("chosen_k")))}</span></div>'
        f'<div class="step-footnote">{html.escape(tier_fallback)} · {significant_pairs}/{pair_count} city pairs differ (p {html.escape(p_text)})</div>'
        f'<div class="step-insight">{html.escape(area_finding)}</div>'
        '</section>'
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
* {{ box-sizing: border-box; }}
html, body {{ width: 100%; height: 100%; margin: 0; overflow: hidden; background: transparent; }}
body {{ color: #292D28; font-family: Inter, "DM Sans", Arial, sans-serif; }}
.title-scene-stage {{
  --tilt-x: 0deg;
  --tilt-y: 0deg;
  position: relative;
  width: 100%;
  height: 510px;
  overflow: hidden;
  perspective: 1150px;
  isolation: isolate;
}}
.scene-glow {{
  position: absolute;
  inset: 5% 2%;
  border: 1px solid rgba(168, 111, 36, .12);
  border-radius: 48% 52% 46% 54% / 49% 43% 57% 51%;
  background:
    radial-gradient(ellipse at 50% 50%, rgba(229, 215, 187, .42), transparent 66%),
    radial-gradient(ellipse at 50% 100%, rgba(255, 254, 250, .55), transparent 55%);
  box-shadow: 0 0 0 26px rgba(168, 111, 36, .025), 0 0 0 54px rgba(101, 117, 107, .025);
}}
.orbit-frame {{
  position: absolute;
  z-index: 1;
  left: 61%;
  top: 50%;
  width: min(42vw, 490px);
  height: min(34vw, 390px);
  border: 1px solid rgba(168, 111, 36, .25);
  border-radius: 50%;
  box-shadow: 0 0 0 18px rgba(168, 111, 36, .035), inset 0 0 32px rgba(168, 111, 36, .04);
  transform: translate(-50%, -50%) rotate(-18deg);
  transition: transform 800ms cubic-bezier(.22, 1, .36, 1), width 800ms cubic-bezier(.22, 1, .36, 1);
}}
.orbit-frame--inner {{
  width: min(32vw, 365px);
  height: min(26vw, 300px);
  border-style: dashed;
  border-color: rgba(101, 117, 107, .24);
  box-shadow: none;
  transform: translate(-50%, -50%) rotate(18deg);
}}
#stage[data-step="1"] .orbit-frame--outer {{
  width: min(46vw, 530px);
  transform: translate(-48%, -50%) rotate(32deg);
}}
#stage[data-step="1"] .orbit-frame--inner {{ transform: translate(-48%, -50%) rotate(-28deg); }}
#stage[data-step="2"] .orbit-frame--outer {{
  width: min(38vw, 435px);
  transform: translate(-53%, -50%) rotate(68deg);
}}
#stage[data-step="2"] .orbit-frame--inner {{ transform: translate(-53%, -50%) rotate(-62deg); }}
.story-shell {{
  position: absolute;
  z-index: 5;
  top: 50%;
  left: 2.5%;
  display: grid;
  grid-template-columns: 39px minmax(0, 1fr);
  gap: 13px;
  width: min(440px, 42%);
  min-height: 330px;
  padding: 17px 18px 16px 14px;
  border: 1px solid rgba(229, 222, 208, .94);
  border-radius: 18px;
  background: rgba(255, 254, 250, .91);
  box-shadow: 0 18px 44px rgba(65, 57, 42, .11);
  backdrop-filter: blur(14px);
  transform: translateY(-50%);
}}
.step-rail {{
  position: relative;
  display: grid;
  align-content: center;
  gap: 9px;
}}
.step-rail::before {{
  content: "";
  position: absolute;
  left: 15px;
  top: 28px;
  bottom: 28px;
  width: 1px;
  background: #DED4C2;
}}
.step-trigger {{
  position: relative;
  z-index: 1;
  display: grid;
  justify-items: center;
  gap: 5px;
  min-height: 61px;
  padding: 5px 1px;
  border: 0;
  border-radius: 10px;
  background: transparent;
  color: #8A877C;
  cursor: pointer;
  font: 700 8px Inter, Arial, sans-serif;
  transition: color .35s ease, transform .35s ease;
}}
.step-trigger > span:first-child {{
  display: grid;
  width: 27px;
  height: 27px;
  place-items: center;
  border: 1px solid #D9D0BE;
  border-radius: 50%;
  background: #FFFEFA;
  font-size: 8px;
  transition: background .35s ease, color .35s ease, border-color .35s ease, transform .45s cubic-bezier(.22, 1, .36, 1);
}}
.step-trigger > span:last-child {{ max-width: 39px; text-align: center; line-height: 1.15; }}
.step-trigger:hover {{ color: #A86F24; }}
.step-trigger:focus-visible {{ outline: 2px solid #A86F24; outline-offset: 2px; }}
.step-trigger.is-active {{ color: #A86F24; transform: scale(1.04); }}
.step-trigger.is-active > span:first-child {{
  border-color: #A86F24;
  background: #A86F24;
  color: #FFFEFA;
  box-shadow: 0 0 0 5px rgba(168, 111, 36, .12);
}}
.step-copy-stack {{ position: relative; min-height: 292px; }}
.step-copy {{
  position: absolute;
  inset: 0;
  opacity: 0;
  visibility: hidden;
  transform: translateY(13px);
  transition: opacity 380ms ease, transform 620ms cubic-bezier(.22, 1, .36, 1), visibility 380ms;
}}
.step-copy.is-active {{ opacity: 1; visibility: visible; transform: translateY(0); }}
.step-kicker {{ display: block; color: #A86F24; font-size: 8px; font-weight: 700; letter-spacing: .12em; line-height: 1.5; }}
.step-copy h2 {{ margin: 12px 0 9px; color: #292D28; font: 400 clamp(20px, 2.3vw, 27px)/1.08 Georgia, serif; letter-spacing: -.025em; }}
.step-copy p {{ margin: 0; color: #73756C; font: 400 10px/1.65 Inter, Arial, sans-serif; }}
.step-stat {{ display: flex; align-items: baseline; flex-wrap: wrap; gap: 5px 9px; margin-top: 17px; }}
.step-stat strong {{ color: #292D28; font: 400 24px Georgia, serif; white-space: nowrap; }}
.step-stat span {{ color: #73756C; font: 600 9px/1.35 Inter, Arial, sans-serif; }}
.step-footnote {{ margin-top: 8px; color: #8A877C; font: 500 8px/1.5 Inter, Arial, sans-serif; }}
.step-insight {{ margin-top: 8px; color: #65756B; font: 500 8px/1.45 Inter, Arial, sans-serif; }}
.scene-world {{
  position: absolute;
  inset: 0;
  transform-style: preserve-3d;
  transform: rotateX(var(--tilt-y)) rotateY(var(--tilt-x));
  transition: transform 650ms cubic-bezier(.16, 1, .3, 1);
}}
.scene-svg {{
  position: absolute;
  inset: 0 0 0 8%;
  width: 100%;
  height: 100%;
  overflow: visible;
  filter: drop-shadow(0 22px 18px rgba(62, 54, 39, .09));
}}
.parcel-shadow {{ fill: rgba(91, 77, 52, .12); }}
.parcel-base {{ fill: #E5D8C0; stroke: #C8B99D; stroke-width: 1.5; }}
.parcel-top {{ fill: url(#parcelFill); stroke: #C8B99D; stroke-width: 1.5; }}
.parcel-grid {{ fill: none; stroke: rgba(107, 111, 94, .28); stroke-width: 1.3; }}
.street {{ fill: none; stroke: #F7F1E5; stroke-width: 15; stroke-linecap: round; }}
.street-edge {{ fill: none; stroke: rgba(168, 111, 36, .22); stroke-width: 1; stroke-dasharray: 4 7; }}
.price-layers {{
  opacity: 0;
  transform: translateY(12px);
  transform-box: fill-box;
  transform-origin: center;
  transition: opacity 650ms ease, transform 800ms cubic-bezier(.22, 1, .36, 1);
}}
.price-layers polygon {{ stroke: rgba(168, 111, 36, .48); stroke-width: 1; }}
.cluster-nodes {{
  opacity: 0;
  transform: scale(.78);
  transform-box: fill-box;
  transform-origin: center;
  transition: opacity 500ms ease, transform 800ms cubic-bezier(.22, 1, .36, 1);
}}
.cluster-nodes path {{ fill: none; stroke: #8C9A84; stroke-width: 1.5; stroke-dasharray: 4 6; }}
.cluster-nodes circle {{ fill: #FFFEFA; stroke: #A86F24; stroke-width: 2.5; }}
.cluster-nodes circle:nth-of-type(2) {{ stroke: #8C9A84; }}
.cluster-nodes circle:nth-of-type(3) {{ stroke: #C99C5C; }}
.house-form {{
  transform-box: fill-box;
  transform-origin: center;
  transition: transform 850ms cubic-bezier(.22, 1, .36, 1);
}}
#stage[data-step="1"] .price-layers {{ opacity: .9; transform: translateY(0); }}
#stage[data-step="1"] .house-form {{ transform: translateY(-8px) rotate(2deg) scale(1.03); }}
#stage[data-step="2"] .price-layers {{ opacity: .3; transform: translateY(-6px); }}
#stage[data-step="2"] .cluster-nodes {{ opacity: 1; transform: scale(1); }}
#stage[data-step="2"] .house-form {{ transform: translateX(13px) rotate(-2deg) scale(.96); }}
.home-roof {{ fill: #C99C5C; stroke: #A86F24; stroke-width: 1.5; }}
.home-side-a {{ fill: #F4EBDD; stroke: #B89B70; stroke-width: 1.4; }}
.home-side-b {{ fill: #E5D3B4; stroke: #B89B70; stroke-width: 1.4; }}
.home-small {{ fill: #DADCCF; stroke: #879183; stroke-width: 1.2; }}
.window {{ fill: #F9F5EB; stroke: #AA8A5E; stroke-width: 1; }}
.data-thread {{ fill: none; stroke: #A86F24; stroke-width: 2; stroke-dasharray: 7 11; opacity: .63; animation: threadFlow 18s linear infinite; }}
.data-thread-alt {{ stroke: #72816F; stroke-width: 1.4; stroke-dasharray: 3 10; animation-duration: 23s; }}
.node {{ fill: #FFFEFA; stroke: #A86F24; stroke-width: 2.5; transform-box: fill-box; transform-origin: center; animation: nodeBreathe 3.8s ease-in-out infinite alternate; }}
.scene-label {{ position: absolute; top: 5.2%; right: 5.2%; color: #73756C; font-size: 9px; font-weight: 700; letter-spacing: .16em; }}
.scene-label::before {{ content: ""; display: inline-block; width: 18px; height: 1px; margin: 0 8px 3px 0; background: #A86F24; }}
.scene-card {{
  position: absolute;
  z-index: 2;
  display: grid;
  gap: 3px;
  width: clamp(140px, 37%, 180px);
  min-width: 0;
  padding: 12px 15px;
  border: 1px solid rgba(229, 222, 208, .95);
  border-radius: 14px;
  background: rgba(255, 254, 250, .92);
  box-shadow: 0 13px 32px rgba(65, 57, 42, .1);
  backdrop-filter: blur(12px);
  animation: cardFloat 6s ease-in-out infinite;
}}
.scene-card span {{ color: #73756C; font-size: 8px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }}
.scene-card strong {{ color: #292D28; font: 400 21px Georgia, serif; white-space: nowrap; }}
.scene-card small {{ max-width: 100%; color: #73756C; font-size: 9px; overflow-wrap: anywhere; }}
.scene-card--model {{ top: 9%; left: 56%; transform: translateZ(28px) rotate(-2deg); }}
.scene-card--count {{ right: 3%; bottom: 16%; transform: translateZ(34px) rotate(2deg); animation-delay: -2.7s; }}
.scene-tier-list {{
  position: absolute;
  z-index: 2;
  left: 53%;
  bottom: 5%;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  max-width: 88%;
}}
.scene-tier-list span {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 7px 9px;
  border: 1px solid rgba(229, 222, 208, .96);
  border-radius: 99px;
  background: rgba(255, 254, 250, .9);
  color: #5F6259;
  font-size: 8px;
  white-space: nowrap;
}}
.scene-tier-list b {{ color: #A86F24; font-weight: 700; }}
.scene-tier-list i {{ width: 6px; height: 6px; border-radius: 50%; background: #8C9A84; }}
.scene-tier-list span:nth-child(2) i {{ background: #C99C5C; }}
.scene-tier-list span:nth-child(3) i {{ background: #A86F24; }}
@keyframes threadFlow {{ to {{ stroke-dashoffset: -160; }} }}
@keyframes nodeBreathe {{ from {{ transform: scale(.88); }} to {{ transform: scale(1.18); }} }}
@keyframes cardFloat {{ 0%, 100% {{ margin-top: 0; }} 50% {{ margin-top: -8px; }} }}
@media (max-width: 640px) {{
  .title-scene-stage {{ height: 740px; }}
  .story-shell {{
    top: 12px;
    left: 3%;
    width: 94%;
    min-height: 222px;
    grid-template-columns: 31px minmax(0, 1fr);
    gap: 8px;
    padding: 11px 11px 10px 8px;
    transform: none;
  }}
  .step-rail {{ gap: 4px; }}
  .step-rail::before {{ left: 12px; top: 22px; bottom: 22px; }}
  .step-trigger {{ min-height: 52px; font-size: 7px; }}
  .step-trigger > span:first-child {{ width: 23px; height: 23px; font-size: 7px; }}
  .step-trigger > span:last-child {{ max-width: 31px; }}
  .step-copy-stack {{ min-height: 198px; }}
  .step-copy h2 {{ margin: 8px 0 6px; font-size: 20px; }}
  .step-copy p {{ font-size: 9px; line-height: 1.48; }}
  .step-stat {{ margin-top: 10px; }}
  .step-stat strong {{ font-size: 20px; }}
  .step-stat span, .step-footnote, .step-insight {{ font-size: 7px; }}
  .scene-world {{ inset: 218px 0 0; }}
  .scene-svg {{ inset: 0; width: 100%; }}
  .orbit-frame {{ left: 50%; top: 67%; width: 85vw; height: 62vw; }}
  .orbit-frame--inner {{ width: 66vw; height: 48vw; }}
  .scene-card, .scene-tier-list {{ display: none; }}
}}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; scroll-behavior: auto !important; }}
}}
</style>
</head>
<body>
<div class="title-scene-stage" id="stage" data-step="0" role="region" aria-label="Interactive three-step project walkthrough">
  <div class="scene-glow"></div>
  <div class="orbit-frame orbit-frame--outer"></div>
  <div class="orbit-frame orbit-frame--inner"></div>
  <div class="story-shell" id="story">
    <nav class="step-rail" aria-label="Project walkthrough steps">
      <button class="step-trigger is-active" type="button" data-step-target="0" aria-current="step" aria-label="Step 1: the fair-price question">
        <span>01</span><span>Fair price</span>
      </button>
      <button class="step-trigger" type="button" data-step-target="1" aria-label="Step 2: the prediction model">
        <span>02</span><span>Model</span>
      </button>
      <button class="step-trigger" type="button" data-step-target="2" aria-label="Step 3: neighbourhood clusters">
        <span>03</span><span>Areas</span>
      </button>
    </nav>
    <div class="step-copy-stack">{step_copy}</div>
  </div>
  <div class="scene-world" id="world" aria-hidden="true">
    <span class="scene-label">LAND, HOMES &amp; PRICE SIGNALS</span>
    <svg class="scene-svg" viewBox="0 0 760 520" role="presentation">
      <defs>
        <linearGradient id="parcelFill" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#F6F0E4"/><stop offset="1" stop-color="#E9E0D0"/>
        </linearGradient>
        <linearGradient id="threadFill" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#A86F24" stop-opacity=".03"/>
          <stop offset="1" stop-color="#A86F24" stop-opacity=".8"/>
        </linearGradient>
      </defs>
      <ellipse cx="382" cy="298" rx="275" ry="155" fill="rgba(168,111,36,.05)"/>
      <path class="data-thread" d="M66 310 C145 256 193 338 275 282 S406 228 474 274 S590 320 696 218"/>
      <path class="data-thread data-thread-alt" d="M87 353 C184 395 231 307 321 348 S464 394 536 309 S628 264 692 291"/>
      <g>
        <polygon class="parcel-shadow" points="83,311 380,139 677,311 380,483" transform="translate(0 17)"/>
        <polygon class="parcel-base" points="83,311 380,139 677,311 380,483"/>
        <polygon class="parcel-top" points="83,294 380,122 677,294 380,466"/>
        <path class="street" d="M104 300 380 141 654 299"/>
        <path class="street-edge" d="M104 300 380 141 654 299"/>
        <path class="parcel-grid" d="M143 329 439 157M202 363 498 191M261 397 557 225M320 431 616 259"/>
        <path class="parcel-grid" d="M142 260 439 432M202 226 499 398M262 192 559 364M322 158 618 330"/>
        <path class="parcel-grid" d="M173 277 469 449M263 225 559 397M353 173 649 345"/>
        <path class="street" d="M279 352 461 247"/>
        <path class="street-edge" d="M279 352 461 247"/>
      </g>
      <g class="price-layers">
        <polygon points="278,331 384,269 490,331 384,393" fill="#D9C08F" fill-opacity=".72"/>
        <polygon points="296,332 384,281 472,332 384,383" fill="#E8D5B4" fill-opacity=".82"/>
        <polygon points="314,332 384,292 454,332 384,373" fill="#F6EBDD" fill-opacity=".92"/>
      </g>
      <g class="house-form">
        <polygon class="home-side-a" points="319,246 390,287 390,348 319,307"/>
        <polygon class="home-side-b" points="390,287 465,244 465,305 390,348"/>
        <polygon class="home-roof" points="319,246 390,204 465,244 390,287"/>
        <path class="window" d="M335 264 352 274 352 292 335 282Z"/>
        <path class="window" d="M362 280 379 290 379 308 362 298Z"/>
        <path class="window" d="M407 286 426 275 426 295 407 306Z"/>
        <path class="window" d="M436 270 453 260 453 280 436 290Z"/>
        <path d="M378 315 397 326 397 347 378 336Z" fill="#B78643" stroke="#A86F24" stroke-width="1"/>
        <path d="M309 242 390 194 476 241" fill="none" stroke="#A86F24" stroke-width="2"/>
      </g>
      <g class="house-form" opacity=".84">
        <polygon class="home-small" points="221,303 260,281 301,304 262,327"/>
        <polygon class="home-side-a" points="221,303 262,327 262,358 221,334"/>
        <polygon class="home-side-b" points="262,327 301,304 301,335 262,358"/>
        <polygon class="home-roof" points="221,303 260,281 301,304 262,327"/>
      </g>
      <g class="cluster-nodes">
        <path d="M220 241 300 277 535 228 557 314 442 370 286 365"/>
        <circle cx="220" cy="241" r="8"/>
        <circle cx="300" cy="277" r="8"/>
        <circle cx="535" cy="228" r="8"/>
        <circle cx="557" cy="314" r="8"/>
        <circle cx="442" cy="370" r="8"/>
        <circle cx="286" cy="365" r="8"/>
      </g>
      <circle class="node" cx="203" cy="246" r="5"/>
      <circle class="node" cx="548" cy="286" r="5" style="animation-delay:.7s"/>
      <circle class="node" cx="505" cy="180" r="4" style="animation-delay:1.2s"/>
    </svg>
    <div class="scene-card scene-card--model">
      <span>Best model · test fit</span>
      <strong>R² {r2}</strong>
      <small>{model_name}</small>
    </div>
    <div class="scene-card scene-card--count">
      <span>Clean sale listings</span>
      <strong>{listing_count}</strong>
      <small>Across the saved project dataset</small>
    </div>
    <div class="scene-tier-list">{tier_markup}</div>
  </div>
</div>
<script>
(() => {{
  const stage = document.getElementById("stage");
  const story = document.getElementById("story");
  const world = document.getElementById("world");
  if (!stage || !story || !world) return;
  const triggers = Array.from(story.querySelectorAll("[data-step-target]"));
  const copies = Array.from(story.querySelectorAll("[data-step-copy]"));
  const setStep = (step) => {{
    stage.dataset.step = step;
    triggers.forEach((trigger) => {{
      const active = trigger.dataset.stepTarget === step;
      trigger.classList.toggle("is-active", active);
      if (active) trigger.setAttribute("aria-current", "step");
      else trigger.removeAttribute("aria-current");
    }});
    copies.forEach((copy) => {{
      const active = copy.dataset.stepCopy === step;
      copy.classList.toggle("is-active", active);
      copy.setAttribute("aria-hidden", String(!active));
    }});
  }};
  triggers.forEach((trigger) => trigger.addEventListener("click", () => setStep(trigger.dataset.stepTarget)));
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  stage.addEventListener("pointermove", (event) => {{
    const bounds = stage.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width - 0.5;
    const y = (event.clientY - bounds.top) / bounds.height - 0.5;
    world.style.setProperty("--tilt-x", `${{(x * 7).toFixed(2)}}deg`);
    world.style.setProperty("--tilt-y", `${{(-y * 5).toFixed(2)}}deg`);
  }});
  stage.addEventListener("pointerleave", () => {{
    world.style.setProperty("--tilt-x", "0deg");
    world.style.setProperty("--tilt-y", "0deg");
  }});
}})();
</script>
</body>
</html>"""


def _open_analyzer(page):
    if "user" not in st.session_state:
        st.session_state["user"] = auth.continue_as_guest()
    st.session_state["selected_page"] = page
    st.session_state["route"] = "dashboard"
    st.rerun()


def _open_auth():
    st.session_state["route"] = "auth"
    st.rerun()


def render():
    data = _load_project_data()
    metrics = data["metrics"]
    best = metrics.get("best_metrics", {})
    if not isinstance(best, dict):
        best = {}
    clusters = data["clusters"]
    hypothesis = data["hypothesis"]
    city_rows = _city_rows(hypothesis)
    top_city = city_rows[0] if city_rows else None
    bottom_city = city_rows[-1] if city_rows else None
    error_band = metrics.get("error_band", {})
    if not isinstance(error_band, dict):
        error_band = {}
    pair_rows = hypothesis.get("posthoc_pairs", [])
    significant_pairs = (
        sum(bool(pair.get("significant")) for pair in pair_rows if isinstance(pair, dict))
        if isinstance(pair_rows, list) else 0
    )
    p_value = hypothesis.get("p_value")
    p_text = "< 0.001" if isinstance(p_value, (int, float)) and p_value < 0.001 else _number(p_value, 3)
    r2 = _number(best.get("R2"), 3)
    mae = _pkr(best.get("MAE"))
    rmse = _pkr(best.get("RMSE"))
    mape = _number(best.get("MAPE_percent"), 1)
    q10 = _number(error_band.get("q10"), 2)
    q90 = _number(error_band.get("q90"), 2)

    with st.container(key="landing_page"):
        with st.container(key="landing_navbar"):
            nav = st.columns([3.2, 0.95, 1.35], vertical_alignment="center")
            with nav[0]:
                ui.html(
                    f'<div class="editorial-brand-row"><div class="editorial-brand">{ui.logo()}'
                    '<span>Zameen <b>Analyzer</b></span></div>'
                    '<nav class="editorial-nav" aria-label="Page sections">'
                    '<a href="#how-it-works">How it works</a>'
                    '<a href="#project-findings">Key findings</a>'
                    '<a href="#proposal-summary">Project brief</a></nav></div>'
                )
            with nav[1]:
                if st.button("Sign in", key="landing_signin"):
                    _open_auth()
            with nav[2]:
                if st.button("Get started", type="primary", key="landing_signup"):
                    _open_auth()

        st.markdown('<div class="landing-scroll-progress" aria-hidden="true"></div>', unsafe_allow_html=True)
        with st.container(key="landing_stage"):
            clean_count = _number(metrics.get("n_listings"))
            city_count = _number(metrics.get("n_cities", len(data["areas"])))
            ui.html(
                '<section class="entry-title-panel">'
                '<div class="editorial-kicker"><span></span> Zameen.com listing data · Pakistan</div>'
                '<h1>Zameen House Price<br><em>Analyzer</em></h1>'
                '<p class="entry-subtitle">Fair Price Estimation for Pakistani Properties</p>'
                '<p class="entry-summary">A data-led reference for comparing asking prices, city patterns and '
                'neighbourhood signals — built from public listings, not completed sales or live market quotes.</p>'
                f'<div class="hero-proof"><span>{clean_count} cleaned sale listings</span>'
                f'<span>{city_count} cities</span><span>Historic asking prices</span></div>'
                '</section>'
            )
            with st.container(key="landing_hero_actions"):
                google_col, analyzer_col = st.columns([1, 1], gap="small")
                google_configured = auth.google_is_configured()
                with google_col:
                    if google_configured:
                        if st.button(
                            "Sign in with Google",
                            key="landing_google_login",
                            width="stretch",
                        ):
                            st.login("google")
                    else:
                        st.button(
                            "Sign in with Google",
                            key="landing_google_login_disabled",
                            disabled=True,
                            width="stretch",
                        )
                with analyzer_col:
                    if st.button(
                        "Enter Analyzer",
                        type="primary",
                        key="landing_enter_analyzer",
                        width="stretch",
                    ):
                        _open_analyzer("Dashboard")
            if not google_configured:
                st.caption("Google sign-in requires OAuth values in .streamlit/secrets.toml.")
            ui.html(
                '<div class="entry-quick-links">'
                '<a class="quiet-anchor" href="#how-it-works">How it works <span>↓</span></a>'
                '<a class="quiet-anchor" href="#project-findings">View key findings <span>↓</span></a>'
                '</div>'
            )
            with st.container(key="landing_title_scene"):
                components.html(
                    _title_scene(metrics, clusters, data["importance"], hypothesis, data["insights"]),
                    height=520,
                    scrolling=False,
                )

        stats = [
            ("Clean listings", _number(metrics.get("n_listings")), "houses and flats for sale"),
            ("Markets covered", _number(metrics.get("n_cities", len(data["areas"]))), "major Pakistani cities"),
            ("Best test R²", r2, "Random Forest · held-out homes"),
            ("Area names", _number(metrics.get("n_areas")), "in the prediction dataset"),
        ]
        stat_markup = "".join(
            f'<div class="editorial-stat"><span>{html.escape(label)}</span>'
            f'<strong>{html.escape(value)}</strong><small>{html.escape(note)}</small></div>'
            for label, value, note in stats
        )
        ui.html(f'<div class="editorial-stats">{stat_markup}</div>')

        ui.html(
            '<section id="how-it-works" class="process-intro story-reveal">'
            '<div class="process-intro-heading"><div class="section-kicker">A CLEARER WAY TO READ LISTINGS</div>'
            '<h2>From scattered listings<br><em>to useful context.</em></h2></div>'
            '<p>Pakistani home listings vary widely by location, land size and room count. This project turns '
            'public asking-price data into an estimate and supporting market signals — a reference point, '
            'not a substitute for an inspection or current valuation.</p>'
            '<div class="process-steps">'
            '<article><span>01</span><h3>Make data comparable</h3><p>Clean sale listings, standardize property sizes, '
            'and focus on houses and flats.</p></article>'
            '<article><span>02</span><h3>Test and compare</h3><p>Explore city patterns, test price differences, '
            'and compare four regression approaches.</p></article>'
            '<article><span>03</span><h3>Estimate and map</h3><p>Use the best-performing model for estimates and '
            'group neighbourhoods into three price tiers.</p></article>'
            '</div></section>'
        )

        market_left, market_right = st.columns([0.92, 1.08], gap="large", vertical_alignment="center")
        with market_left:
            ui.html(
                '<section id="project-findings" class="story-section story-reveal">'
                '<div class="section-kicker">01 / MARKET TEXTURE</div>'
                '<h2>Five cities.<br><em>Different price rhythms.</em></h2>'
                '<p class="section-copy">The project tested whether median price per square foot is alike '
                'across cities. The saved hypothesis results show the city-by-city medians below.</p>'
                f'<div class="city-bars">{_city_bars(city_rows)}</div>'
                '<p class="chart-note">Median asking price per sq ft · hypothesis-test sample</p>'
                '</section>'
            )
        with market_right:
            with st.container(key="landing_city_figure"):
                _show_figure(
                    "02_avg_price_by_city.png",
                    "Average and median listing price by city, from the project EDA.",
                )

        market_finding = (
            f'{html.escape(top_city[0])} has the highest median in the hypothesis sample '
            f'(PKR {html.escape(_number(top_city[1]))}/sq ft); '
            f'{html.escape(bottom_city[0])} is lowest (PKR {html.escape(_number(bottom_city[1]))}/sq ft).'
            if top_city and bottom_city else
            'City-level price-per-square-foot comparisons are unavailable in the saved artifacts.'
        )
        ui.html(
            f'<div class="finding-strip"><span class="finding-mark">A</span>'
            f'<div><b>{market_finding}</b>'
            f'<small>These are historic listing patterns, not a live quote or a sale-price guarantee.</small></div>'
            f'<span class="finding-arrow">↗</span></div>'
        )

        model_left, model_right = st.columns([1.05, 0.95], gap="large", vertical_alignment="center")
        with model_left:
            ui.html(
                f'<section id="model-notes" class="story-section story-reveal">'
                f'<div class="section-kicker">02 / WHAT SHAPES A VALUE</div>'
                f'<h2>Size leads.<br><em>Place adds nuance.</em></h2>'
                f'<p class="section-copy">Feature importance from the saved Random Forest shows how its '
                f'inputs contributed to predictions in this fitted model.</p>'
                f'<div class="importance-chart">{_feature_bars(data["importance"])}</div>'
                f'<div class="model-callouts">'
                f'<div><span>Typical absolute error</span><b>{html.escape(mae)}</b>'
                f'<small>MAE on {_number(metrics.get("n_test"))} held-out listings</small></div>'
                f'<div><span>Observed 10th–90th band</span><b>{q10}× – {q90}×</b>'
                f'<small>prediction multipliers in the test set</small></div>'
                f'</div></section>'
                f'<div class="metric-footnote"><span>RMSE <b>{html.escape(rmse)}</b></span>'
                f'<span>MAPE <b>{mape}%</b></span></div>'
            )
        with model_right:
            with st.container(key="landing_model_figure"):
                _show_figure(
                    "09_model_comparison.png",
                    "Held-out comparison of the baseline, Linear Regression, Decision Tree and Random Forest.",
                )

        cluster_left, cluster_right = st.columns([1.1, 0.9], gap="large", vertical_alignment="center")
        with cluster_left:
            ui.html(
                f'<section class="story-section story-reveal">'
                f'<div class="section-kicker">03 / NEIGHBOURHOOD TIERS</div>'
                f'<h2>One map.<br><em>Three price bands.</em></h2>'
                f'<p class="section-copy">K-Means grouped {_number(clusters.get("n_areas"))} areas using '
                f'average price per square foot and median '
                f'price. The final groups are named Cheap, Mid-range and Premium.</p>'
                f'<div class="tier-grid">{_cluster_cards(clusters)}</div>'
                f'<div class="cluster-note">Elbow k = {html.escape(_number(clusters.get("elbow_k")))} · '
                f'chosen k = {html.escape(_number(clusters.get("chosen_k")))} · '
                f'silhouette = {html.escape(_number(clusters.get("silhouette_at_k"), 3))}</div>'
                f'</section>'
            )
        with cluster_right:
            with st.container(key="landing_cluster_figure"):
                _show_figure(
                    "12_area_clusters_pca.png",
                    "Area-level K-Means groups shown in a two-dimensional PCA view.",
                )

        area_left, area_right = st.columns([0.92, 1.08], gap="large", vertical_alignment="center")
        with area_left:
            insight = data["insights"].get("05_top10_expensive_areas.png")
            if not isinstance(insight, str) or not insight.strip():
                insight = "The EDA area ranking is unavailable in this copy of the project."
            ui.html(
                f'<section class="story-section story-reveal area-spotlight">'
                f'<div class="section-kicker">04 / A CLOSER LOOK</div>'
                f'<h2>Neighbourhood changes<br><em>the conversation.</em></h2>'
                f'<p class="section-copy">{html.escape(insight)}</p>'
                f'<div class="area-chip-row"><span>E-7 · Islamabad</span>'
                f'<span>DHA Defence · model feature</span>'
                f'<span>Area is an explicit model input</span></div>'
                f'</section>'
            )
        with area_right:
            with st.container(key="landing_area_figure"):
                _show_figure(
                    "05_top10_expensive_areas.png",
                    "Ten highest-median areas with at least 30 listings in the EDA.",
                )

        pairs_note = (
            f'{significant_pairs} of {len(pair_rows)} city pairs differ significantly after Bonferroni correction.'
            if isinstance(pair_rows, list) and pair_rows else
            'Pairwise comparison details are unavailable in the saved hypothesis results.'
        )
        effect_size = hypothesis.get("effect_size")
        ui.html(
            f'<section id="proposal-summary" class="proposal-panel story-reveal">'
            f'<div class="proposal-copy"><div class="section-kicker">THE PROJECT, IN BRIEF</div>'
            f'<h2>From public listings<br><em>to a fair-price lens.</em></h2>'
            f'<p>Using public Kaggle datasets (no web scraping), the proposal set out to clean Zameen.com listings, '
            f'explore city and area patterns, '
            f'test whether price per sq ft differs between cities, compare regression models, and group '
            f'neighbourhoods into readable price categories.</p>'
            f'<div class="workflow-line"><span>Clean</span><i></i><span>Explore</span><i></i>'
            f'<span>Test</span><i></i><span>Estimate</span><i></i><span>Cluster</span></div></div>'
            f'<div class="proposal-result"><span>HYPOTHESIS RESULT</span>'
            f'<b>Kruskal–Wallis · H = {_number(hypothesis.get("statistic"))}</b>'
            f'<p>p {html.escape(p_text)} · epsilon² {html.escape(_number(effect_size, 3))} '
            f'({html.escape(str(hypothesis.get("effect_size_label", "effect size unavailable")))})</p>'
            f'<small>{html.escape(pairs_note)}</small></div>'
            f'</section>'
        )
        ui.html(
            '<p class="editorial-disclaimer">The primary listings are mostly from 2018–2019 and contain asking prices, '
            'not completed sales. The EDA found the June 2023 secondary dataset had roughly 85% higher median '
            'price per sq ft across the shared cities. Treat estimates as historical market guidance, not a current valuation.</p>'
        )

        with st.container(key="landing_final_cta"):
            cta_left, cta_right = st.columns([1.3, 0.7], vertical_alignment="center")
            with cta_left:
                ui.html(
                    '<div class="final-editorial-copy"><span>YOUR NEXT STEP</span>'
                    '<h2>Take the analysis<br>for a closer look.</h2>'
                    '<p>Try a property estimate, compare markets, or inspect the underlying model report.</p></div>'
                )
            with cta_right:
                if st.button(
                    "Enter Analyzer",
                    type="primary",
                    key="landing_final_launch",
                    width="stretch",
                ):
                    _open_analyzer("Dashboard")
                if st.button("Read the model report", key="landing_final_report", width="stretch"):
                    _open_analyzer("Model Report")
        ui.html(
            '<footer class="editorial-footer"><span>Zameen House Price Analyzer</span>'
            '<span>Independent analysis of public property listings · BS IT · Fall 2026</span></footer>'
        )
