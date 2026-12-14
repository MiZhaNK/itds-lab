# Zameen.com House Price Analyzer
### Fair Price Estimation for Pakistani Properties
*Introduction to Data Science Lab · BS IT · Fall 2026*

A complete data science project built on public Kaggle datasets of Zameen.com listings (no web scraping).
It cleans about 168,000 listings, explores the market, tests whether price per square foot differs between
cities, trains and compares four price models, groups neighbourhoods into **Cheap / Mid-range / Premium**,
and serves everything in a light, responsive Streamlit web app that estimates a fair price and judges an
asking price as **Underpriced / Fair / Overpriced**.

---

## Project structure

```
zameen-house-price-analyzer/
  README.md
  requirements.txt
  .gitignore
  .streamlit/config.toml        light theme for the app
  .streamlit/secrets.toml.example Google OAuth configuration template
  data/raw/README.txt           where to put the 2 Kaggle files
  data/processed/               generated: clean data, data journey, clusters, comparison
  models/                       generated: model.joblib, metrics.json, feature_importance.json, ...
  reports/figures/              generated: 13 PNG charts
  src/config.py                 paths, column-name candidates, units, settings
  src/utils.py                  loader, unit conversion, PKR Lakh/Crore formatter
  src/clean_data.py             step 1-2: load + clean (prints the data journey)
  src/features.py               step 3: features, encoding, scaling, 80/20 split
  src/eda.py                    step 4: charts + written insights (+ primary vs secondary)
  src/hypothesis_test.py        step 5: normality, Levene, Kruskal-Wallis / ANOVA
  src/train_model.py            step 6: baseline, Linear Regression, Decision Tree, Random Forest
  src/clustering.py             step 7: K-Means on areas, elbow + silhouette, PCA
  src/run_pipeline.py           runs everything in order
  notebooks/walkthrough.py      "# %%" cells that show the data after every step
  app/app.py                    Streamlit router and session state
  app/auth.py                   local account and Google sign-in
  app/db.py                     local SQLite account and prediction history
  app/dashboard.py              prediction, market, cluster and model-report views
  app/landing.py                3D title entry and artifact-backed project showcase
  app/style.css                 responsive landing-page and analyzer themes
```

## The 8 project steps

| # | Step | What we did |
|---|------|-------------|
| 1 | Acquisition | Loaded both CSVs with Pandas. A smart loader matches real column names (`COLUMN_CANDIDATES`) and also splits text sizes like `"5 Marla"`. |
| 2 | Cleaning | Sale only → houses and flats → missing/zero values → units to sq ft (1 marla = 272.25 sq ft, 1 kanal = 20 marla, 1 sq yd = 9 sq ft) → duplicates → **lost-decimal repair** → impossible room counts → **one outlier rule: 1.5×IQR on log values inside each city** (price, size and price per sq ft). |
| 3 | Features | Area in sq ft, price per sq ft, one-hot encoding (rare areas grouped), log + standard scaling of size, 80/20 split with `random_state=42`. |
| 4 | EDA | Price distribution (normal + log), average price and price per sq ft by city, price vs size, top 10 areas, correlation heatmap, each with a written insight. |
| 5 | Hypothesis test | Shapiro-Wilk + D'Agostino normality, Levene, then Kruskal-Wallis (because data is not normal), epsilon² effect size, Bonferroni post-hoc. |
| 6 | Models | Baseline (mean), Linear Regression, Decision Tree, Random Forest. Models learn log(price). Best saved as ONE sklearn Pipeline. |
| 7 | Clustering | Area-level K-Means on average price per sq ft and median price, k from elbow + silhouette, named by price per sq ft, PCA 2D view. |
| 8 | Web app | Streamlit app with Predict, Market Explorer, Area Clusters, Model Report and About tabs. |

**Interesting data issue:** in this copy of the primary data, every size is a whole number of marla, and many
decimals were lost (4.8 marla, a common 120 sq yd Karachi plot, was stored as 48 marla). We confirmed this
against sizes written inside listing URLs and repaired it with two documented rules in `clean_data.py`
(physically impossible flat sizes, and price per sq ft more than √10 times below the city/type median). On URL-verified
listings the repair fixed 93 of 95 broken sizes and wrongly changed 5 of 146 correct ones.

---

## Setup (Windows, VS Code)

1. Install Python 3.10 or newer.
2. Open the `zameen-house-price-analyzer` folder in VS Code and open a terminal (`Ctrl + ~`).
3. (Recommended) create a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Install the libraries (includes Streamlit and Authlib):
   ```
   pip install -r requirements.txt
   ```
5. Put the two Kaggle files (zip or csv) in `data/raw/`. See `data/raw/README.txt`.

## Run the pipeline

```
python src/run_pipeline.py
```
This takes about 1.5 minutes and creates everything in `data/processed/`, `models/` and `reports/figures/`.
Each step can also be run alone, e.g. `python src/eda.py` (run `clean_data.py` first).

### Walkthrough notebook
Open `notebooks/walkthrough.py` in VS Code and click **Run Cell** above each `# %%` (needs `pip install ipykernel`),
or convert it to a real notebook for Jupyter:
```
pip install jupytext notebook
jupytext --to notebook notebooks/walkthrough.py
jupyter notebook notebooks/walkthrough.ipynb
```

## Run the app

```
streamlit run app/app.py
```
The app opens on a warm, interactive 3D title page at http://localhost:8501. Select **Enter Analyzer** to
open the workspace as a guest, or use **Sign in with Google** to enter with a personal account and keep a
prediction history. Google sign-in is available directly on the title page after OAuth is configured below.
Use the dashboard sidebar's **3D Title Page** action to return to the project entry page. The title scene
responds to pointer movement and step selection; system reduced-motion preferences are respected.
Email/password accounts and prediction history are stored locally in `app/users.db`; passwords are salted
PBKDF2-HMAC hashes and are never stored as plain text.

### Configure Google sign-in

1. In Google Cloud Console, create an OAuth 2.0 Client ID for a **Web application** and add
   `http://localhost:8501/oauth2callback` as an authorized redirect URI.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
3. Replace `cookie_secret`, `client_id`, and `client_secret` with your own values. Keep `secrets.toml`
   private; it is ignored by Git.
4. Restart Streamlit. The Google sign-in button becomes available when the required fields are present.
   For deployment, configure the same values in the hosting provider's secret manager and use the exact
   public app URL plus `/oauth2callback` as the Google redirect URI.

## Deploy on Streamlit Community Cloud (free)

1. Run the pipeline once so `data/processed/` and `models/` exist (the model is about 16 MB).
2. Push the project to a **public GitHub repository**. The raw CSVs are ignored by `.gitignore`;
   `data/processed/` and `models/` must be committed because the app reads them.
   ```
   git init
   git add .
   git commit -m "Zameen House Price Analyzer"
   git branch -M main
   git remote add origin https://github.com/<your-username>/zameen-house-price-analyzer.git
   git push -u origin main
   ```
3. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, choose the repository,
   branch `main` and main file path `app/app.py`, then **Deploy**.
4. If the model fails to load on the cloud, pin scikit-learn to the version you trained with
   (check with `python -c "import sklearn; print(sklearn.__version__)"`), e.g. `scikit-learn==1.8.0`
   in `requirements.txt`, then push again.

---

## Results

| Item | Result |
|------|--------|
| Raw listings (primary) | 168,446 |
| Clean sale listings (houses + flats) | 75,567 in 5 cities, 1,405 area names |
| Best model | Random Forest, R² = 0.892, MAE = PKR 44.9 Lakh, MAPE = 22% (test set, 15,114 homes) |
| Other models | Linear Regression R² = 0.878, Decision Tree R² = 0.875, Baseline R² = 0.000 |
| Honest range | 80% of test homes were listed between 0.72× and 1.40× the prediction |
| Most important input | Size (59% of Random Forest importance), then bathrooms (15%) |
| Hypothesis test | Kruskal-Wallis H = 3,106, p < 0.001, epsilon² = 0.041 (small): price per sq ft differs between cities; 9 of 10 city pairs differ |
| Clustering | 457 areas, elbow k = 4, best silhouette near it k = 3 (0.386): 144 Cheap, 252 Mid-range, 61 Premium |
| Primary vs secondary | June 2023 median price per sq ft is about 85% higher than 2018-19 in the same 5 cities |

Screenshots for the report: run the walkthrough cells and the app, then add images here.

## Limitations

- Prices are **asking prices** from listings, not final sale prices.
- The primary data is from 2018-2019, so estimates are best used as relative values; the June 2023 data is about 85% higher per sq ft.
- Some sizes may still be wrong after the lost-decimal repair.
- Only 5 cities, houses and flats, and no information on age, condition, corner plots or furnishing.

## Tools
Python, Pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Plotly, Streamlit, Joblib.
