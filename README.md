# Forecasting-GDP-Growth-Based-on-Energy-Consumption-A-Regression-Approach
This project tests whether energy use can predict annual GDP growth, using 182 countries over 2000-2023. Trained on 2000-2018 and tested on 2019-2023, a neural network performed best (test R² = 0.173), beating the mean baseline. Energy growth carried most of the signal, while energy levels barely correlated with GDP growth.

# %% Cell 1: Imports
import itertools, os
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import statsmodels.api as sm

os.makedirs("images", exist_ok=True)


# %% Cell 2: Phase 2 - Load and merge the data
core = ["primary_energy_consumption", "energy_per_capita",
        "electricity_demand", "population"]
YEARS = range(2000, 2024)  # 24 years

# Energy features: OWID energy dataset (built on EIA data)
energy = pd.read_csv(
    "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv")
raw = energy.copy()
energy = energy.dropna(subset=["iso_code"]).rename(columns={"iso_code": "iso3"})
energy = energy[~energy["iso3"].str.startswith("OWID")]   # drop aggregates
energy = energy[energy["year"].isin(YEARS)].dropna(subset=core)

# Target: World Bank WDI GDP growth (annual %)
url = ("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.KD.ZG"
       "?format=json&per_page=20000&date=2000:2023")
rows = requests.get(url).json()[1]
gdp = pd.DataFrame([{"iso3": r["countryiso3code"], "year": int(r["date"]),
                     "gdp_growth": r["value"]}
                    for r in rows if r["countryiso3code"]])
gdp = gdp.dropna(subset=["gdp_growth"])

# Merge, then keep only countries present in ALL 24 years
df = energy.merge(gdp, on=["iso3", "year"], how="inner")
counts = df.groupby("iso3")["year"].nunique()
df = df[df["iso3"].isin(counts[counts == len(YEARS)].index)]

print("Countries (N):", df["iso3"].nunique())
print("Years:", df["year"].min(), "-", df["year"].max())
print("Samples (country-years):", len(df))
print("Features used:", len(core), "+ 1 label")

cols = ["gdp_growth"] + core
print(df[cols].dtypes)

# Save the cleaned panel for later phases
df = df[["iso3", "year"] + cols].sort_values(["iso3", "year"])
df.to_csv("cleaned_panel.csv", index=False)


# %% Cell 3: Phase 2 - Samples, summary stats, missing data
print(df[["iso3", "year"] + cols].head(10))
print(df[cols].describe().loc[["mean", "min", "max", "std"]])

# Missing values before and after cleaning
print(raw[core].isnull().sum())
print(df[cols].isnull().sum())

# Figure: GDP growth over time for representative countries
plt.figure()
for c in ["USA", "CHN", "DEU", "BRA"]:
    sub = df[df["iso3"] == c]
    plt.plot(sub["year"], sub["gdp_growth"], label=c)
plt.xlabel("Year"); plt.ylabel("GDP growth (%)"); plt.legend()
plt.savefig("images/gdp_growth_samples.png", dpi=200)
plt.show()

# Figure: correlation heat map (original four features + label)
plt.figure()
corr = df[cols].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png", dpi=200)
plt.show()


# %% Cell 4: Phase 3 - Engineered features and correlation matrix
df = pd.read_csv("cleaned_panel.csv").sort_values(["iso3", "year"])

# Year-over-year growth within each country
g = df.groupby("iso3")
df["energy_growth"] = g["primary_energy_consumption"].pct_change() * 100
df["elec_growth"] = g["electricity_demand"].pct_change() * 100
for c in ["energy_growth", "elec_growth"]:
    df[c] = df[c].replace([np.inf, -np.inf], np.nan).clip(-30, 30)

cols = ["gdp_growth", "primary_energy_consumption", "energy_per_capita",
        "electricity_demand", "population", "energy_growth", "elec_growth"]
corr = df[cols].corr()
plt.figure(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation matrix (Pearson)")
plt.tight_layout()
plt.savefig("images/phase3_correlation_matrix.png", dpi=200)
plt.show()

# Spearman check mentioned in the report
print("Spearman energy_per_capita vs gdp_growth:",
      df[["energy_per_capita", "gdp_growth"]].corr(method="spearman").iloc[0, 1])


# %% Cell 5: Phase 3 - Visualizations
# Plot 1: distribution of the label
plt.figure()
plt.hist(df["gdp_growth"], bins=60)
plt.axvline(df["gdp_growth"].median(), color="red", ls="--",
            label=f"Median = {df['gdp_growth'].median():.2f}%")
plt.xlabel("GDP growth (%)"); plt.ylabel("Number of country-years"); plt.legend()
plt.show()

# Plot 2: country averages, energy per capita vs GDP growth
a = df.groupby("iso3").agg(pc=("energy_per_capita", "mean"),
                           gdp=("gdp_growth", "mean"))
x = np.log10(a["pc"]); fit = linregress(x, a["gdp"])
plt.figure()
plt.scatter(x, a["gdp"], s=12, alpha=0.6)
xs = np.linspace(x.min(), x.max(), 100)
plt.plot(xs, fit.intercept + fit.slope * xs, color="red",
         label=f"r = {fit.rvalue:.2f}, R$^2$ = {fit.rvalue**2:.2f}")
plt.xlabel("log10 average energy per capita (kWh), 2000-2023")
plt.ylabel("Average GDP growth (%)"); plt.legend()
plt.show()

# Plot 3: energy growth vs GDP growth (all country-years)
gg = df.dropna(subset=["energy_growth"])
fit3 = linregress(gg["energy_growth"], gg["gdp_growth"])
plt.figure()
plt.scatter(gg["energy_growth"], gg["gdp_growth"], alpha=0.25, s=8)
xs = np.linspace(-30, 30, 100)
plt.plot(xs, fit3.intercept + fit3.slope * xs, color="red",
         label=f"r = {fit3.rvalue:.2f}, R$^2$ = {fit3.rvalue**2:.3f}")
plt.xlabel("Primary energy growth (%, year over year, clipped to +/-30)")
plt.ylabel("GDP growth (%)"); plt.legend()
plt.show()

# Plot 4: yearly averages
y = df.groupby("year").agg(gdp=("gdp_growth", "mean"),
                           eg=("energy_growth", "mean"))
plt.figure(figsize=(9, 4))
plt.plot(y.index, y["gdp"], marker="o", label="Mean GDP growth")
plt.plot(y.index, y["eg"], marker="s", label="Mean primary energy growth")
plt.axhline(0, color="gray", lw=0.8)
plt.xlabel("Year"); plt.ylabel("Percent"); plt.legend()
plt.show()
print("Correlation of yearly means:", y["gdp"].corr(y["eg"].dropna()))


# %% Cell 6: Phase 4 - Data prep, time-based split, models
pe, el = "primary_energy_consumption", "electricity_demand"
df = df.dropna(subset=["energy_growth", "elec_growth"])
feats = [pe, "energy_per_capita", "population", "energy_growth", "elec_growth"]

train = df[df["year"] <= 2018]
test = df[df["year"] >= 2019]
Xtr, ytr = train[feats], train["gdp_growth"]
Xte, yte = test[feats], test["gdp_growth"]
print("Train rows:", len(train), "Test rows:", len(test))

sc = StandardScaler
models = {
    "Baseline (mean)": DummyRegressor(),
    "Linear regression": make_pipeline(sc(), LinearRegression()),
    "Polynomial (deg 2)": make_pipeline(sc(), PolynomialFeatures(2),
                                        LinearRegression()),
    "ANN": make_pipeline(sc(),
                         MLPRegressor(hidden_layer_sizes=(32, 16),
                                      activation="tanh",
                                      learning_rate_init=0.001, max_iter=500,
                                      early_stopping=True, random_state=42)),
}

results = {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    p_tr, p_te = m.predict(Xtr), m.predict(Xte)
    results[name] = (r2_score(yte, p_te), mean_squared_error(yte, p_te))
    print(name,
          "train R2 %.3f MSE %.2f" % (r2_score(ytr, p_tr),
                                      mean_squared_error(ytr, p_tr)),
          "| test R2 %.3f MSE %.2f" % (r2_score(yte, p_te),
                                       mean_squared_error(yte, p_te)))

# Linear model coefficients (standardized features)
lin = models["Linear regression"].named_steps["linearregression"]
print(dict(zip(feats, lin.coef_.round(2))))

# Figure: test R2 and MSE comparison
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
names = list(results)
ax[0].bar(names, [results[n][0] for n in names]); ax[0].set_ylabel("Test R$^2$")
ax[1].bar(names, [results[n][1] for n in names], color="tab:orange")
ax[1].set_ylabel("Test MSE")
for a_ in ax: a_.tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.show()

# Figure: predicted vs actual for the ANN (test set)
p = models["ANN"].predict(Xte)
plt.figure(figsize=(5.5, 5.5))
plt.scatter(yte, p, alpha=0.3, s=8)
plt.plot([-20, 20], [-20, 20], "r--", label="Perfect prediction")
plt.xlim(-20, 20); plt.ylim(-20, 20)
plt.xlabel("Actual GDP growth (%)"); plt.ylabel("Predicted GDP growth (%)")
plt.title("ANN (test set, clipped to +/-20)"); plt.legend()
plt.show()


# %% Cell 7: Phase 4 - Hyperparameter tuning (validation 2015-2018)
sub = df[df["year"] <= 2014]
val = df[(df["year"] >= 2015) & (df["year"] <= 2018)]

# Polynomial degree 1-5
poly_rows = []
for d in range(1, 6):
    m = make_pipeline(StandardScaler(), PolynomialFeatures(d), LinearRegression())
    m.fit(sub[feats], sub["gdp_growth"])
    val_mse = mean_squared_error(val["gdp_growth"], m.predict(val[feats]))
    m.fit(Xtr, ytr)  # retrain on 2000-2018 for train/test scores
    ptr, pte = m.predict(Xtr), m.predict(Xte)
    poly_rows.append((d, val_mse, r2_score(ytr, ptr), r2_score(yte, pte),
                      mean_squared_error(ytr, ptr), mean_squared_error(yte, pte)))
    print(d, "val MSE %.2f" % val_mse)
poly_df = pd.DataFrame(poly_rows, columns=["degree", "val_mse", "train_r2",
                                           "test_r2", "train_mse", "test_mse"])
print(poly_df.round(3))

# Figure: effect of polynomial degree
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(poly_df["degree"], poly_df["train_r2"], "o-", label="Train")
ax[0].plot(poly_df["degree"], poly_df["test_r2"], "s-", label="Test")
ax[0].set_ylim(-0.6, 0.5); ax[0].axhline(0, color="gray", lw=0.8)
ax[0].set_xlabel("Polynomial degree"); ax[0].set_ylabel("R$^2$"); ax[0].legend()
ax[1].plot(poly_df["degree"], poly_df["train_mse"], "o-", label="Train")
ax[1].plot(poly_df["degree"], poly_df["test_mse"], "s-", label="Test")
ax[1].set_yscale("log")
ax[1].set_xlabel("Polynomial degree"); ax[1].set_ylabel("MSE (log scale)")
ax[1].legend()
plt.tight_layout(); plt.show()

# ANN grid: 8 combinations
ann_rows = []
for hl, lr, act in itertools.product([(16,), (32, 16)], [0.001, 0.01],
                                     ["relu", "tanh"]):
    def make():
        return make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=hl, activation=act,
                                          learning_rate_init=lr, max_iter=500,
                                          early_stopping=True, random_state=42))
    m = make().fit(sub[feats], sub["gdp_growth"])
    val_mse = mean_squared_error(val["gdp_growth"], m.predict(val[feats]))
    m = make().fit(Xtr, ytr)
    ptr, pte = m.predict(Xtr), m.predict(Xte)
    ann_rows.append((hl, lr, act, val_mse, r2_score(ytr, ptr), r2_score(yte, pte),
                     mean_squared_error(ytr, ptr), mean_squared_error(yte, pte)))
ann_df = pd.DataFrame(ann_rows, columns=["layers", "lr", "activation", "val_mse",
                                         "train_r2", "test_r2", "train_mse",
                                         "test_mse"])
print(ann_df.round(3))

# ANN with the course-notebook settings, for comparison
nb = make_pipeline(StandardScaler(),
                   MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                                learning_rate_init=0.001, alpha=0.01,
                                max_iter=500, early_stopping=True,
                                random_state=42)).fit(Xtr, ytr)
print("Course-notebook ANN test R2: %.3f MSE: %.2f" %
      (r2_score(yte, nb.predict(Xte)), mean_squared_error(yte, nb.predict(Xte))))


# %% Cell 8: Final phase - PCA
def build(model, pca_k=None):
    steps = [StandardScaler()]
    if pca_k:
        steps.append(PCA(n_components=pca_k))
    return make_pipeline(*steps, model)

pca = PCA().fit(StandardScaler().fit_transform(train[feats]))
print(pca.explained_variance_ratio_.round(3))
print(pca.explained_variance_ratio_.cumsum().round(3))
print(pd.DataFrame(pca.components_, columns=feats).round(2))  # loadings

# Figure: variance explained
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(range(1, 6), pca.explained_variance_ratio_)
ax[0].set_xlabel("Principal component"); ax[0].set_ylabel("Explained variance ratio")
ax[1].plot(range(1, 6), pca.explained_variance_ratio_.cumsum(), "o-")
ax[1].axhline(0.95, color="red", ls="--", label="95%")
ax[1].set_xlabel("Number of components")
ax[1].set_ylabel("Cumulative explained variance"); ax[1].legend()
plt.tight_layout(); plt.show()

def tune_and_score(pca_k):
    out = {}
    # Linear
    m = build(LinearRegression(), pca_k).fit(Xtr, ytr)
    out["Linear"] = m
    # Polynomial: choose degree on validation
    best_d, best_v = None, np.inf
    for d in range(1, 6):
        mm = build(make_pipeline(PolynomialFeatures(d), LinearRegression()), pca_k)
        mm.fit(sub[feats], sub["gdp_growth"])
        v = mean_squared_error(val["gdp_growth"], mm.predict(val[feats]))
        if v < best_v: best_d, best_v = d, v
    out["Polynomial (deg %d)" % best_d] = build(
        make_pipeline(PolynomialFeatures(best_d), LinearRegression()),
        pca_k).fit(Xtr, ytr)
    # ANN: choose grid setting on validation
    best, best_v = None, np.inf
    for hl, lr, act in itertools.product([(16,), (32, 16)], [0.001, 0.01],
                                         ["relu", "tanh"]):
        mk = lambda: build(MLPRegressor(hidden_layer_sizes=hl, activation=act,
                                        learning_rate_init=lr, max_iter=500,
                                        early_stopping=True, random_state=42),
                           pca_k)
        v = mean_squared_error(val["gdp_growth"],
                               mk().fit(sub[feats], sub["gdp_growth"])
                               .predict(val[feats]))
        if v < best_v: best, best_v = mk, v
    out["ANN"] = best().fit(Xtr, ytr)
    return out

pca_rows = []
for k, label in [(None, "Original (5)"), (4, "PCA (4)"), (3, "PCA (3)")]:
    for name, m in tune_and_score(k).items():
        ptr, pte = m.predict(Xtr), m.predict(Xte)
        pca_rows.append((label, name, r2_score(ytr, ptr), r2_score(yte, pte),
                         mean_squared_error(ytr, ptr), mean_squared_error(yte, pte)))
print(pd.DataFrame(pca_rows, columns=["features", "model", "train_r2", "test_r2",
                                      "train_mse", "test_mse"]).round(3))


# %% Cell 9: Final phase - Hypothesis testing (OLS p-values)
Xs = pd.DataFrame(StandardScaler().fit_transform(train[feats]),
                  columns=feats, index=train.index)
ols = sm.OLS(train["gdp_growth"], sm.add_constant(Xs)).fit()
print(ols.summary().tables[1])
print("F-test p-value:", ols.f_pvalue)

# Retrain the best ANN on the significant features only
sig = ["energy_growth", "elec_growth", "population"]

def ann():
    return make_pipeline(StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=(32, 16),
                                      activation="tanh", learning_rate_init=0.001,
                                      max_iter=500, early_stopping=True,
                                      random_state=42))

rows = []
for label, fs in [("All 5 features", feats), ("3 significant only", sig)]:
    m = ann().fit(train[fs], ytr)
    ptr, pte = m.predict(train[fs]), m.predict(test[fs])
    rows.append((label, r2_score(ytr, ptr), r2_score(yte, pte),
                 mean_squared_error(ytr, ptr), mean_squared_error(yte, pte),
                 np.sqrt(mean_squared_error(yte, pte)),
                 mean_absolute_error(ytr, ptr), mean_absolute_error(yte, pte)))
print(pd.DataFrame(rows, columns=["features", "train_r2", "test_r2", "train_mse",
                                  "test_mse", "test_rmse", "train_mae",
                                  "test_mae"]).round(3))

import pandas as pd, requests

core = ["primary_energy_consumption", "energy_per_capita",
        "electricity_demand", "population"]
YEARS = range(2000, 2024)

# Energy features (Our World in Data, built on EIA data)
energy = pd.read_csv(
    "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv")
energy = energy.dropna(subset=["iso_code"]).rename(columns={"iso_code": "iso3"})
energy = energy[~energy["iso3"].str.startswith("OWID")]
energy = energy[energy["year"].isin(YEARS)].dropna(subset=core)

# Target (World Bank WDI GDP growth, annual %)
url = ("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.KD.ZG"
       "?format=json&per_page=20000&date=2000:2023")
rows = requests.get(url).json()[1]
gdp = pd.DataFrame([{"iso3": r["countryiso3code"], "year": int(r["date"]),
                     "gdp_growth": r["value"]}
                    for r in rows if r["countryiso3code"]])
gdp = gdp.dropna(subset=["gdp_growth"])

# Merge and keep only countries with all 24 years
df = energy.merge(gdp, on=["iso3", "year"], how="inner")
counts = df.groupby("iso3")["year"].nunique()
df = df[df["iso3"].isin(counts[counts == len(YEARS)].index)]

df = df[["iso3", "year", "gdp_growth"] + core].sort_values(["iso3", "year"])
df.to_csv("cleaned_panel.csv", index=False)
print(df.shape, df["iso3"].nunique(), "countries")  # expect (4368, 7) and 182
