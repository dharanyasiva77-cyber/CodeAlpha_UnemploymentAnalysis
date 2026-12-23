# Unemployment Analysis in India - CodeAlpha Data Science Task 2
# Every number in the results comes from the real dataset (data/Unemployment_in_India.csv).

from pathlib import Path                 # to build file and folder paths

import matplotlib.pyplot as plt          # for graphs
import pandas as pd                      # for tables (DataFrames)
import seaborn as sns                    # for the heatmap

pd.set_option("display.width", 200)      # show wide tables fully
pd.set_option("display.max_columns", None)

# ---------- Folders ----------
BASE_DIR = Path(__file__).parent                       # folder where this file is saved
DATA_FILE = BASE_DIR / "data" / "Unemployment_in_India.csv"
if not DATA_FILE.exists():                             # if the CSV is next to this file instead
    DATA_FILE = BASE_DIR / "Unemployment_in_India.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)                        # create outputs folder if missing

insights = []                                          # we collect result sentences here


def say(text):
    """Print a line and also remember it for insights.txt"""
    print(text)
    insights.append(text)


# =====================================================
# STEP 1: LOAD THE DATA
# =====================================================
# encoding="utf-8-sig" removes a hidden character at the start of this file
df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

print("=" * 60)
print("STEP 1: LOAD THE DATA")
print("=" * 60)
print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:\n", df.head())

# =====================================================
# STEP 2: UNDERSTAND THE DATA
# =====================================================
print("\n" + "=" * 60)
print("STEP 2: UNDERSTAND THE DATA")
print("=" * 60)
df.columns = df.columns.str.strip()                    # remove spaces around column names
print("Columns:", list(df.columns))
print("\nData types:\n", df.dtypes)
print("\nMissing values per column (before cleaning):\n", df.isnull().sum())

# =====================================================
# STEP 3: CLEAN THE DATA
# =====================================================
print("\n" + "=" * 60)
print("STEP 3: CLEAN THE DATA")
print("=" * 60)

rows_before = len(df)
df = df.dropna(how="all")                              # drop rows that are completely empty
print("Completely empty rows removed:", rows_before - len(df))

# Remove extra spaces inside the text columns
for col in ["Region", "Frequency", "Area"]:
    df[col] = df[col].str.strip()

# Convert the Date text (like " 31-05-2019") into a real date
df["Date"] = pd.to_datetime(df["Date"].str.strip(), format="%d-%m-%Y")

# Give the columns shorter names (easier to type)
df = df.rename(columns={
    "Estimated Unemployment Rate (%)": "Unemployment_Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour_Participation",
})

print("Missing values left:", int(df.isnull().sum().sum()))
print("Duplicate rows left:", int(df.duplicated().sum()))
print("Rows after cleaning:", len(df))

# Helpful new columns
df["Month"] = df["Date"].dt.to_period("M").astype(str)     # example: 2020-04
df["Month_Name"] = df["Date"].dt.month_name()              # example: April


def covid_period(date):
    """Put every month into Before / During / After COVID lockdown.
    India's nationwide lockdown began on 25 March 2020."""
    if date < pd.Timestamp("2020-04-01"):
        return "Before"                                    # May 2019 - Mar 2020
    elif date < pd.Timestamp("2020-06-01"):
        return "During"                                    # Apr - May 2020
    else:
        return "After"                                     # Jun 2020


df["Period"] = df["Date"].apply(covid_period)
period_order = ["Before", "During", "After"]

# =====================================================
# STEP 4: EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================
print("\n" + "=" * 60)
print("STEP 4: EXPLORATORY DATA ANALYSIS")
print("=" * 60)
print("Number of regions:", df["Region"].nunique())
print("Date range:", df["Date"].min().date(), "to", df["Date"].max().date())
print("Number of months:", df["Month"].nunique())
print("\nRows per Area:\n", df["Area"].value_counts())
print("\nSummary statistics:\n",
      df[["Unemployment_Rate", "Employed", "Labour_Participation"]].describe().round(2))

# =====================================================
# STEP 5: RESULTS FROM THE REAL DATA
# =====================================================
print("\n" + "=" * 60)
print("STEP 5: KEY RESULTS (calculated from the dataset)")
print("=" * 60)

rate = "Unemployment_Rate"

# Monthly average across all regions and areas
monthly = df.groupby("Month")[rate].mean()
say(f"Average unemployment rate over the whole dataset: {df[rate].mean():.2f}%")
say(f"Month with the highest average rate: {monthly.idxmax()} ({monthly.max():.2f}%)")
say(f"Month with the lowest average rate: {monthly.idxmin()} ({monthly.min():.2f}%)")

# The single highest record
top = df.loc[df[rate].idxmax()]
say(f"Highest single record: {top['Region']} ({top['Area']}) in {top['Month']} "
    f"= {top[rate]:.2f}%")

# Before / During / After COVID
by_period = df.groupby("Period")[rate].mean().reindex(period_order)
say("\nAverage unemployment rate by COVID period:")
for p in period_order:
    months = df[df["Period"] == p]["Month"].nunique()
    say(f"  {p}: {by_period[p]:.2f}%  (based on {months} month(s))")
say(f"Change from Before to During: {by_period['During'] - by_period['Before']:+.2f} "
    f"percentage points")
say(f"Change from During to After: {by_period['After'] - by_period['During']:+.2f} "
    f"percentage points")

# Urban vs Rural
by_area = df.groupby(["Area", "Period"])[rate].mean().unstack().reindex(columns=period_order)
say("\nAverage unemployment rate - Urban vs Rural:")
say(by_area.round(2).to_string())

# Regions: before vs during
by_region = df.groupby(["Region", "Period"])[rate].mean().unstack().reindex(columns=period_order)
by_region["Jump"] = by_region["During"] - by_region["Before"]
top_during = by_region["During"].sort_values(ascending=False).head(5)
top_jump = by_region["Jump"].dropna().sort_values(ascending=False).head(5)
say("\nTop 5 regions by average unemployment rate during lockdown (Apr-May 2020):")
for region, value in top_during.items():
    say(f"  {region}: {value:.2f}%")
say("\nTop 5 regions by increase (During minus Before, percentage points):")
for region, value in top_jump.items():
    say(f"  {region}: {value:+.2f}")

# Labour participation
by_lpr = df.groupby("Period")["Labour_Participation"].mean().reindex(period_order)
say("\nAverage labour participation rate by COVID period:")
for p in period_order:
    say(f"  {p}: {by_lpr[p]:.2f}%")

# Same-month comparison (May and June of 2019 vs 2020)
say("\nSame month, one year apart (average unemployment rate):")
yoy = {}
for m in ["05", "06"]:
    a, b = f"2019-{m}", f"2020-{m}"
    yoy[m] = (monthly[a], monthly[b])
    say(f"  {a}: {monthly[a]:.2f}%   {b}: {monthly[b]:.2f}%")

say("\nIMPORTANT LIMITS OF THIS DATASET:")
say("  - It covers only 14 months (May 2019 to June 2020), so there is only one")
say("    year of data. A true seasonal pattern cannot be confirmed from it.")
say("  - 'After' is a single month (June 2020), so recovery is only a first sign.")
say("  - Averages are simple averages of the available rows (not population weighted).")
say("  - Some regions have fewer rows than others.")

# Save the insights as a text file
(OUTPUT_DIR / "insights.txt").write_text("\n".join(insights), encoding="utf-8")

# =====================================================
# STEP 6: GRAPHS (saved in the outputs folder)
# =====================================================
print("\n" + "=" * 60)
print("STEP 6: CREATE GRAPHS")
print("=" * 60)
sns.set_style("whitegrid")

# Graph 1: Average unemployment rate every month
plt.figure(figsize=(10, 5))
plt.plot(monthly.index, monthly.values, marker="o")
plt.axvspan("2020-04", "2020-05", color="red", alpha=0.15, label="Lockdown months")
plt.title("Average Unemployment Rate by Month")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "1_monthly_trend.png")

# Graph 2: Before / During / After COVID
plt.figure(figsize=(6, 5))
bars = plt.bar(period_order, by_period.values, color=["#4c9be8", "#e8534c", "#5cb85c"])
plt.bar_label(bars, fmt="%.2f")
plt.title("Average Unemployment Rate: Before, During, After")
plt.xlabel("COVID period")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "2_covid_periods.png")

# Graph 3: Urban vs Rural every month
area_month = df.groupby(["Month", "Area"])[rate].mean().unstack()
plt.figure(figsize=(10, 5))
for area in area_month.columns:
    plt.plot(area_month.index, area_month[area], marker="o", label=area)
plt.title("Urban vs Rural Unemployment Rate")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "3_urban_vs_rural.png")

# Graph 4: Top 10 regions - Before vs During
top10 = by_region["During"].dropna().sort_values(ascending=False).head(10).index
by_region.loc[top10, ["Before", "During"]].plot(
    kind="bar", figsize=(10, 5), color=["#4c9be8", "#e8534c"])
plt.title("Top 10 Regions in Lockdown: Before vs During")
plt.xlabel("Region")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "4_top10_regions.png")

# Graph 5: Heatmap - every region in every month
heat = df.pivot_table(index="Region", columns="Month", values=rate, aggfunc="mean")
plt.figure(figsize=(13, 9))
sns.heatmap(heat, cmap="YlOrRd", linewidths=0.3)
plt.title("Unemployment Rate (%) by Region and Month")
plt.xlabel("Month")
plt.ylabel("Region")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "5_region_month_heatmap.png")

# Graph 6: Labour participation rate every month
lpr_month = df.groupby("Month")["Labour_Participation"].mean()
plt.figure(figsize=(10, 5))
plt.plot(lpr_month.index, lpr_month.values, marker="o", color="green")
plt.title("Average Labour Participation Rate by Month")
plt.xlabel("Month")
plt.ylabel("Labour Participation Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "6_labour_participation.png")

# Graph 7: Same month, 2019 vs 2020
plt.figure(figsize=(6, 5))
labels = ["May", "June"]
x = range(2)
plt.bar([i - 0.2 for i in x], [yoy["05"][0], yoy["06"][0]], width=0.4, label="2019")
plt.bar([i + 0.2 for i in x], [yoy["05"][1], yoy["06"][1]], width=0.4, label="2020")
plt.xticks(list(x), labels)
plt.title("Same Month: 2019 vs 2020")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "7_same_month_2019_vs_2020.png")

print("Graphs and insights.txt saved in:", OUTPUT_DIR)
plt.show()                                       # show all graphs on screen
