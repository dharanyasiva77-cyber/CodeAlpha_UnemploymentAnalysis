# Unemployment Analysis in India (CodeAlpha Data Science Task 2)

Analyses monthly unemployment data for 28 Indian regions (May 2019 to June 2020)
and studies the impact of the COVID-19 lockdown. All results are calculated from
the real dataset `Unemployment_in_India.csv`.

## Files in this repository
- `unemployment_analysis.py` - main code (cleaning, EDA, graphs, insights)
- `Unemployment_in_India.csv` - dataset (Kaggle: Unemployment in India)
- `requirements.txt` - libraries needed
- `1_monthly_trend.png` ... `7_same_month_2019_vs_2020.png` - generated graphs
- `insights.txt` - results printed by the script

## Dataset columns
| Column | Meaning |
|---|---|
| Region | State / union territory |
| Date | Month-end date |
| Frequency | Always "Monthly" |
| Estimated Unemployment Rate (%) | Percentage of unemployed people |
| Estimated Employed | Estimated number of employed people |
| Estimated Labour Participation Rate (%) | Share of people working or looking for work |
| Area | Urban or Rural |

## How to run
```
pip install -r requirements.txt
python unemployment_analysis.py
```
Keep the CSV in the same folder as the script. The script also saves the graphs
and `insights.txt` in an `outputs` folder.

## Workflow
1. Load the CSV
2. Understand columns and data types
3. Clean: remove 28 completely empty rows, strip extra spaces, convert dates
4. Explore (EDA): regions, date range, summary statistics
5. Compare Before (May 2019 - Mar 2020), During (Apr - May 2020) and After (Jun 2020)
6. Save 7 graphs and `insights.txt`

## Results (from the dataset)
- Average unemployment rate: Before 9.61%, During 24.26%, After 11.90%
- Highest monthly average: May 2020 (24.88%); lowest: May 2019 (8.87%)
- Urban rose from 10.91% to 26.93%; Rural from 8.23% to 21.48% (Before to During)
- Highest rates during lockdown: Puducherry, Jharkhand, Bihar, Tamil Nadu, Haryana
- Labour participation fell from 43.82% (Before) to 36.82% (During)
- May 2019: 8.87% vs May 2020: 24.88%

## Limits
- Only 14 months of data, so seasonal patterns cannot be confirmed.
- "After" is a single month (June 2020).
- Averages are simple averages, not weighted by population.
