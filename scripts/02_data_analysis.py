import pandas as pd 
import numpy as np

df = pd.read_csv('pharma_master.csv')

df['date'] = pd.to_datetime(df['date'])
df['mfg_date'] = pd.to_datetime(df['mfg_date'])
df['expiry_date'] = pd.to_datetime(df['expiry_date'])

# revenue calculation
df['revenue'] = df['quantity_sold'] * df['unit_price']

# Days to expiry 
today = pd.Timestamp.today()
df['days_to_expiry'] = (df['expiry_date'] - today).dt.days

# statistical analysis 
stats_analysis = df.groupby(
    ['drug_category', 'drug_name']
)['quantity_sold'].agg([
    ('mean',   'mean'),
    ('median', 'median'),
    ('std',    'std'),
    ('min',    'min'),
    ('max',    'max'),
    ('total',  'sum')
]).round(2).reset_index()

stats_analysis['cv_pct'] = (
    stats_analysis['std'] /
    stats_analysis['mean'] * 100).round(2)

def demand_stability(cv):
    if cv < 30:
        return 'Stable'
    elif 30 < cv < 70:
        return 'Moderate'
    else:
        return 'Volatile'

stats_analysis['demand_stability'] = (
    stats_analysis['cv_pct'].apply(demand_stability))

print(stats_analysis)

# outlier detection 
outlier_results = []

for drug in df['drug_name'].unique():
    drug_data = df[df['drug_name'] == drug]['quantity_sold']

    Q1 = drug_data.quantile(0.25)
    Q3 = drug_data.quantile(0.75)
    IQR = Q3 - Q1

    upper_fence = Q3 + 1.5 * IQR
    lower_fence = Q1 - 1.5 * IQR

    high_outliers = drug_data[drug_data > upper_fence]
    low_outliers  = drug_data[drug_data < lower_fence]

    outlier_results.append({
        'drug_name':      drug,
        'Q1':             round(Q1, 2),
        'Q3':             round(Q3, 2),
        'IQR':            round(IQR, 2),
        'upper_fence':    round(upper_fence, 2),
        'lower_fence':    round(lower_fence, 2),
        'high_outliers':  len(high_outliers),
        'low_outliers':   len(low_outliers),
        'total_outliers': len(high_outliers) + len(low_outliers),
        'outlier_pct':    round(
            (len(high_outliers) + len(low_outliers)) /
            len(drug_data) * 100, 2)
    })

outlier_df = pd.DataFrame(outlier_results)
print(outlier_df)

# Flag outliers in master dataframe
def flag_outlier(row):
    fence = outlier_df[
        outlier_df['drug_name'] == row['drug_name']
    ].iloc[0]
    if row['quantity_sold'] > fence['upper_fence']:
        return 'High Outlier'
    elif row['quantity_sold'] < fence['lower_fence']:
        return 'Low Outlier'
    return 'Normal'

df['outlier_flag'] = df.apply(flag_outlier, axis=1)

print("\nOutlier Distribution:")
print(df['outlier_flag'].value_counts())

# year over year growth 
yoy = df.groupby(['Year', 'drug_name']).agg(
    total_revenue=('revenue', 'sum'),
    total_quantity=('quantity_sold', 'sum')
).round(2).reset_index()

yoy = yoy.sort_values(by=['drug_name', 'Year'])

yoy['prev_revenue'] = yoy.groupby(
    'drug_name')['total_revenue'].shift(1)

yoy['revenue_growth_pct'] = (
    (yoy['total_revenue'] - yoy['prev_revenue']) /
    yoy['prev_revenue'] * 100).round(2)

def growth_label(pct):
    if pd.isna(pct):
        return 'Base Year'
    elif pct > 10:
        return 'High Growth'
    elif pct > 0:
        return 'Moderate Growth'
    elif pct == 0:
        return 'No Growth'
    elif pct > -10:
        return 'Slight Decline'
    else:
        return 'Significant Decline'

yoy['growth_label'] = yoy['revenue_growth_pct'].apply(growth_label)
yoy.drop(columns=['prev_revenue'], inplace=True)
print(yoy)

# seasonal index calculation
overall_avg = df.groupby(
    'drug_name')['quantity_sold'].mean().reset_index()
overall_avg.columns = ['drug_name', 'overall_avg']

seasonal_avg = df.groupby(
    ['season', 'drug_name'])['quantity_sold'].mean().reset_index()
seasonal_avg.columns = ['season', 'drug_name', 'seasonal_avg']

seasonal_index = seasonal_avg.merge(
    overall_avg, on='drug_name', how='left')

seasonal_index['seasonal_index'] = (
    seasonal_index['seasonal_avg'] /
    seasonal_index['overall_avg'] * 100).round(2)

def season_action(index):
    if index > 120:
        return 'High Demand'
    elif index > 100:
        return 'Moderate Demand'
    elif index == 100:
        return 'Average Demand'
    elif index > 80:
        return 'Low Demand'
    else:
        return 'Very Low Demand'

seasonal_index['season_action'] = seasonal_index[
    'seasonal_index'].apply(season_action)

seasonal_index = seasonal_index.sort_values(
    by=['drug_name', 'season'], ascending=[True, False])
print(seasonal_index)

# revenue contribution & ABC analysis
revenue_contribution = df.groupby(
    'drug_name')['revenue'].sum().reset_index()

revenue_contribution = revenue_contribution.sort_values(
    by='revenue', ascending=False)

total_revenue = revenue_contribution['revenue'].sum()

revenue_contribution['revenue_pct'] = (
    revenue_contribution['revenue'] /
    total_revenue * 100).round(2)

revenue_contribution['cumulative_revenue_pct'] = (
    revenue_contribution['revenue_pct'].cumsum().round(2))

def abc_category(cum_pct):
    if cum_pct <= 80:
        return 'A'
    elif cum_pct <= 95:
        return 'B'
    else:
        return 'C'

revenue_contribution['abc_category'] = (
    revenue_contribution['cumulative_revenue_pct'].apply(
        abc_category))

print(revenue_contribution)

# regional revenue gap
reg_actual = df.groupby(
    ['region', 'drug_name'])['revenue'].sum().reset_index()
reg_actual.columns = ['region', 'drug_name', 'actual_revenue']

drug_total = df.groupby(
    'drug_name')['revenue'].sum().reset_index()
drug_total.columns = ['drug_name', 'drug_revenue']

drug_total['expected_per_region'] = (
    drug_total['drug_revenue'] / 4).round(2)

gap = reg_actual.merge(drug_total, on='drug_name', how='left')

gap['revenue_gap'] = (
    gap['actual_revenue'] -
    gap['expected_per_region']).round(2)

gap['gap_pct'] = (
    gap['revenue_gap'] /
    gap['expected_per_region'] * 100).round(2)

def gap_label(gap):
    if gap >= 15:    return 'Strong Overperformance'
    elif gap >= 5:   return 'Overperformance'
    elif gap >= -5:  return 'On Target'
    elif gap >= -15: return 'Underperformance'
    else:            return 'Strong Underperformance'

gap['performance_label'] = gap['gap_pct'].apply(gap_label)
gap = gap.sort_values(
    by=['drug_name', 'gap_pct'], ascending=[True, False])
print(gap)

# Dead Stock Analysis
avg_demand = df.groupby('drug_name')[
    'quantity_sold'].mean().reset_index()
avg_demand.columns = ['drug_name', 'avg_daily_demand']

avg_stock = df.groupby(
    ['drug_name', 'region'])['current_stock'].mean().reset_index()
avg_stock.columns = ['drug_name', 'region', 'avg_stock']

dead_stock = avg_stock.merge(avg_demand, on='drug_name', how='left')

dead_stock['days_of_stock'] = (
    dead_stock['avg_stock'] /
    dead_stock['avg_daily_demand']).round(2)

def dead_stock_label(days):
    if pd.isna(days):  return 'No Demand Data'
    if days > 180:     return 'Dead Stock'
    elif days > 90:    return 'Slow Moving'
    elif days > 60:    return 'Moderate Stock'
    elif days > 30:    return 'Healthy Stock'
    else:              return 'Low-Stockout Risk'

dead_stock['stock_status'] = dead_stock[
    'days_of_stock'].apply(dead_stock_label)
dead_stock = dead_stock.sort_values(
    by=['drug_name', 'days_of_stock'],
    ascending=[False, True])
print(dead_stock)

# Overstock vs Understock
monthly = df.groupby(
    ['drug_name', 'region', 'Year', 'Month']
)['quantity_sold'].sum().reset_index()

avg_monthly = monthly.groupby(
    ['drug_name', 'region']
)['quantity_sold'].mean().reset_index()
avg_monthly.columns = [
    'drug_name', 'region', 'avg_monthly_sales']

avg_stk = df.groupby(
    ['drug_name', 'region']
)['current_stock'].mean().reset_index()

inv = avg_stk.merge(
    avg_monthly, on=['drug_name', 'region'], how='left')

inv['stock_ratio'] = (
    inv['current_stock'] /
    inv['avg_monthly_sales'].replace(0, np.nan)
).round(2)

inv['safe_stock'] = (
    inv['avg_monthly_sales'] * 2).round(0)

inv['reorder_level'] = (
    inv['avg_monthly_sales'] * 1).round(0)

inv['inventory_status'] = np.select(
    [
        inv['stock_ratio'] > 2.5,
        inv['stock_ratio'] > 1.0,
        inv['stock_ratio'] > 0.5,
        inv['stock_ratio'] <= 0.5
    ],
    ['Overstock', 'Healthy', 'Low Stock', 'Critical'],
    default='No Data'
)

print("Inventory Status Distribution:")
print(inv['inventory_status'].value_counts())
print(inv.sort_values('stock_ratio').to_string())

# Cohort Analysis
cohort = df.groupby(
    ['Year', 'season', 'drug_name']
).agg(
    total_revenue=('revenue', 'sum'),
    total_quantity=('quantity_sold', 'sum')
).round(2).reset_index()

base = cohort[
    cohort['Year'] == cohort['Year'].min()
][[
    'season', 'drug_name', 'total_revenue'
]].rename(columns={'total_revenue': 'base_revenue'})

cohort = cohort.merge(
    base, on=['season', 'drug_name'], how='left')

cohort['cohort_index'] = (
    cohort['total_revenue'] /
    cohort['base_revenue'] * 100
).round(2)

def cohort_trend(idx):
    if pd.isna(idx):   return 'Base Year'
    elif idx >= 120:   return 'Strong Growth'
    elif idx >= 105:   return 'Moderate Growth'
    elif idx >= 95:    return 'Stable'
    elif idx >= 80:    return 'Slight Decline'
    else:              return 'Significant Decline'

cohort['trend'] = cohort['cohort_index'].apply(cohort_trend)
cohort = cohort.sort_values(['drug_name', 'season', 'Year'])
print(cohort)

# Export all to CSV
stats_analysis.to_csv(
    'analysis_statistical.csv', index=False)
outlier_df.to_csv(
    'analysis_outliers.csv', index=False)
df.to_csv(
    'pharma_master_enriched.csv', index=False)
yoy.to_csv(
    'analysis_yoy_growth.csv', index=False)
seasonal_index.to_csv(
    'analysis_seasonal_index.csv', index=False)
revenue_contribution.to_csv(
    'analysis_revenue_contribution.csv', index=False)
gap.to_csv(
    'analysis_regional_gap.csv', index=False)
dead_stock.to_csv(
    'analysis_dead_stock.csv', index=False)
inv.to_csv(
    'analysis_inventory_classification.csv', index=False)
cohort.to_csv(
    'analysis_cohort.csv', index=False)

print("\n✅✅ SCRIPT 2 COMPLETE!")
print("\nFiles Exported:")
print(" — analysis_statistical.csv")
print(" — analysis_outliers.csv")
print(" — pharma_master_enriched.csv")
print(" — analysis_yoy_growth.csv")
print(" — analysis_seasonal_index.csv")
print(" — analysis_revenue_contribution.csv")
print(" — analysis_regional_gap.csv")
print(" — analysis_dead_stock.csv")
print(" — analysis_inventory_classification.csv")
print(" — analysis_cohort.csv")