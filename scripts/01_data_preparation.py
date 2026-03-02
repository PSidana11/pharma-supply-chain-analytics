import pandas as pd 
import numpy as np
from datetime import timedelta

#reading the dataset 
df=pd.read_csv('salesdaily.csv')

#using melt to convert the dataset from wide format to long format
df_long =df.melt(
    id_vars=['datum', 'Year', 'Month', 'Weekday Name'],
    value_vars=['M01AB', 'M01AE', 'N02BA', 'N02BE', 'N05B', 'N05C', 'R03', 'R06'],
    var_name='drug_category',
    value_name='quantity_sold'
)

#rename the columns
df_long.rename(columns={'datum': 'date', 'Weekday Name': 'weekday'}, inplace=True)

#convert the date column to datetime format
df_long['date'] = pd.to_datetime(df_long['date'])

#giving name to the
drug_names = {
    'M01AB': 'Diclofenac',
    'M01AE': 'Ibuprofen',
    'N02BA': 'Aspirin',
    'N02BE': 'Paracetamol',
    'N05B': 'Diazepam',
    'N05C': 'Zolpidem',
    'R03': 'Salbutamol',
    'R06': 'Cetirizine'
}
#map the drug category to the drug names and create a new column 'drug_name'
df_long['drug_name'] = df_long['drug_category'].map(drug_names)

#giving the drug their prices 
drug_prices = {
    'Diclofenac':  45.0,   # drug name
    'Ibuprofen':   38.0,
    'Aspirin':     22.0,
    'Paracetamol': 18.0,
    'Diazepam':    85.0,
    'Zolpidem':    92.0,
    'Salbutamol':  110.0,
    'Cetirizine':  55.0
}
#map the drug category to the drug prices and create a new column 'drug_price'
df_long['unit_price'] = df_long['drug_name'].map(drug_prices)

#assigning the season to each month using the get_season function and create a new column 'season'
def get_season(month):
    if month in [11,12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5, 6]:
        return 'Summer'
    elif month in [7, 8]:
        return 'Monsoon'
    else:
        return 'Autumn'
    
df_long['season'] = df_long['Month'].apply(get_season)

#assigning the supplier to the drugs
suppliers = {
    'Diclofenac':  'MedSource India',
    'Ibuprofen':   'MedSource India',
    'Aspirin':     'CureMed Distributors',
    'Paracetamol': 'CureMed Distributors',
    'Diazepam':    'NeuroPharma Co',
    'Zolpidem':    'SleepWell Pharma',
    'Salbutamol':  'RespiCare Suppliers',
    'Cetirizine':  'AllergyShield Ltd'
}
df_long['supplier'] = df_long['drug_name'].map(suppliers)

#setting the random inventory levels for each drug category
np.random.seed(42)  # For reproducibility
df_long['current_stock'] = np.random.randint(50, 500, size=len(df_long)) #np.random.randint(low, high, size)

#expiry date logic
np.random.seed(42)  # For reproducibility

df_long['mfg_date'] = df_long['date'] - pd.to_timedelta(
    np.random.randint(180, 365, size=len(df_long)), unit='D'
)
shelf_life_options = [730, 1095]
df_long['shelf_life'] = np.random.choice(shelf_life_options, size=len(df_long))

df_long['expiry_date'] = df_long['mfg_date'] + pd.to_timedelta(df_long['shelf_life'], unit='D')

df_long.drop(columns=['shelf_life'], inplace=True)


#regional and seasonal logic
#weighted order [North, South, East, West]

region_season_weights = {
    'Salbutamol': {
        'Winter':  [0.45, 0.15, 0.25, 0.15],
        'Summer':  [0.20, 0.30, 0.25, 0.25],
        'Monsoon': [0.25, 0.15, 0.40, 0.20],
        'Autumn':  [0.30, 0.20, 0.25, 0.25]
    },
    'Paracetamol': {
        'Winter':  [0.40, 0.20, 0.25, 0.15],
        'Summer':  [0.20, 0.35, 0.25, 0.20],
        'Monsoon': [0.25, 0.25, 0.30, 0.20],
        'Autumn':  [0.25, 0.25, 0.25, 0.25]
    },
    'Ibuprofen': {
        'Winter':  [0.40, 0.15, 0.25, 0.20],
        'Summer':  [0.25, 0.25, 0.25, 0.25],
        'Monsoon': [0.25, 0.20, 0.30, 0.25],
        'Autumn':  [0.30, 0.20, 0.25, 0.25]
    },
    'Cetirizine': {
        'Winter':  [0.25, 0.25, 0.25, 0.25],
        'Summer':  [0.15, 0.35, 0.30, 0.20],
        'Monsoon': [0.20, 0.20, 0.40, 0.20],
        'Autumn':  [0.20, 0.25, 0.30, 0.25]
    },
    'Aspirin': {
        'Winter':  [0.25, 0.25, 0.25, 0.25],
        'Summer':  [0.15, 0.40, 0.25, 0.20],
        'Monsoon': [0.25, 0.25, 0.25, 0.25],
        'Autumn':  [0.25, 0.25, 0.25, 0.25]
    },
    'Diclofenac': {
        'Winter':  [0.35, 0.15, 0.30, 0.20],
        'Summer':  [0.25, 0.25, 0.25, 0.25],
        'Monsoon': [0.25, 0.20, 0.30, 0.25],
        'Autumn':  [0.30, 0.20, 0.25, 0.25]
    },
    'Diazepam': {
        'Winter':  [0.25, 0.25, 0.25, 0.25],
        'Summer':  [0.25, 0.25, 0.20, 0.30],
        'Monsoon': [0.25, 0.25, 0.25, 0.25],
        'Autumn':  [0.25, 0.25, 0.25, 0.25]
    },
    'Zolpidem': {
        'Winter':  [0.35, 0.20, 0.20, 0.25],
        'Summer':  [0.25, 0.25, 0.25, 0.25],
        'Monsoon': [0.25, 0.25, 0.25, 0.25],
        'Autumn':  [0.30, 0.20, 0.25, 0.25]
    }
}

regions = ['North', 'South', 'East', 'West']

def assign_region(row):
    weights = region_season_weights[row['drug_name']][row['season']]
    return np.random.choice(regions, p=weights)

np.random.seed(42)  # For reproducibility
df_long['region'] = df_long.apply(assign_region, axis=1)

#export
df_long.to_csv('pharma_master.csv', index=False)

print(df_long.head())

