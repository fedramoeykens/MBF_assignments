# Generated from: Assignment_3_script_ver_1.ipynb
# Converted at: 2026-12-01T17:11:40.374Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# Inhoudstabel:
# 


# # 1. Imports


# ---
# 


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, KFold, learning_curve
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import shap
from sklearn.metrics import (mean_absolute_percentage_error, r2_score,
                             mean_absolute_error, mean_squared_error,
                             root_mean_squared_error)



# Seed for all random draws in this script (e.g. the imputations), so that
# every run gives the same results
# 


seed = 36277
np.random.seed(seed)

data_immoweb = pd.read_csv(
    r"C:\Users\fedra\OneDrive\Bureaublad\MBF\data_science\MBF_assignments\Taak_1_data_science\Realo_MBF_datascience_SALE.csv"
)

# # 2. Data exploration
# 


# In this section we will first convert all variables to their correct datatype
# and remove observations that are not from either East-Flanders or Brussels.
# Finally, we define our main variable of interest, ln('price').
# 


# ### Convert variables to their appropriate datatypes
# 



# Determine the datatype per variable
dtypes = pd.DataFrame({"dtype": data_immoweb.dtypes.astype(str)})

print("\n" + "=" * 70)
print("DATA TYPE PER VARIABLE (in file order)")
print("=" * 70)
print(dtypes.to_string())

print("\nNumber of variables per data type:")
print(dtypes["dtype"].value_counts().to_string())

# Variables grouped by target datatype
admin_vars = ["addressId", "admin1Id", "admin1", "admin2Id", "admin2",
              "localityId", "locality", "subLocalityId", "subLocality",
              "districtId", "district", "postalCode", "niscode", "region"]
string_vars = ["marker"]
date_vars = ["firstListing", "lastListing", "certificateDate"]
category_vars = ["addressType", "housingType", "secondaryHousingType",
                 "detachment", "way", "heatingType", "floodProneLocation",
                 "buildingCondition"]
bool_vars = ["isPublicSale", "hasGarden", "isNewBuild", "hasSolarPanels",
             "hasSwimmingPool", "hasSingleGlass", "hasDoubleGlass",
             "hasCentralHeating", "hasSolarBoiler"]
int_vars = ["numberOfSides", "numberOfBedrooms", "numberOfBathrooms",
            "numberOfToilets", "numberOfFloors", "floor", "buildYear",
            "renovationYear"]
float_vars = ["lon", "lat", "price", "initialPrice", "habitableArea",
              "terraceArea", "buildingArea", "estimatedArea",
              "estimatedGardenArea", "energyConsumption", "eLevel", "kLevel",
              "distanceToNearestCenter", "busStopDistance",
              "trainStopDistance", "schoolDistance", "mScore",
              "greenCoverage", "cadastralIncome"]

# Step 1: Keep track of missing values before conversion
n_missing_before = data_immoweb.isna().sum()

# Step 2: convert each group
for var in admin_vars + string_vars:
    col = data_immoweb[var]
    
    if pd.api.types.is_float_dtype(col):
        col = col.astype("Int64")
        data_immoweb[var] = col.astype("string").str.strip()
    
    for var in date_vars:
        data_immoweb[var] = pd.to_datetime(data_immoweb[var], errors="coerce")
    
    for var in category_vars:
        data_immoweb[var] = data_immoweb[var].astype("string").str.strip().astype("category")
    
    bool_map = {"1": True, "0": False, "1.0": True, "0.0": False,
                "true": True, "false": False, "yes": True, "no": False}
    for var in bool_vars:
        data_immoweb[var] = (data_immoweb[var].astype("string").str.strip().str.lower()
                           .map(bool_map).astype("boolean"))
    
    for var in float_vars:
        data_immoweb[var] = pd.to_numeric(data_immoweb[var], errors="coerce").astype("Float64")
    
    for var in int_vars:
        col = pd.to_numeric(data_immoweb[var], errors="coerce")
        non_whole = (col.notna() & (col % 1 != 0)).sum()
        if non_whole > 0:
            # Do not silently round: keep as Float64 and flag it
            print(f"WARNING: {var} has {non_whole} non-whole values; kept as Float64.")
            data_immoweb[var] = col.astype("Float64")
        else:
            data_immoweb[var] = col.astype("Int64")


# Numeric codes read as floats (e.g. 9000.0) are first made whole numbers,
# so that the string becomes "9000" and not "9000.0"
# 


# Step 3: check that the conversion did not create new missing values
# (a value that could not be converted, e.g. text in a numeric column, becomes <NA>)
# 


n_missing_after = data_immoweb.isna().sum()
new_missing = (n_missing_after - n_missing_before)
new_missing = new_missing[new_missing > 0]

print("\n" + "=" * 70)
print("DATATYPE CONVERSION")
print("=" * 70)
if new_missing.empty:
    print("No values were lost in the conversion.")
else:
    print("Values that could not be converted and are now missing:")
    print(new_missing.to_string())

print("\nDatatypes after conversion:")
print(data_immoweb.dtypes.astype(str).to_string())

dtypes_after_conversion = pd.DataFrame({"dtype": data_immoweb.dtypes.astype(str)})
print("\nNumber of variables per data type:")
print(dtypes_after_conversion["dtype"].value_counts().to_string())



# ### Observations per region, split by housing type
# 


# Number of observations per unique value of admin1 and admin2, split by
# housingType (i.e. APARTMENT vs HOUSE).
# 


for region_var in ["admin1", "admin2"]:
    counts = pd.crosstab(
        data_immoweb[region_var].astype(object),
        data_immoweb["housingType"].astype(object),
        margins=True, margins_name="Total",
    )
    print("\n" + "=" * 70)
    print(f"NUMBER OF OBSERVATIONS PER {region_var.upper()} AND HOUSING TYPE")
    print("=" * 70)
    print(counts.to_string())

# We remove these as Brugge is neither part of Oost-Vlaanderen nor Brussels 
data_immoweb = data_immoweb[data_immoweb["admin2"] != "Brugge"]



# ### Define the main variable of interest: ln(price)
# 


# The natural logarithm is only defined for strictly positive values, so we
# first check that there are no missing, zero or negative prices.
# 


n_missing_price = data_immoweb["price"].isna().sum()
n_nonpositive_price = (data_immoweb["price"] <= 0).sum()
print("\n" + "=" * 70)
print("CHECK 'price' BEFORE TAKING THE NATURAL LOGARITHM")
print("=" * 70)
print(f"Missing prices:               {n_missing_price}")
print(f"Prices equal to or below zero: {n_nonpositive_price}")

data_immoweb["ln(price)"] = np.log(data_immoweb["price"])

#We drop 'price' itself, so that only ln('price') remains in the dataset and 'price' cannot accidentally end up among the features of our prediction model.
data_immoweb = data_immoweb.drop(columns=["price"])


# # 3. Dealing with missing values
# 


# ## 3.1 First delete some redundant variables that we will not use eatherway 


#Drop variables with only one different value -> useless #TOEGEVOEGD
for i in data_immoweb.columns:
    if len(data_immoweb[i].unique())==1:
        print('we removed',i, 'it only had the option', data_immoweb[i].unique())
        data_immoweb  = data_immoweb.drop(i,axis=1)
        
        
id_vars = ["addressId", "admin1Id", "admin2Id", "localityId", "subLocalityId",
           "districtId", "niscode"]
region_vars = ["region"]
coordinate_vars = [ "lon", "lat"] # there is marker
address_type_vars = ["addressType"]
initial_price_vars = ["initialPrice"]
granular_location_vars = ["district"] # WE DO NOT DELETE SUBLOCALITY AND POSTALCODE #TOEVOEGING
redundant_vars = (id_vars + region_vars + coordinate_vars 
                  + address_type_vars + initial_price_vars
                  + granular_location_vars)



data_immoweb= data_immoweb.drop(columns=redundant_vars,
                                                 errors="ignore")

print("\n" + "=" * 70)
print(f"VARIABLES KEPT FOR THE ANALYSIS ({data_immoweb.shape[1]} variables, "
      f"{data_immoweb.shape[0]} observations)")
print("=" * 70)
print(data_immoweb.columns.tolist())



# ---
# 


# ---
# 


# In this section, we determine the number of missing observations per
# variable and remove the 10 variables with the most missing observations.
# This number is of course arbitrary, but I really want to keep 'cadastralIncome'
# in the dataset. 
# Next, we remove the variables that are not needed for the further analysis.
# 


# ## Determine the number of missing observations per variable
# 



# Calculate the number of missing values per variable
missing = pd.DataFrame({
    "n_missing": data_immoweb.isna().sum(),
    "pct_missing": (data_immoweb.isna().mean() * 100).round(2),
}).sort_values("pct_missing", ascending=False)

print("\n" + "=" * 70)
print("MISSING VALUES PER VARIABLE (sorted, highest first)")
print("=" * 70)
print(missing.to_string())

print(f"\nVariables with no missing values:   {(missing['n_missing'] == 0).sum()}")
print(f"Variables with some missing values: {(missing['n_missing'] > 0).sum()}")
print(f"Variables completely empty (100%):  {(missing['pct_missing'] == 100).sum()}")



# ---
# 


# In this section, we first remove the listings without a last listing date.
# Next, we define the new variable 'timeOnTheMarket', i.e. the number of days
# between the first and the last listing of a dwelling, plot its kernel density
# for houses and apartments, and remove the 1% longest listings. Afterwards, we
# remove 'firstListing' and replace 'lastListing' by the year and the month of
# the last listing.
# 


# ### Remove the listings without a 'lastListing' date
# 


# A missing 'lastListing' means that the dwelling was still listed on the day
# the data was extracted. We assume that these dwellings have not been sold yet,
# so their (last) asking price is not yet final and they should not enter our
# data. Note that this is different from our approach in the previous
# assignment, where we set the missing 'lastListing' dates to the extraction
# date (10/08/2026) and kept these listings.
# 


n_missing_lastListing = data_immoweb["lastListing"].isna().sum()
data_immoweb_cleaned = data_immoweb[data_immoweb["lastListing"].notna()]
print(f"\n'lastListing': {n_missing_lastListing} listings without a last listing "
      f"date removed ({data_immoweb_cleaned.shape[0]} observations remain)")



# ### Remove 'firstListing' and keep only the year and month of 'lastListing'
# 


# 'lastListing_year' is stored as a number and 'lastListing_month' as a
# category (which will be converted into dummies later on).
#  - The year is numeric because our test data consists of the listings of
#    2026, a year that does not occur in the training data. As a category, 2026
#    would be unknown to the model; as a number, the model can carry the price
#    trend over the years forward to 2026.
#  - The month is categorical, as it captures seasonal patterns (e.g. prices
#    in spring vs winter) that need not increase or decrease with the month
#    number.
# 


# ### Delete Duplicates and change their lastListing Date 


test_year = 2026 #Toegevoegd, want anders zouden we duplicaten van de test data verwijderen

timing = ['firstListing', 'lastListing']
d = data_immoweb_cleaned.drop(columns='n_listings', errors='ignore').copy()   
assert d.columns.is_unique, d.columns[d.columns.duplicated()].tolist()
d[timing] = d[timing].apply(pd.to_datetime)        # real dates, so min/max and later subtraction work

is_2026 = d['lastListing'].dt.year == 2026
cand    = d[~is_2026]
keep    = d[is_2026]

cols = [c for c in d.columns if c not in timing]
h    = pd.util.hash_pandas_object(cand[cols], index=False)
dup  = h.duplicated(keep=False)

agg = {c: 'first' for c in d.columns}
agg['firstListing'] = 'min'
agg['lastListing']  = 'max'

collapsed = (cand[dup].assign(_h=h[dup]).sort_values('firstListing', kind='stable')
                      .groupby('_h', sort=False).agg(agg).reset_index(drop=True))

data_immoweb_cleaned = pd.concat([cand[~dup], collapsed[list(d.columns)], keep], ignore_index=True)
print(len(d), '->', len(data_immoweb_cleaned), 'rows;', is_2026.sum(), 'rows from 2026 left untouched')

# ### Add Time on The Market



# Number of days between the first and the last listing date
for c in ['firstListing', 'lastListing']:
    data_immoweb_cleaned[c] = pd.to_datetime(data_immoweb_cleaned[c])
data_immoweb_cleaned["timeOnTheMarket"] = (
    data_immoweb_cleaned["lastListing"] - data_immoweb_cleaned["firstListing"]
).dt.days.astype("Int64")

# Check: the last listing date should never lie before the first listing date
n_negative = (data_immoweb_cleaned["timeOnTheMarket"] < 0).sum()

print("\n" + "=" * 70)
print("TIME ON THE MARKET (in days)")
print("=" * 70)
print(data_immoweb_cleaned["timeOnTheMarket"].describe().to_string())
print(f"\nNegative values (last listing before first listing): {n_negative}")



# ### Remove the 1% longest listings
# 


data_immoweb_cleaned["lastListing_year"] = (
    data_immoweb_cleaned["lastListing"].dt.year.astype("Int64"))
data_immoweb_cleaned["lastListing_month"] = (
    data_immoweb_cleaned["lastListing"].dt.month.astype("category"))

data_immoweb_cleaned = data_immoweb_cleaned.drop(columns=["firstListing",
                                                          "lastListing"])

print("\n" + "=" * 70)
print(f"VARIABLES AFTER DEFINING NEW VARIABLES ({data_immoweb_cleaned.shape[1]} "
      f"variables, {data_immoweb_cleaned.shape[0]} observations)")
print("=" * 70)
print(data_immoweb_cleaned.columns.tolist())




# ---
# 


# # 5. Imputing and test data
# 


# ---
# 


# In this section we split the data into imputing and test data. All listings
# with a last listing date in 2026 serve as test data; the listings with a last
# listing date in the preceding years serve as imputing data. Later we will divide the imputing data into train data and non train data. The reason for this is being more recent. Imputations are mainly -non year driven factors, a few exeptions such as buildYear and energyConsumption will be different (as newer homes tend to be more energy-efficiënt), however these can still give us an accurate view of how homes evolve. 
# 


# ### Split the data into imputing and test data
# 


imputing_years = [2015,2016,2017,2018,2019,2020,2021,2022,2023, 2024, 2025]
test_year = 2026

is_imputing = data_immoweb_cleaned["lastListing_year"].isin(imputing_years)
is_test = data_immoweb_cleaned["lastListing_year"] == test_year
imputing_data = data_immoweb_cleaned[is_imputing].copy()
test_data = data_immoweb_cleaned[is_test].copy()

print("\n" + "=" * 70)
print("TRAINING AND TEST DATA")
print("=" * 70)
print(f"Training data (last listing in 2023-2025): {imputing_data.shape[0]} observations")
print(f"Test data (last listing in 2026):          {test_data.shape[0]} observations")
print(f"Not used (last listing before 2023):       {(~is_imputing & ~is_test).sum()} observations")



# # 6 . Looking through variables to get a better understanding


# We want to focus on grouping the variables to know which variables are correlated and how we will impute them in the future. We want to see what kind of variables are missing and whether it make sense to keep them. We overall want more accurate data so we try to find rules within the data that are hard to ignore, to make more sense of the data.


column_groups = {
    "target": ["ln(price)"],
    "location": ["admin1", "admin2", "locality", "subLocality", "postalCode", "marker"],
    "property_type": ["housingType", "secondaryHousingType", "detachment", "numberOfSides", "isPublicSale"],
    "size_layout": ["habitableArea", "buildingArea", "terraceArea", "estimatedArea", "estimatedGardenArea",
                    "numberOfBedrooms", "numberOfBathrooms", "numberOfToilets", "numberOfFloors", "floor"],
    "age_condition": ["buildYear", "renovationYear", "isNewBuild", "buildingCondition"],
    "energy": ["energyConsumption", "certificateDate", "eLevel", "kLevel", "heatingType",
               "hasCentralHeating", "hasSolarBoiler","hasSolarPanels", "hasSingleGlass", "hasDoubleGlass"],
    "features": ["hasGarden", "hasSwimmingPool"],
    "neighbourhood": ["distanceToNearestCenter", "busStopDistance", "trainStopDistance",
                      "schoolDistance", "mScore", "greenCoverage", "floodProneLocation"],
    "tax_value": ["cadastralIncome"],
    "listing_timing": ["timeOnTheMarket", "lastListing_year", "lastListing_month"],
}

# Some columns are 'overlapping', an example are energy and age_condition. These variables are very much related and will also be discussed together. 


# ## 1 . location variables


print('admin1',imputing_data['admin1'].unique())
print('admin2',imputing_data['admin2'].unique())
print('locality',imputing_data['locality'].unique())


# We see no sense in using admin2 a variable as both region of brussels and east flanders are divided in admin1, and locality, a more granular option is still available


imputing_data = imputing_data.drop('admin2',axis=1)
test_data = test_data.drop('admin2',axis=1)

# Fill in sublocalities, postalcodes, correct localities
# - fill in postalcode from most commmon in that sublocality (if present) (only 67 homes) if +95%, otherwise take most common one of 5 closest homes in that sublocality 
# -> for brussels we use 1000,1020,1120,1130 with the correct sublocality names 
# 
# We have a very small share of missing postalcodes, and found that these are VERY accurate and thus we correctly use them as the basis for finding the missing sublocalities and localities
# 
# - fill in sublocality from most common in that postalcode if this is +95%, otherwise take most common one in that postalcode of the 5 closest homes. 
# 
# - sometimes localities are wrong, we thus imply the locality from their postalcode ( most common one) -> will happen for all to check.
# 


import numpy as np, pandas as pd
from collections import Counter
from scipy.spatial import cKDTree

BRUSSELS = {
 '1000': ('Bruxelles', 'Bruxelles'),            '1020': ('Bruxelles', 'Laeken'),
 '1030': ('Schaerbeek', 'Schaerbeek'),          '1040': ('Etterbeek', 'Etterbeek'),
 '1050': ('Ixelles', 'Ixelles'),                '1060': ('Saint-Gilles', 'Saint-Gilles'),
 '1070': ('Anderlecht', 'Anderlecht'),          '1080': ('Molenbeek-Saint-Jean', 'Molenbeek-Saint-Jean'),
 '1081': ('Koekelberg', 'Koekelberg'),          '1082': ('Berchem-Sainte-Agathe', 'Berchem-Sainte-Agathe'),
 '1083': ('Ganshoren', 'Ganshoren'),            '1090': ('Jette', 'Jette'),
 '1120': ('Bruxelles', 'Neder-Over-Heembeek'),  '1130': ('Bruxelles', 'Haren'),
 '1140': ('Evere', 'Evere'),                    '1150': ('Woluwe-Saint-Pierre', 'Woluwe-Saint-Pierre'),
 '1160': ('Auderghem', 'Auderghem'),            '1170': ('Watermael-Boitsfort', 'Watermael-Boitsfort'),
 '1180': ('Uccle', 'Uccle'),                    '1190': ('Forest', 'Forest'),
 '1200': ('Woluwe-Saint-Lambert', 'Woluwe-Saint-Lambert'), '1210': ('Saint-Josse-ten-Noode', 'Saint-Josse-ten-Noode')}
DUTCH = {'Schaarbeek': 'Schaerbeek', 'Brussel': 'Bruxelles', 'Elsene': 'Ixelles',
         'Sint-Jans-Molenbeek': 'Molenbeek-Saint-Jean', 'Sint-Joost-ten-Node': 'Saint-Josse-ten-Noode'}


class GeoCleaner:
    """Cleans postalCode / subLocality / locality. fit() learns every table and neighbour list from the TRAIN data only;
    transform() applies them to any frame (train or test) one home at a time. The test data never influences a rule.
    Needs columns: postalCode, subLocality, locality, marker ('POINT (x y)'). Index must be unique.

    Neighbours are the 5 nearest TRAIN homes anywhere (no locality / postalCode restriction).
    Steps: 1 missing postalCode <- 5 nearest train homes
           2 Brussels table (fixed rule, French names)
           3 a name that belongs to ANOTHER postalCode (learned on train: a name has ONE postalCode, e.g. Merelbeke = 9820):
             the 5 nearest homes decide -> they have the name's postalCode: correct the postalCode; otherwise: refill the name
           4 missing subLocality <- 5 nearest train homes; accepted only if that name occurs with this home's postalCode in
             train (so name and postalCode always match); otherwise the 5 nearest in the same postalCode, then the locality
           5 locality = most common locality of the postalCode (if >= 80%)"""

    def __init__(self, k=5, share_loc=0.80, share_name=0.95, min_name=5, brussels=BRUSSELS, dutch=DUTCH, verbose=True):
        self.k, self.share_loc, self.share_name, self.min_name = k, share_loc, share_name, min_name
        self.brussels, self.dutch, self.verbose = brussels, dutch, verbose

    def fit(self, train):
        """learns from `train` and returns the cleaned train"""
        return self._run(train, fit=True)

    def transform(self, df):
        """applies what fit() learned; nothing is learned from `df`"""
        return self._run(df, fit=False)

    # ---------- neighbour helpers ----------
    @staticmethod
    def _pool(d, P, donor, group, col):
        ok = donor.to_numpy() & ~np.isnan(P[:, 0]) & d[group].notna().to_numpy()
        df = pd.DataFrame({'g': d[group].to_numpy(dtype=object)[ok], 'x': P[ok, 0].round(0), 'y': P[ok, 1].round(0),
                           'v': d[col].to_numpy(dtype=object)[ok]})
        loc = df.groupby(['g', 'x', 'y'])['v'].agg(lambda s: Counter(s).most_common(1)[0][0]).reset_index()   # one row per location
        return {g: (cKDTree(q[['x', 'y']].to_numpy()), q['v'].to_numpy()) for g, q in loc.groupby('g')}

    def _vote(self, d, P, target, group, pool):
        """most common value among the k nearest donor locations (same group) -> Series, missing where impossible"""
        out = pd.Series(pd.NA, index=d.index, dtype='string')
        t = target.to_numpy() & ~np.isnan(P[:, 0]) & d[group].notna().to_numpy()
        pos = np.flatnonzero(t)
        if len(pos) == 0: return out
        grp = pd.Series(d[group].to_numpy(dtype=object)[pos])
        for g, ix in grp.groupby(grp).indices.items():
            if g not in pool: continue
            tree, vals = pool[g]; p = pos[ix]; kk = min(self.k, tree.n)
            _, nb = tree.query(P[p], k=kk)
            v = vals[np.asarray(nb).reshape(len(p), kk)]
            out.iloc[p] = [Counter(r).most_common(1)[0][0] for r in v]               # ties -> nearest first
        return out

    # ---------- the cleaning ----------
    def _run(self, df, fit):
        d, log = df.copy(), {}
        d['_all'] = 'all'                                                             # one group = nearest homes anywhere
        d['postalCode'] = pd.to_numeric(d['postalCode'], errors='coerce').astype('Int64').astype('string')
        xy = d['marker'].astype('string').str.extract(r'POINT \(([-\d.]+) ([-\d.]+)\)').astype(float)
        if fit: self.lat0 = np.deg2rad(xy[1].mean())                                  # same scale for train and test
        P = np.c_[xy[0] * 111320 * np.cos(self.lat0), xy[1] * 110540]
        log['postalCode missing at start'] = int(d['postalCode'].isna().sum())

        # 1. missing postalCode <- 5 nearest TRAIN homes in the same locality
        if fit: self.pool_pc = self._pool(d, P, d['postalCode'].notna(), '_all', 'postalCode')
        rest = d['postalCode'].isna(); d['postalCode'] = d['postalCode'].fillna(self._vote(d, P, rest, '_all', self.pool_pc))
        log['postalCode filled / still missing'] = (int((rest & d['postalCode'].notna()).sum()), int(d['postalCode'].isna().sum()))

        # 2. Brussels table (fixed rule, French names) + Dutch spellings (fixed rule)
        nb = 0
        for p, (loc_, sub_) in self.brussels.items():
            mk = (d['postalCode'] == p).fillna(False).astype(bool)
            nb += int((mk & ((d['locality'] != loc_) | (d['subLocality'] != sub_))).sum())
            d.loc[mk, 'locality'] = loc_; d.loc[mk, 'subLocality'] = sub_
        for c in ['locality', 'subLocality']:
            hit = d[c].isin(self.dutch); d.loc[hit, c] = d.loc[hit, c].map(self.dutch)
        log['Brussels homes changed'] = nb

        # 3. a name that belongs to ANOTHER postalCode (>=95% of the homes with that name, >=20 homes, learned on train)
        if fit:
            kn = d[d['postalCode'].notna() & d['subLocality'].notna() & ~d['postalCode'].isin(self.brussels)]
            g = kn.groupby('subLocality')['postalCode']
            self.name_pc = pd.DataFrame({'n': g.size(), 'top': g.agg(lambda s: s.value_counts().index[0]),
                                         'share': g.agg(lambda s: s.value_counts(normalize=True).iloc[0])})
            self.name_pc = self.name_pc[(self.name_pc['n'] >= self.min_name) & (self.name_pc['share'] >= self.share_name)]
        exp_pc = d['subLocality'].map(self.name_pc['top'])
        wrong = d['subLocality'].notna() & d['postalCode'].notna() & exp_pc.notna() & (exp_pc != d['postalCode']) & ~d['postalCode'].isin(self.brussels)
        if fit: self.pool_ok = self._pool(d, P, d['postalCode'].notna() & ~wrong, '_all', 'postalCode')   # without the doubtful homes
        vote = self._vote(d, P, wrong, '_all', self.pool_ok)
        fixpc = wrong & (vote == exp_pc).fillna(False).astype(bool)                   # neighbours have the name's postalCode -> postalCode was wrong
        fixname = wrong & ~fixpc                                                      # otherwise the name was wrong
        self.wrong_ = (d[wrong].assign(expected_postalCode=exp_pc[wrong], decision=np.where(fixpc[wrong], 'postalCode corrected', 'name refilled'))
                       .groupby(['subLocality', 'postalCode', 'expected_postalCode', 'decision']).size().rename('homes').reset_index()
                       .sort_values('homes', ascending=False))
        d.loc[fixpc, 'postalCode'] = exp_pc[fixpc]
        d.loc[fixname, 'subLocality'] = np.nan
        log['name belonged to another postalCode: postalCode corrected / name refilled'] = (int(fixpc.sum()), int(fixname.sum()))

        # 4. missing subLocality <- 5 nearest TRAIN homes anywhere, accepted only if this name occurs with the home's postalCode
        #    in train (name and postalCode match); otherwise 5 nearest in the same postalCode, then in the locality
        if fit:
            ok = d['subLocality'].notna() & d['postalCode'].notna()
            self.pairs = set(zip(d.loc[ok, 'subLocality'], d.loc[ok, 'postalCode']))
            self.pool_sub_all = self._pool(d, P, ok, '_all', 'subLocality')
            self.pool_sub = self._pool(d, P, ok, 'postalCode', 'subLocality')
            self.pool_sub_loc = self._pool(d, P, d['subLocality'].notna(), 'locality', 'subLocality')
        miss = d['subLocality'].isna()
        cand = self._vote(d, P, miss, '_all', self.pool_sub_all)
        fits = pd.Series([(a, b) in self.pairs for a, b in zip(cand, d['postalCode'])], index=d.index)
        use = miss & cand.notna() & fits
        d.loc[use, 'subLocality'] = cand[use]
        n_all = int(use.sum()); n_conf = int((miss & cand.notna() & ~fits).sum())
        d['subLocality'] = d['subLocality'].fillna(self._vote(d, P, d['subLocality'].isna(), 'postalCode', self.pool_sub))
        n_pc = int((miss & d['subLocality'].notna()).sum()) - n_all
        d['subLocality'] = d['subLocality'].fillna(self._vote(d, P, d['subLocality'].isna(), 'locality', self.pool_sub_loc))
        log['subLocality missing / filled by 5 nearest anywhere / name did not fit the postalCode / then filled in postalCode / in locality / still missing'] = (
            int(miss.sum()), n_all, n_conf, n_pc, int((miss & d['subLocality'].notna()).sum()) - n_all - n_pc, int(d['subLocality'].isna().sum()))

        # 5. locality = most common locality of the postalCode (learned on train), only if >= 80%
        if fit:
            ok = d['postalCode'].notna() & d['locality'].notna(); g = d[ok].groupby('postalCode')['locality']
            self.ls = pd.DataFrame({'top': g.agg(lambda s: s.value_counts().index[0]), 'share': g.agg(lambda s: s.value_counts(normalize=True).iloc[0])})
        top, share = d['postalCode'].map(self.ls['top']), d['postalCode'].map(self.ls['share'])
        change = d['postalCode'].notna() & d['locality'].notna() & (d['locality'] != top) & (share >= self.share_loc)
        d.loc[change, 'locality'] = top[change]
        log['locality changed by the majority rule'] = int(change.sum())

        if self.verbose:
            print(('FIT on train' if fit else 'TRANSFORM') + f' ({len(d)} rows)')
            for k_, v in log.items(): print(f'  {k_}: {v}')
            if len(self.wrong_): print('  names found in another postalCode than where they normally are:'); print(self.wrong_.head(15).to_string(index=False))
        self.log_ = log
        return d.drop(columns='_all')

    def check(self, clean, raw):
        """OK/FAIL checks on a cleaned frame (raw = the frame before cleaning)"""
        def ck(name, ok, detail=''): print(('  OK    ' if ok else '  FAIL  ') + name + (f'   ({detail})' if detail else ''))
        brus = clean['postalCode'].isin(self.brussels)
        bad = sum(((clean['postalCode'] == p) & ((clean['locality'] != l) | (clean['subLocality'] != sb))).sum() for p, (l, sb) in self.brussels.items())
        pc0 = pd.to_numeric(raw['postalCode'], errors='coerce').astype('Int64').astype('string')
        exp_raw = raw['subLocality'].map(self.name_pc['top'])
        wrong0 = raw['subLocality'].notna() & pc0.notna() & exp_raw.notna() & (exp_raw != pc0) & ~pc0.isin(self.brussels)
        chg_pc = pc0.notna() & (clean['postalCode'] != pc0)
        chg_sub = raw['subLocality'].notna() & (clean['subLocality'] != raw['subLocality']) & ~brus
        exp_c = clean['subLocality'].map(self.name_pc['top'])
        left = clean['subLocality'].notna() & clean['postalCode'].notna() & exp_c.notna() & (exp_c != clean['postalCode']) & ~brus
        nloc = clean.dropna(subset=['postalCode', 'locality']).groupby('postalCode')['locality'].nunique()
        print('CHECKS')
        ck('same rows and index', clean.index.equals(raw.index))
        ck('Brussels homes all match the table', bad == 0, f'{bad} differ')
        ck('no Dutch spellings left', not (clean['locality'].isin(self.dutch).any() or clean['subLocality'].isin(self.dutch).any()))
        ck('existing postalCodes changed only where the name belonged to another postalCode', int((chg_pc & ~wrong0).sum()) == 0, f'{int(chg_pc.sum())} changed')
        off = chg_sub & ~wrong0 & raw['postalCode'].notna()          # a home whose postalCode was missing is judged after the fill
        ck('existing subLocality outside Brussels changed only where it belonged to another postalCode', int(off.sum()) == 0, f'{int(chg_sub.sum())} changed, {int(off.sum())} not explained')
        if off.any():
            print('     not explained (raw -> clean):')
            t = pd.DataFrame({'postalCode_raw': pc0[off], 'postalCode_clean': clean.loc[off, 'postalCode'], 'sub_raw': raw.loc[off, 'subLocality'], 'sub_clean': clean.loc[off, 'subLocality']})
            print(t.value_counts(dropna=False).head(15).to_string())
        ck('no name left in a postalCode where it does not belong', int(left.sum()) == 0, f'{int(left.sum())} homes')
        ck('every postalCode has one locality in this frame', (nloc > 1).sum() == 0, f'{(nloc > 1).sum()} with more than one')


f = imputing_data
for f in (imputing_data, test_data): f.loc[f['subLocality'].eq('Moerbeke') & f['locality'].eq('Geraardsbergen'), 'subLocality'] = np.nan
for f in (imputing_data, test_data): f.loc[f['subLocality'].eq('Wondelgem') & f['postalCode'].astype(str).eq('9940'), 'subLocality'] = np.nan
gc = GeoCleaner()
imputed_loc_data= gc.fit(imputing_data)       # learns from train only, returns the cleaned train
test_loc_data = gc.transform(test_data)     # only applies what was learned; use your own test frame name here

gc.check(imputed_loc_data,imputing_data)      # OK/FAIL checks, same as before
gc.check(test_loc_data,  test_data)

#Controleer of elke sublocality maar 1 locality heeft 
ct = pd.crosstab(imputed_loc_data['subLocality'], imputed_loc_data['locality'])
main = ct.idxmax(axis=1)                        # the locality holding most of this sub-locality's homes
share = ct.max(axis=1) / ct.sum(axis=1)         # share of its homes in that locality
hier = pd.DataFrame({'locality': main, 'share': share.round(3), 'homes': ct.sum(axis=1)})
print(hier.sort_values('share').head(50))        # low share = sub-locality spread over several localities

print(gc.name_pc.loc[['Ledeberg', 'Gentbrugge']])

# 
# **Cleaning of postal code, sub-locality and locality**
# The three location columns were cleaned in the following order. All rules are learned on the training data only and then applied unchanged to the test data.
# 
# 1. **Postal code:** Look at the 5 nearest training homes, anywhere. Use the most common postal code among them. (outside of brussels). If a postal code does not match the sublocality eg 9050 should be Ledeberg or Gentbrugge -> the postalcode is imputed from the 5 nearest homes. (if this still doesn't match sublocality, that is fixed there) -> If the neighbours agree with the name's postal code, the postal code is corrected. If they don't, the postal code stays as it is and the subLocality is blanked and refilled in point 3. The postal code isn't fixed in that case. This is fine as we will not use postalcode for fitting, but rather sublocality and locality
# 2. **Brussels region:** a fixed table assigns locality and sub-locality to each Brussels postal code (for example 1020 = Laeken, 1040 = Etterbeek, 1050 = Ixelles), always with the French names. Dutch spellings (Schaarbeek, Elsene, Brussel and others) are replaced.
# 3. **Sub-locality:** Take the most common name among the 5 nearest training homes. Accept it only if that name appears with this home's postal code in training. If not, use the most common name among the 5 nearest homes with the same postal code. If still nothing, use the 5 nearest homes in the same locality.
# 
# 4. **Locality:** each home gets the most common locality of its postal code (when at least 80% agree). Mergers since 2025 (such as Lochristi/Wachtebeke) are kept as the data has them.
# 
# Existing postal codes and sub-localities were not overwritten outside Brussels. The locality is always set to the most common locality of the postal code (of the training data, never the test data!), so a home whose locality contradicts its postal code takes the one of the postal code.


imputed_loc_data = imputed_loc_data.drop('postalCode',axis=1)
test_loc_data = test_loc_data.drop('postalCode',axis=1)


# ## Neighbourhood-variables


"""Fill missing neighbourhood columns (busStopDistance, ...) from the nearest homes, using the 'marker' coordinates.

    from neighbour_impute import NeighbourImputer
    imp = NeighbourImputer(k=5, idw=True)               # distance-weighted mean of the 5 nearest locations (idw=False: median of k)
    imp.evaluate(training_data)                         # hides 10% of the known values and measures the deviation
    imp.fit(training_data)                              # donors = TRAINING data only
    training_data_n = imp.transform(training_data)      # new frames, your originals are not changed
    test_data_n     = imp.transform(test_data)

Why this works: a "distance to the nearest bus stop" can differ between two homes by at most the distance between the
homes. A neighbour 100 m away is therefore never more than 100 m off, and usually much closer.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

COLS = ('busStopDistance', 'schoolDistance', 'trainStopDistance')


def _xy(df, coord, lat0=None):
    """'POINT (x y)' -> metres. Degrees are converted to local metres, anything else is assumed to be metres already."""
    p = df[coord].astype(str).str.extract(r'POINT\s*\(\s*(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s*\)')
    x, y = pd.to_numeric(p[0], errors='coerce').to_numpy(), pd.to_numeric(p[1], errors='coerce').to_numpy()
    ok = ~(np.isnan(x) | np.isnan(y))
    deg = ok.any() and (np.abs(x[ok]) <= 180).mean() > 0.99 and (np.abs(y[ok]) <= 90).mean() > 0.99
    if deg:
        lat0 = np.nanmean(y) if lat0 is None else lat0
        return x * 111_320 * np.cos(np.radians(lat0)), y * 110_540, ok, lat0, True
    return x, y, ok, None, False


class NeighbourImputer:
    def __init__(self, cols=COLS, coord='marker', k=5, max_dist=1000, fallback='locality', idw=True):
        """k: number of distinct nearest locations used (median, or inverse-distance mean if idw=True).
        max_dist: if the nearest donor is further away than this (metres), use the fallback instead.
        fallback: column whose median is used then (e.g. 'locality'); the overall median if that is missing too."""
        self.cols, self.coord, self.k, self.max_dist, self.fallback, self.idw = list(cols), coord, k, max_dist, fallback, idw

    # ------------------------------------------------------------------ building blocks
    def _points(self, df, c):
        """one row per distinct location with a known value (median if a location has several listings)"""
        x, y, ok, _, _ = _xy(df, self.coord, self.lat0)
        v = pd.to_numeric(df[c], errors='coerce').to_numpy(dtype=float)
        m = ok & ~np.isnan(v)
        t = pd.DataFrame({'x': x[m], 'y': y[m], 'v': v[m]})
        if self.fallback in df.columns:
            t['g'] = df[self.fallback].to_numpy()[m]
        return t.groupby(['x', 'y'], sort=False).agg(**{'v': ('v', 'median')}, **({'g': ('g', 'first')} if 'g' in t else {})).reset_index()

    def _predict(self, tree, vals, q, k):
        kk = min(k, len(vals))
        d, i = tree.query(q, k=kk)
        d, i = d.reshape(len(q), -1), i.reshape(len(q), -1)
        v = vals[i]
        if self.idw and kk > 1:
            w = 1 / (d + 10.0)
            return (v * w).sum(1) / w.sum(1), d[:, 0]
        return np.median(v, axis=1), d[:, 0]

    def fit(self, train):
        _, _, _, self.lat0, _ = _xy(train, self.coord)
        self.tree_, self.vals_, self.gmed_, self.med_ = {}, {}, {}, {}
        for c in self.cols:
            p = self._points(train, c)
            self.tree_[c], self.vals_[c] = cKDTree(p[['x', 'y']].to_numpy()), p['v'].to_numpy()
            self.med_[c] = float(np.nanmedian(pd.to_numeric(train[c], errors='coerce')))
            if self.fallback in train.columns:
                self.gmed_[c] = pd.to_numeric(train[c], errors='coerce').groupby(train[self.fallback]).median()
        return self

    def transform(self, df, verbose=True):
        out = df.copy()
        x, y, ok, _, _ = _xy(df, self.coord, self.lat0)
        for c in self.cols:
            v = pd.to_numeric(df[c], errors='coerce')
            need = v.isna().to_numpy()
            fill = np.full(len(df), np.nan)
            near = need & ok
            dist = np.full(len(df), np.nan)
            if near.any():
                pred, d0 = self._predict(self.tree_[c], self.vals_[c], np.column_stack([x[near], y[near]]), self.k)
                fill[near], dist[near] = pred, d0
            far = need & (np.isnan(dist) | (dist > self.max_dist))
            if far.any():                                           # no coordinates, or nearest donor too far away
                g = df[self.fallback].map(self.gmed_[c]) if (self.fallback in df.columns and c in self.gmed_) else pd.Series(np.nan, index=df.index)
                fill[far] = g.fillna(self.med_[c]).to_numpy()[far]
            out[c] = v.where(~need, pd.Series(fill, index=df.index))
            if verbose:
                print(f'{c}: {int(need.sum()):,} missing -> {int((need & ~far).sum()):,} from neighbours '
                      f'(median donor distance {np.nanmedian(dist[need & ~far]) if (need & ~far).any() else np.nan:.0f} m), '
                      f'{int(far.sum()):,} from the {self.fallback} median')
        return out

    # ------------------------------------------------------------------ how big is the deviation?
    def evaluate(self, train, ks=(1, 3, 5), frac=0.1, seed=0):
        """Hide `frac` of the locations that have a known value, fill them from the other locations, compare.
        Whole locations are hidden at once (all listings on the same coordinates), because in real data the missing
        values of one building usually go together."""
        rng = np.random.default_rng(seed); orig = self.idw
        _, _, _, self.lat0, _ = _xy(train, self.coord)
        rows, buckets = [], []
        edges = [0, 25, 100, 250, 500, 1000, np.inf]
        for c in self.cols:
            p = self._points(train, c)
            hide = rng.random(len(p)) < frac
            P, T = p[~hide], p[hide]
            tree, vals = cKDTree(P[['x', 'y']].to_numpy()), P['v'].to_numpy()
            q, truth = T[['x', 'y']].to_numpy(), T['v'].to_numpy()
            mean_v = np.mean(truth) or np.nan
            preds = {}
            for k in ks:
                self.idw = False; preds[f'median of {k} nearest'], d1 = self._predict(tree, vals, q, k)
            self.idw = True; preds[f'distance-weighted mean of {max(ks)}'], _ = self._predict(tree, vals, q, max(ks)); self.idw = False
            if 'g' in P:
                gm = P.groupby('g')['v'].median(); preds[f'{self.fallback} median (no coordinates)'] = T['g'].map(gm).fillna(np.median(vals)).to_numpy()
            preds['overall median'] = np.full(len(T), np.median(vals))
            for name, pr in preds.items():
                e = np.abs(pr - truth)
                rows.append({'column': c, 'method': name, 'MAE': e.mean(), 'median error': np.median(e), '90% of errors below': np.quantile(e, .9),
                             'MAE % of mean': 100 * e.mean() / mean_v, 'n hidden locations': len(T)})
            best = min([n for n in preds if 'nearest' in n], key=lambda n: np.abs(preds[n] - truth).mean())
            e = np.abs(preds[best] - truth)
            bk = pd.cut(d1, edges, right=False)
            b = pd.DataFrame({'column': c, 'nearest donor': bk, 'error': e}).groupby(['column', 'nearest donor'], observed=True)['error'].agg(['size', 'mean', 'max'])
            b.columns = ['n', 'MAE', 'max error']; buckets.append(b)
        self.idw = orig
        res = pd.DataFrame(rows)
        pd.options.display.float_format = '{:,.1f}'.format
        print(f'Hid {frac:.0%} of the locations per column, filled them from the rest (error in the unit of the column, e.g. metres):\n')
        print(res.to_string(index=False))
        print('\nError by distance to the nearest donor (best "nearest" method per column). '
              'Max possible error <= that distance:\n')
        print(pd.concat(buckets).to_string())
        return res

imputed_geo, test_geo = imputed_loc_data.copy(), test_loc_data.copy()    # backup of the frames before the distance fill
dists = ['busStopDistance', 'schoolDistance', 'trainStopDistance']

d, dt = imputed_geo.copy(), test_geo.copy()

# trainStop zeros = "no value" -> missing
for name, f in (('train', d), ('test', dt)):
    z = f['trainStopDistance'].eq(0).fillna(False).astype(bool)
    f.loc[z, 'trainStopDistance'] = np.nan
    print(f'trainStop zeros set to missing, {name}:', int(z.sum()))

# distance-weighted mean of the 5 nearest, fit on TRAIN only, no extra flag columns
imp = NeighbourImputer(k=5, idw=True, fallback='subLocality')
# use imp.evaluate(d) to evaluate the test
imp.fit(d)
imputed_gl, test_gl = imp.transform(d), imp.transform(dt)

# check: missing values in everything the cleaner and the imputer touched (all should be 0)
cols = dists + [ 'subLocality', 'locality']
print(imputed_gl[cols].isna().sum().to_frame('train').join(test_gl[cols].isna().sum().to_frame('test')))
print('rows unchanged:', len(imputed_gl) == len(imputed_geo), len(test_gl) == len(test_geo))



# We will delete mScore as the other distanceVariables already replace this 
imputed_gl=imputed_gl.drop('mScore',axis=1)
test_gl = test_gl.drop('mScore',axis=1)



# Zeros in trainStopDistance become missing, with a trainStop_zero flag from the raw frame.
# For each missing value, take the 5 nearest train locations that have a value (by marker coordinates).
# The fill is their distance-weighted mean, with weight 1 / (distance + 10 m), so closer homes count more.
# If the nearest donor is more than 1,000 m away (or there are no coordinates), use the sub-locality median from train.
# Test homes are filled with train donors only, and nothing is learned from test.
# 


# ### age_var


df =imputed_gl.copy()

AGE_GROUPS =[0, 1980, 2000, 2012, 3000]
AGE_LABELS = ['pre-1980', '1980-1999', '2000-2011', '2012+']
df['yb'] = pd.cut(pd.to_numeric(df['buildYear'], errors='coerce'),
                  bins=AGE_GROUPS, right=False,
                  labels=AGE_LABELS).astype(object)
df['yb'] = (df['yb']
            .fillna(df['buildYear'].astype(str).map({'<1980': 'pre-1980',
                                                     '1980-1999': '1980-1999',
                                                     '2012+': '2012+'}))
            .fillna('missing'))

ct = pd.crosstab(df['buildingCondition'], df['yb'], normalize='index').round(2)
print(ct)

ct.plot(kind='bar', stacked=True, figsize=(10, 5), title='buildYear group share by buildingCondition')
plt.ylabel('share'); plt.xticks(rotation=45); plt.tight_layout(); plt.show()

# counts for isNewBuild
print(pd.crosstab(df['isNewBuild'], df['yb']).reindex(columns=AGE_LABELS).fillna(0).astype(int))

fig, ax = plt.subplots(1, 2, figsize=(15, 5))

im = ax[0].imshow(ct.values, cmap='Blues', aspect='auto', vmin=0, vmax=1)
ax[0].set_xticks(range(len(ct.columns))); ax[0].set_xticklabels(ct.columns, rotation=30)
ax[0].set_yticks(range(len(ct.index))); ax[0].set_yticklabels(ct.index)
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        ax[0].text(j, i, f'{ct.values[i, j]:.2f}', ha='center', va='center',
                   color='white' if ct.values[i, j] > 0.5 else 'black')
ax[0].set_title('buildYear group share within buildingCondition')
fig.colorbar(im, ax=ax[0], fraction=0.046)

pd.crosstab(df['isNewBuild'], df['yb']).reindex(columns=AGE_LABELS).fillna(0).T.plot(kind='bar', ax=ax[1], title='isNewBuild by buildYear group')
ax[1].set_ylabel('count'); ax[1].tick_params(axis='x', rotation=0)

plt.tight_layout(); plt.show()

order = {g: i for i, g in enumerate(AGE_LABELS)}

df['rb'] = pd.cut(pd.to_numeric(df['renovationYear'], errors='coerce'),
                  bins=[0, 1980, 2000, 2012, 3000], right=False, labels=AGE_LABELS).astype(object)

# 1. renovation rules
has_ren = df['renovationYear'].notna()
print('rows with renovationYear:', has_ren.sum())
print('renovated & NEWBUILD:', (has_ren & (df['buildingCondition'] == 'NEWBUILD')).sum())
print('renovated & isNewBuild True:', (has_ren & (df['isNewBuild'] == True).fillna(False)).sum())

both = has_ren & df['yb'].isin(AGE_LABELS) & df['rb'].isin(AGE_LABELS)
viol = both & (df['rb'].map(order) > df['yb'].map(order))
print('renovation band later than build band:', viol.sum(), 'of', both.sum())

# 2. energy and double glazing for every buildingCondition
df['energy'] = pd.to_numeric(df['energyConsumption'], errors='coerce')
df['dg'] = df['hasDoubleGlass'].astype('float')

summary = df.groupby('buildingCondition').agg(
    n_energy=('energy', 'count'),
    energy_p10=('energy', lambda s: s.quantile(0.1)),
    energy_p25=('energy', lambda s: s.quantile(0.25)),
    energy_median=('energy', 'median'),
    energy_p75=('energy', lambda s: s.quantile(0.75)),
    doubleglass_share=('dg', 'mean')).round(2)
print(summary)

# 3. plots
focus = df[df['buildingCondition'].isin(['AS_NEW', 'RENOVATED'])]
fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
bins = np.arange(0, 501, 10)
for cond in ['AS_NEW', 'RENOVATED']:
    s = focus.loc[focus['buildingCondition'] == cond, 'energy'].dropna().clip(upper=500)
    ax[0].hist(s, bins=bins, density=True, alpha=0.5, label=cond)
ax[0].set_title('energyConsumption: AS_NEW vs RENOVATED'); ax[0].legend()

plot_df = df.dropna(subset=['energy'])
plot_df.boxplot(column='energy', by='buildingCondition', ax=ax[1], showfliers=False, rot=45)
ax[1].set_title('energyConsumption by buildingCondition'); ax[1].set_xlabel('')
summary['doubleglass_share'].plot(kind='bar', ax=ax[2], title='share with double glazing')
ax[2].set_ylabel('share'); ax[2].tick_params(axis='x', rotation=45)

plt.tight_layout(); plt.show()

has_ren = df['renovationYear'].notna()
n_ren = has_ren.sum()
new_cond = has_ren & (df['buildingCondition'] == 'NEWBUILD')
new_flag = has_ren & (df['isNewBuild'] == True).fillna(False)
either = new_cond | new_flag

print('homes with renovationYear:', n_ren)
print('  buildingCondition NEWBUILD:', new_cond.sum(), f'({new_cond.sum() / n_ren:.4%})')
print('  isNewBuild True:           ', new_flag.sum(), f'({new_flag.sum() / n_ren:.4%})')
print('  either exception:          ', either.sum(), f'({either.sum() / n_ren:.4%})')

# ### what we know:
# - If isNewBuild ==  True -> buildYear : +2012 -> we can use this to fill missing buildyear 
# - If buildingCondition == NEWBUILD -> buildYear : +2012 in 98% of the cases - will make this assumption 
# - TO_RENOVATE or TO_REFURBISH -> buildYear < 2000 (bucket <1980 or 1980-1999)
# - TO_REBUILD -> buildYear < 2012 (about 1% of TO_REBUILD homes are 2000-2011, never 2012+)
# - AS_NEW and RENOVATED are VERY SIMILAR in price/energyconsumption and doubleglass -> We will equate these groups to eachother to reduce compute time (there are very few renovated homes in the data set too)
# - If renovationYear -> buildYear must be smaller 
# - We will assume that a home with a renovationYear is NEVER a buildingCondition='NEWBUILD' and isNewBuild is never true in that case (this is almost always true (less than 1% exeptions))
# 
# 


YEAR_BINS = (1980, 2000, 2012)
COND_MERGE = {'AS_NEW': 'AS_NEW/RENOVATED', 'RENOVATED': 'AS_NEW/RENOVATED'}

# ---------------------------------------------------------------- preparation (stateless)
def year_labels(bins=YEAR_BINS):
    b = list(bins)
    return [f'<{b[0]}'] + [f'{a}-{c - 1}' for a, c in zip(b[:-1], b[1:])] + [f'{b[-1]}+']


def year_bucket(s, bins=YEAR_BINS):
    """Year -> bucket label ([a, b) bins, so 2012 is in '2012+'). Missing stays missing."""
    b = list(bins)
    return pd.cut(pd.to_numeric(s, errors='coerce'), [-np.inf] + b + [np.inf],
                  labels=year_labels(b), right=False).astype(object)
def prepare(df, year_bins=YEAR_BINS, cond_merge=COND_MERGE):
    """Bucket buildYear and merge condition levels. Safe to run on train and test; skips if already done."""
    d = df.copy()
    by = d['buildYear'].dropna()
    if not (len(by) and by.astype(str).isin(year_labels(year_bins)).all()):
        d['buildYear'] = year_bucket(d['buildYear'], year_bins)
    c = d['buildingCondition'].astype(object)
    d['buildingCondition'] = c.where(c.isna(), c.map(lambda z: cond_merge.get(z, z)))
    return d


imputed_gla = prepare(imputed_gl, cond_merge={'AS_NEW': 'AS_NEW/RENOVATED', 'RENOVATED': 'AS_NEW/RENOVATED'})
imputed_gla.loc[imputed_gla['isNewBuild'].eq(True).fillna(False).astype(bool) & imputed_gla['buildingCondition'].isna(), 'buildingCondition'] = 'ISNEWBUILD'
imputed_gla.loc[(imputed_gla['isNewBuild'].eq(True) | imputed_gla['buildingCondition'].isin(['NEWBUILD', 'ISNEWBUILD'])).fillna(False).astype(bool) & imputed_gla['buildYear'].isna(), 'buildYear'] = '2012+'
imputed_gla.loc[pd.to_numeric(imputed_gla['renovationYear'], errors='coerce').ge(2012).fillna(False).astype(bool) & imputed_gla['buildingCondition'].isna(), 'buildingCondition'] = 'AS_NEW'
imputed_gla.loc[imputed_gla['buildingCondition'].isin(['NEWBUILD', 'ISNEWBUILD']).fillna(False).astype(bool), 'buildYear'] = '2012+'


test_gla = prepare(test_gl, cond_merge={'AS_NEW': 'AS_NEW/RENOVATED', 'RENOVATED': 'AS_NEW/RENOVATED'})
test_gla.loc[test_gla['isNewBuild'].eq(True).fillna(False).astype(bool) & test_gla['buildingCondition'].isna(), 'buildingCondition'] = 'ISNEWBUILD'
test_gla.loc[(test_gla['isNewBuild'].eq(True) | test_gla['buildingCondition'].isin(['NEWBUILD', 'ISNEWBUILD'])).fillna(False).astype(bool) & test_gla['buildYear'].isna(), 'buildYear'] = '2012+'
test_gla.loc[pd.to_numeric(test_gla['renovationYear'], errors='coerce').ge(2012).fillna(False).astype(bool) & test_gla['buildingCondition'].isna(), 'buildingCondition'] = 'AS_NEW'
test_gla.loc[test_gla['buildingCondition'].isin(['NEWBUILD', 'ISNEWBUILD']).fillna(False).astype(bool), 'buildYear'] = '2012+'


# Property Type 
# - HOUSE vs APPARTMENT 
# - Secondary Housing Type (loft, duplex, appartment) (89% is HUIS/APPARTMENT)
# - 
# 


import numpy as np
import pandas as pd
from itertools import combinations, product
from sklearn.linear_model import LinearRegression

#THIS CODE SHOULD BE DELETED LATER ON!

BASE = ['numberOfBathrooms', 'numberOfBedrooms', 'energyConsumption','habitableArea']


def _categorize(col, b):
    if b is None:
        out = col.astype(object)
    elif isinstance(b, dict):                                      # merge/rename categories
        out = col.astype(object).map(lambda z: b.get(z, z) if pd.notna(z) else z)
    else:                                                          # numeric bin edges
        b = list(b)
        labels = [f'<{b[0]:g}'] + [f'{a:g}-{c:g}' for a, c in zip(b[:-1], b[1:])] + [f'>={b[-1]:g}']
        out = pd.cut(pd.to_numeric(col, errors='coerce'), [-np.inf] + b + [np.inf],
                     labels=labels, right=False).astype(object)
    return out.where(out.notna(), 'MISSING').astype(str)


def compare_models(df, add, base=BASE, target='ln(price)', test=None, max_models=300, bins=None):
    """add: {'buildYear': 'both', 'buildingCondition': 'cat', 'floor': 'lin', ...}
    'lin' = numeric (missing -> median + a was-missing indicator, rows are kept)
    'cat' = dummies (missing -> its own level)   'both' = tries lin AND cat.
    Every combination of the added variables is fitted (1, 2, 3, ... at a time).
    test = optional hold-out frame for out-of-sample MAPE.
    bins = choose the categories of a 'cat' variable, e.g.
           {'buildYear': [1945, 1970, 1990, 2000, 2012],            # numeric: edges, [a, b) bins, 2012 -> '2012+'
            'buildingCondition': {'TO_RENOVATE': 'BAD', 'TO_REBUILD': 'BAD'}}   # categorical: merge levels"""
    bins = bins or {}
    base = list(base)
    add = {v: 'both' for v in add} if not isinstance(add, dict) else dict(add)

    def prep(x, medians=None):
        x = x.dropna(subset=[target] + base).copy()                 # only the base variables drop rows
        med = {} if medians is None else medians
        for v, ty in add.items():
            if ty in ('lin', 'both'):
                num = pd.to_numeric(x[v], errors='coerce')
                if medians is None:
                    med[v] = num.median()
                x[v + '__miss'] = num.isna().astype(float)
                x[v + '__lin'] = num.fillna(med[v])
            if ty in ('cat', 'both'):
                x[v + '__cat'] = _categorize(x[v], bins.get(v))
        return x, med

    d, med = prep(df)
    t = prep(test, med)[0] if test is not None else None
    for v in bins:
        if v in add and add[v] in ('cat', 'both'):
            print(f'  {v} categories:', d[v + '__cat'].value_counts().to_dict())
    miss = {v: d[v + '__miss'].sum() for v, ty in add.items() if ty in ('lin', 'both')}
    print(f'{len(d):,} rows used (only rows missing a BASE variable or the target are dropped)')
    for v, n in miss.items():
        if n: print(f'  {v}: {int(n):,} missing -> filled with median + indicator in "lin" models')

    def design(x, spec, cols=None):
        lin = list(base)
        cat = []
        for v, kind in spec:
            if kind == 'lin':
                lin += [v + '__lin'] + ([v + '__miss'] if miss[v] else [])
            else:
                cat.append(v + '__cat')
        X = x[lin].astype(float)
        if cat:
            X = pd.concat([X, pd.get_dummies(x[cat], drop_first=True, dtype=float)], axis=1)
        if cols is not None:
            return X.reindex(columns=cols, fill_value=0.0)
        return X.loc[:, X.nunique() > 1]                             # drop constant columns

    def mape(y, p):
        return np.mean(np.abs(np.exp(p) - np.exp(y)) / np.exp(y)) * 100

    y = d[target].astype(float)

    def run(spec):
        X = design(d, spec)
        m = LinearRegression().fit(X, y)
        p = m.predict(X)
        n, k = X.shape
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        label = ' + '.join(f'{v}({kind})' for v, kind in spec) or 'base'
        row = {'n_added': len(spec), 'model': label, 'params': k,
               'adj_R2': 1 - (1 - r2) * (n - 1) / (n - k - 1), 'MAPE_%': mape(y, p)}
        if t is not None:
            row['MAPE_test_%'] = mape(t[target].astype(float), m.predict(design(t, spec, X.columns)))
        return row

    kinds = {v: (['lin', 'cat'] if ty == 'both' else [ty]) for v, ty in add.items()}
    specs = [()]
    for size in range(1, len(add) + 1):
        for subset in combinations(add, size):
            for combo in product(*[kinds[v] for v in subset]):
                specs.append(tuple(zip(subset, combo)))
    if len(specs) > max_models:
        raise ValueError(f'{len(specs)} models; raise max_models or add fewer variables')

    out = pd.DataFrame([run(s) for s in specs])
    out['d_adj_R2'] = out['adj_R2'] - out.loc[0, 'adj_R2']
    out['d_MAPE'] = out['MAPE_%'] - out.loc[0, 'MAPE_%']
    return out.sort_values(['n_added', 'adj_R2'], ascending=[True, False]).round(4).reset_index(drop=True)

res = compare_models(imputing_data,
    add={'buildYear': 'both', 'buildingCondition': 'cat', 'isNewBuild': 'cat','renovationYear':'lin'},
    bins={
        'buildYear': [1980,2000, 2012]
    })
print(res.to_string())

# From this we can see that the best MAPE's are buildyear + buildingCondition+isNewBuid +renovationYear(lin) and Buildyear(cat)+buildingCondition(cat) we will use the latter as improvement of MAPE is very small and 3 parameters more, then we can use isNewBuild and renovationYear(lin) to impute the data better.


# We see that 0m occurs in mainly rural communities. This suggests that 0m is a placeholder and actually is a missing value rather than a true zero m, this is why we convert 0m to nans


# ## Energy variables


imputed_gla['buildingCondition'] = imputed_gla['buildingCondition'].replace('AS_NEW', 'AS_NEW/RENOVATED')
test_gla['buildingCondition'] = test_gla['buildingCondition'].replace('AS_NEW', 'AS_NEW/RENOVATED')
print(imputed_gla['buildingCondition'].value_counts(dropna=False))

df = imputed_gla.copy()
df['yb'] = df['buildYear'].astype(str).replace('nan', 'missing')
YB = ['<1980', '1980-1999', '2000-2011', '2012+', 'missing']

energy = ["energyConsumption", "certificateDate", "eLevel", "kLevel", "heatingType",
          "hasCentralHeating", "hasSolarBoiler", "hasSolarPanels", "hasSingleGlass", "hasDoubleGlass"]

df['energy_n'] = pd.to_numeric(df['energyConsumption'], errors='coerce')
df['klevel_n'] = pd.to_numeric(df['kLevel'], errors='coerce')
df['cert_yes'] = df['certificateDate'].notna()
for c in ['hasSolarPanels', 'hasSolarBoiler', 'hasSingleGlass', 'hasDoubleGlass', 'hasCentralHeating']:
    df[c + '_f'] = df[c].astype('float')

# ---------- numbers ----------
print('% missing:'); print((df[energy].isna().mean() * 100).round(2).sort_values(ascending=False))
print('\nSpearman kLevel vs energy:', round(df[['klevel_n', 'energy_n']].corr('spearman').iloc[0, 1], 3))
print('phi singleGlass vs doubleGlass:', round(df[['hasSingleGlass_f', 'hasDoubleGlass_f']].corr().iloc[0, 1], 3))
print('\nmedian energy by hasSolarPanels:'); print(df.groupby('hasSolarPanels_f')['energy_n'].median())
print('\nmedian energy, buildYear group x housingType:')
print(df.pivot_table(values='energy_n', index='yb', columns='housingType', aggfunc='median', observed=True).reindex(YB).round(0))
print('\nmedian energy, solar panels x housingType:')
print(df.pivot_table(values='energy_n', index='hasSolarPanels_f', columns='housingType', aggfunc='median', observed=True).round(0))
print('\nmedian energy by buildingCondition:')
print(df.groupby('buildingCondition', observed=True)['energy_n'].agg(['count', 'median']).round(0))

# ---------- figure 1 ----------
fig, ax = plt.subplots(2, 3, figsize=(20, 11))

(df[energy].isna().mean() * 100).sort_values().plot.barh(ax=ax[0, 0], title='% missing per energy variable')

miss = df[energy].isna().astype(float).corr()
im = ax[0, 1].imshow(miss.values, cmap='RdBu', vmin=-1, vmax=1)
ax[0, 1].set_xticks(range(len(energy))); ax[0, 1].set_xticklabels(energy, rotation=90, fontsize=8)
ax[0, 1].set_yticks(range(len(energy))); ax[0, 1].set_yticklabels(energy, fontsize=8)
ax[0, 1].set_title('missing values together? (corr of missingness)'); fig.colorbar(im, ax=ax[0, 1], fraction=0.046)

s = df[['klevel_n', 'energy_n']].dropna()
s = s.sample(min(5000, len(s)), random_state=0)
ax[0, 2].scatter(s['klevel_n'], s['energy_n'], s=4, alpha=0.4)
ax[0, 2].set_title('kLevel vs energyConsumption (sample)'); ax[0, 2].set_xlabel('kLevel'); ax[0, 2].set_ylabel('energy')

d = df.dropna(subset=['energy_n'])
data = [d.loc[d['yb'] == g, 'energy_n'] for g in YB]
ax[1, 0].boxplot(data, showfliers=False); ax[1, 0].set_xticklabels(YB, rotation=20)
ax[1, 0].set_title('energy by buildYear group')

types = d['housingType'].dropna().unique()
ax[1, 1].boxplot([d.loc[d['housingType'] == t, 'energy_n'] for t in types], showfliers=False)
ax[1, 1].set_xticklabels(types); ax[1, 1].set_title('energy by housingType')

sp = d.dropna(subset=['hasSolarPanels_f'])
ax[1, 2].boxplot([sp.loc[sp['hasSolarPanels_f'] == v, 'energy_n'] for v in (0.0, 1.0)], showfliers=False)
ax[1, 2].set_xticklabels(['no panels', 'panels']); ax[1, 2].set_title('energy by hasSolarPanels')

plt.tight_layout(); plt.show()

# ---------- figure 2 ----------
fig2, ax2 = plt.subplots(2, 3, figsize=(20, 11))

pd.crosstab(df['hasSingleGlass'].astype(str), df['hasDoubleGlass'].astype(str)).plot.bar(
    ax=ax2[0, 0], title='hasSingleGlass x hasDoubleGlass (counts)', rot=0)

df['heatingType'].value_counts(dropna=False).head(10).plot.bar(ax=ax2[0, 1], title='heatingType (top 10, NaN included)', rot=45)

top = df['heatingType'].value_counts().head(5).index
t = df[df['heatingType'].isin(top)]
pd.crosstab(t['heatingType'], t['hasCentralHeating'].astype(str), normalize='index').plot(
    kind='bar', stacked=True, ax=ax2[0, 2], title='hasCentralHeating share by heatingType', rot=30)

df.groupby('yb')['cert_yes'].mean().reindex(YB).plot.bar(ax=ax2[1, 0], title='share with certificateDate by buildYear group', rot=20)

df.groupby('buildingCondition', observed=True)['energy_n'].median().plot.bar(ax=ax2[1, 1], title='median energy by buildingCondition', rot=45)

df.groupby('heatingType', observed=True)['energy_n'].agg(['count', 'median']).query('count > 500')['median'].sort_values().plot.barh(
    ax=ax2[1, 2], title='median energy by heatingType (>500 homes)')

plt.tight_layout(); plt.show()

import numpy as np, pandas as pd, matplotlib.pyplot as plt

df = imputed_gla.copy()
df['heat'] = df['heatingType'].astype(object).fillna('(missing)')
df['energy_n'] = pd.to_numeric(df['energyConsumption'], errors='coerce')
df['house'] = (df['housingType'].astype(str) == 'HOUSE').astype(float)
yb = df['buildYear'].astype(object)
df['new'] = yb.map(lambda v: np.nan if pd.isna(v) else float(str(v) == '2012+'))
df['old'] = yb.map(lambda v: np.nan if pd.isna(v) else float(str(v) == '<1980'))
df['solar'] = df['hasSolarPanels'].astype('float')

g = df.groupby('heat')
t = pd.DataFrame({
    'n': g.size(),
    'n_energy': g['energy_n'].count(),
    'energy_p25': g['energy_n'].quantile(.25),
    'energy_median': g['energy_n'].median(),
    'energy_p75': g['energy_n'].quantile(.75),
    'house_share': g['house'].mean(),
    'share_2012+': g['new'].mean(),
    'share_<1980': g['old'].mean(),
    'solar_share': g['solar'].mean()}).sort_values('n', ascending=False)
print(t.round(2).to_string())

p = t[(t['n'] >= 30) & (t.index != '(missing)')]          # categories with enough homes to read
fig, ax = plt.subplots(2, 3, figsize=(20, 10))

p['n'].plot.bar(ax=ax[0, 0], logy=True, title='homes per category (log scale)', rot=60)

e = p.dropna(subset=['energy_median'])
ax[0, 1].bar(e.index, e['energy_median'], yerr=[e['energy_median'] - e['energy_p25'], e['energy_p75'] - e['energy_median']], capsize=3)
ax[0, 1].set_title('energy: median and 25-75% range'); ax[0, 1].tick_params(axis='x', rotation=60)

p['house_share'].plot.bar(ax=ax[0, 2], title='share of houses (rest = apartments)', rot=60)
p[['share_<1980', 'share_2012+']].plot.bar(ax=ax[1, 0], title='build period of known years', rot=60)
p['solar_share'].plot.bar(ax=ax[1, 1], title='share with solar panels', rot=60)
ax[1, 2].axis('off')
plt.tight_layout(); plt.show()

# GAS	-> GAS	Big (about 274k homes), energy median 230.
# FUEL_OIL -> FUEL_OIL	415, 80% houses, 80% pre-1980.
# SOLID_FUEL ->	WOOD_FUEL, COAL, PELLET_FUEL, 27, 13, 14	440 to 640, almost all old houses. Code 27 behaves exactly like coal.
# ELECTRICAL -> ELECTRICAL	368, a mix of ages, 50% houses.
# HEAT_PUMP -> HEAT_PUMP	160 with a wide spread, 60% new builds.
# LOW_ENERGY -> GEO_THERMAL, SOLAR, CONVECTORS	Median 35 to 50, 80 to 90% new builds. Convectors are mostly new apartments.
# OTHER -> 30, 29, 17, 18, UNKNOWN, HOT_AIR, (missing)	Small, mixed, and no clear profile. Their energy is between gas and electrical.


MAP = {'GAS': 'GAS', 'FUEL_OIL': 'FUEL_OIL', 'ELECTRICAL': 'ELECTRICAL', 'HEAT_PUMP': 'HEAT_PUMP',
       'WOOD_FUEL': 'SOLID_FUEL', 'COAL': 'SOLID_FUEL', 'PELLET_FUEL': 'SOLID_FUEL', '27': 'SOLID_FUEL', '13': 'SOLID_FUEL', '14': 'SOLID_FUEL',
       'GEO_THERMAL': 'LOW_ENERGY', 'SOLAR': 'LOW_ENERGY', 'CONVECTORS': 'LOW_ENERGY', 'UNKNOWN': 'MISSING_HEAT',
       'SOLID_FUEL': 'SOLID_FUEL', 'LOW_ENERGY': 'LOW_ENERGY', 'OTHER_HEAT': 'OTHER_HEAT', 'MISSING_HEAT': 'MISSING_HEAT'}

def heat_group(s):
    s = s.astype(object)
    g = s.astype(str).map(MAP).fillna('OTHER_HEAT')
    return g.where(s.notna(), 'MISSING_HEAT') # real missing values -> MISSING

for name, d in [('imputed_gla', imputed_gla), ('test_gla', test_gla)]:
    d['heatingType'] = heat_group(d['heatingType'])       # same column name, changed in place
    d['energy_n'] = pd.to_numeric(d['energyConsumption'], errors='coerce')
    print(f'\n{name}')
    print(d.groupby('heatingType')['energy_n'].describe()[['count', '25%', '50%', '75%']].round(0))
    print('homes per group:'); print(d['heatingType'].value_counts())
    d.drop(columns='energy_n', inplace=True)

# Level and kLevel: about 96% and 98% missing. eLevel tracks energy almost linearly, so it adds nothing energyConsumption doesn't already give.
# hasSolarBoiler: about 90% missing.
# hasSingleGlass: about 93% missing, and the known values mostly agree with hasDoubleGlass.
# hasCentralHeating: about 82% missing, and "True" is rare in every heating type, so it mostly means "not stated".
# Missingness: the variables don't go missing together much. The strongest pairs are about 0.4: energy with certificateDate, and heating with solar boiler. So the gaps aren't systematic.


# buildYear: the median falls steadily from about 335 (<1980) to about 250, 165 and 70 (2012+). Homes with a missing year look like the old group, at about 350 kWh/m2 .
# 
# housingType: about 165kWh/m2 for apartments against about 335kWh/m2  for houses.
# buildingCondition: a clear ladder, from NEWBUILD and ISNEWBUILD (about 60 to 70) up through AS_NEW (about 240), GOOD (about 270), TO_REBUILD (about 355) and TO_REFURBISH (about 430) to TO_RENOVATE (about 550). This is a strong predictor.
# hasSolarPanels: the median is about 270 without panels and about 165 with. This is partly because newer homes have panels. The pivot table printed above the plots shows that.
# heatingType: heat pump about 160, gas about 230, electrical about 365, fuel oil about 415, wood about 460. The numeric categories 29 and 30 sit near gas, so putting them in OTHER is harmless.


# ## Size - Layout variables


d = imputed_gla.copy()
d['area'] = pd.to_numeric(d['habitableArea'], errors='coerce')
typ, sec = d['housingType'].astype(object), d['secondaryHousingType'].astype(object)
cases = {'housingType APARTMENT, secondary HOUSE': (typ == 'APARTMENT') & (sec == 'HOUSE'),
         'housingType HOUSE, secondary APARTMENT': (typ == 'HOUSE') & (sec == 'APARTMENT'),
         'normal apartments': (typ == 'APARTMENT') & (sec == 'APARTMENT'),
         'normal houses': (typ == 'HOUSE') & (sec == 'HOUSE')}
print(pd.DataFrame({k: d.loc[m, 'area'].describe()[['count', '25%', '50%', '75%']] for k, m in cases.items()}).round(0).T)

# Find that some housingtypes don't match secondary housingtypes, those secondary housing types will be 'emptied' 


df = imputed_gla.copy()
df['typ'] = df['housingType'].astype(object).fillna('(missing)')
df['sec'] = df['secondaryHousingType'].astype(object).fillna('(missing)')
df['det'] = df['detachment'].astype(object).fillna('(missing)')
df['sides'] = df['numberOfSides'].map(lambda v: '(missing)' if pd.isna(v) else str(int(float(v)))).astype(object)
df['house'] = (df['typ'] == 'HOUSE').astype(float)
df['area'] = pd.to_numeric(df['habitableArea'], errors='coerce')
df['energy_n'] = pd.to_numeric(df['energyConsumption'], errors='coerce')
df['bed3'] = df['numberOfBedrooms'].astype(object).map(lambda v: np.nan if pd.isna(v) else float(str(v) in ('3', '3+')))
yb = df['buildYear'].astype(object)
df['new'] = yb.map(lambda v: np.nan if pd.isna(v) else float(str(v) == '2012+'))
df['old'] = yb.map(lambda v: np.nan if pd.isna(v) else float(str(v) == '<1980'))
df['garden'] = df['hasGarden'].astype('float')
df['solar'] = df['hasSolarPanels'].astype('float')
df['public'] = df['isPublicSale'].astype('float')

# ---------- profile of every secondary type
g = df.groupby('sec')
profile = pd.DataFrame({
    'n': g.size(), 'house_share': g['house'].mean(),
    'area_p25': g['area'].quantile(.25), 'area_median': g['area'].median(), 'area_p75': g['area'].quantile(.75),
    'share_3plus_bedrooms': g['bed3'].mean(), 'energy_median': g['energy_n'].median(),
    'share_2012+': g['new'].mean(), 'share_<1980': g['old'].mean(),
    'garden_share': g['garden'].mean(), 'public_sale_share': g['public'].mean()}).sort_values('n', ascending=False)
print(profile.round(2).to_string())
print('\nsecondary type x housingType (counts):')
print(pd.crosstab(df['sec'], df['typ']).sort_values('HOUSE', ascending=False).to_string())
print('\ndetachment x numberOfSides (counts):')
print(pd.crosstab(df['det'], df['sides']).to_string())

p = profile[profile['n'] >= 30]

# ---------- figure 1: who are the secondary types?
fig, ax = plt.subplots(2, 3, figsize=(21, 11))
ct = pd.crosstab(df['sec'], df['typ']); ct = ct.loc[ct.sum(1).sort_values().index]
ct.plot.barh(ax=ax[0, 0], logx=True, stacked=False, title='secondary type by housingType (counts, log scale)')

p['house_share'].plot.bar(ax=ax[0, 1], title='share of houses (rest = apartments)', rot=70)
a = p.dropna(subset=['area_median'])
ax[0, 2].bar(a.index, a['area_median'], yerr=[a['area_median'] - a['area_p25'], a['area_p75'] - a['area_median']], capsize=3)
ax[0, 2].set_title('habitableArea: median and 25-75% range'); ax[0, 2].tick_params(axis='x', rotation=70)

p[['share_<1980', 'share_2012+']].plot.bar(ax=ax[1, 0], title='build period of known years', rot=70)
p['share_3plus_bedrooms'].plot.bar(ax=ax[1, 1], title='share with 3 or more bedrooms', rot=70)
p['energy_median'].plot.bar(ax=ax[1, 2], title='median energyConsumption', rot=70)
plt.tight_layout(); plt.show()

# ---------- figure 2: detachment, numberOfSides, isPublicSale
fig2, ax2 = plt.subplots(2, 3, figsize=(21, 11))
ct = pd.crosstab(df['det'], df['sides'])
ax2[0, 0].imshow(np.log10(ct.values + 1), cmap='Blues', aspect='auto')
ax2[0, 0].set_xticks(range(ct.shape[1])); ax2[0, 0].set_xticklabels(ct.columns)
ax2[0, 0].set_yticks(range(ct.shape[0])); ax2[0, 0].set_yticklabels(ct.index)
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        ax2[0, 0].text(j, i, f'{ct.values[i, j]:,}', ha='center', va='center', fontsize=8)
ax2[0, 0].set_title('detachment x numberOfSides (counts)'); ax2[0, 0].set_xlabel('numberOfSides')

pd.crosstab(df['typ'], df['det'], normalize='index').plot.bar(ax=ax2[0, 1], stacked=True, rot=0, title='detachment share by housingType')
pd.crosstab(df['typ'], df['sides'], normalize='index').plot.bar(ax=ax2[0, 2], stacked=True, rot=0, title='numberOfSides share by housingType')

pd.crosstab(df['det'], df['typ']).plot.bar(ax=ax2[1, 0], rot=0, title='detachment counts by housingType')
ps = df.groupby('sec')['public'].agg(['mean', 'size']).query('size >= 100')['mean'].sort_values()
ps.plot.barh(ax=ax2[1, 1], title='share public sale by secondary type (>=100 homes)')
df.groupby(df['buildYear'].astype(object).fillna('missing'))['public'].mean().plot.bar(ax=ax2[1, 2], rot=20, title='share public sale by build period')
plt.tight_layout(); plt.show()

SEC = {'APARTMENT': 'APT_STANDARD', 'GROUND_FLOOR': 'APT_GROUND',
       'DUPLEX': 'APT_LARGE', 'PENTHOUSE': 'APT_LARGE', 'TRIPLEX': 'APT_LARGE', 'LOFT': 'APT_LARGE',
       'STUDIO': 'APT_SMALL', 'ROOM': 'APT_SMALL', 'SERVICE_FLAT': 'APT_SERVICE',
       'HOUSE': 'HOUSE_STANDARD', 'TOWN_HOUSE': 'HOUSE_STANDARD', 'BELETAGE': 'HOUSE_STANDARD', 'HOMESTEAD': 'HOUSE_STANDARD',
       'VILLA': 'HOUSE_LARGE', 'MANSION': 'HOUSE_LARGE', 'EXCEPTIONAL_PROPERTY': 'HOUSE_LARGE', 'MANOR_HOUSE': 'HOUSE_LARGE', 'FINCA': 'HOUSE_LARGE',
       'FARM': 'HOUSE_RURAL', 'COTTAGE': 'HOUSE_RURAL', 'CASTLE': 'HOUSE_RURAL'}          # everything else -> OTHER
APT_G = {'APT_STANDARD', 'APT_GROUND', 'APT_LARGE', 'APT_SMALL', 'APT_SERVICE'}
HOUSE_G = {'HOUSE_STANDARD', 'HOUSE_LARGE', 'HOUSE_RURAL'}

def sec_group(df):
    typ = df['housingType'].astype(object)
    g = df['secondaryHousingType'].astype(object).map(SEC).fillna('OTHER')
    g = g.mask((typ == 'APARTMENT') & g.isin(HOUSE_G), 'APT_STANDARD')       # housingType wins
    g = g.mask((typ == 'HOUSE') & g.isin(APT_G), 'HOUSE_STANDARD')
    return g

for d in (imputed_gla, test_gla):
    d['secondaryHousingType'] = sec_group(d)
    d.drop(columns=['numberOfSides'], inplace=True, errors='ignore')

#DELETED NUMBER OF SIDES


for n, d in [('train', imputed_gla), ('test', test_gla)]:
    print(f'\n{n}')
    print(pd.crosstab(d['secondaryHousingType'], d['housingType'].astype(object), margins=True).to_string())

    
for n, d in [('train', imputed_gla), ('test', test_gla)]:
    print(n, 'missing detachment before:', int(d['detachment'].isna().sum()))
    d['detachment'] = d['detachment'].astype(object).fillna('missing')
    print('  ', d['detachment'].value_counts().to_dict())
    

# **Grouping of `secondaryHousingType`**
# 
# `secondaryHousingType` has 31 categories, but 89% of the homes sit in just two (HOUSE and APARTMENT), and many categories have fewer than 100 homes. We therefore grouped the categories into nine subtypes, based only on the training data and without using the price. Each subtype belongs to exactly one housing type, except OTHER.
# 
# Apartments were divided by size, garden and energy profile. Standard apartments (93 m²) form the reference. Ground-floor apartments have the same size (96 m²) but a garden far more often (40% against 10%). Duplexes, penthouses, triplexes and lofts are clearly larger (115 to 154 m²) and form one group. Studios and rooms are small (47 to 67 m²) and almost never have three or more bedrooms. Service flats are a separate group, because they are small (67 m²), mostly new (74%) and have the lowest energy consumption (100).
# 
# Houses were divided into standard houses, including town houses, belétages and homesteads (160 to 190 m²), large houses such as villas, mansions and manor houses (245 to 295 m²), and rural houses, meaning farms, cottages and castles. The rural houses are marked by their energy consumption (513 to 654), well above the standard house (339), and by their age (80 to 100% built before 1980).
# 
# Mixed-use and miscellaneous types (for example MIXED_COMMERCIAL, INVESTMENT_PROPERTY and PARKING) share no profile, are individually too small to estimate reliably, and occur in both housing types, so they form the group OTHER.
# 
# Where the secondary type contradicts the housing type (about 330 homes, 0.07%), the housing type was kept. The living area of those homes matches the housing type, not the secondary type. For the 170 apartments labelled HOUSE the median is 100 m², against 93 m² for normal apartments, and for the 117 houses labelled APARTMENT it is 257 m², against 167 m² for normal houses.
# 
# 


# 


# Detachment missing, sides known: 0 houses. The cross-table printed shows that every one of the 51,192 houses with a missing detachment also has a missing number of sides.
# Sides missing, detachment known: also 0 houses. In the earlier detachment × sides table, the "(missing)" sides column is 0 for detached, semi-detached and terraced.
# So detachment and sides is the 'same'


# ## Layout-size Variables


df = imputed_gla.copy()
df['typ'] = df['housingType'].astype(object)
num = lambda c: pd.to_numeric(df[c], errors='coerce')
df['area'], df['barea'], df['earea'] = num('habitableArea'), num('buildingArea'), num('estimatedArea')
df['bed_n'] = pd.to_numeric(df['numberOfBedrooms'].astype(object).replace('3+', '3'), errors='coerce')

def lab(c, mx):                                                  # readable labels, large values lumped, missing separate
    def f(v):
        if pd.isna(v): return 'missing'
        s = str(v)
        try:
            x = float(s)
            return str(int(x)) if x <= mx else f'{mx + 1}+'
        except ValueError:
            return s                                             # e.g. '3+'
    return df[c].map(f)
def order(s):
    return sorted(set(s), key=lambda k: (k == 'missing', float(k.rstrip('+')) if k != 'missing' else 0))

LC = {'numberOfBedrooms': 8, 'numberOfBathrooms': 5, 'numberOfToilets': 6, 'numberOfFloors': 6}
for c, mx in LC.items():
    df['L_' + c] = lab(c, mx)
OB = order(df['L_numberOfBathrooms']); OBD = order(df['L_numberOfBedrooms'])

# ---------- tables
print('zero bedrooms by secondary type (a real 0 would be studios):')
print(df.loc[df['L_numberOfBedrooms'] == '0', 'secondaryHousingType'].astype(object).value_counts().head(8).to_string())
print('\nzero bathrooms by secondary type:')
print(df.loc[df['L_numberOfBathrooms'] == '0', 'secondaryHousingType'].astype(object).value_counts().head(8).to_string())
m = df['area'].isna()
print(f'\nhabitableArea missing: {int(m.sum()):,} homes. Of those, share where the helper variable is known:')
print(pd.Series({'numberOfBedrooms': df.loc[m, 'numberOfBedrooms'].notna().mean(), 'buildingArea': df.loc[m, 'barea'].notna().mean(),
                 'estimatedArea': df.loc[m, 'earea'].notna().mean()}).round(3).to_string())
print('\nSpearman with habitableArea (rows where both are known):')
print(pd.Series({c: df[['area', c]].dropna().corr('spearman').iloc[0, 1] for c in ['bed_n', 'barea', 'earea']}).round(2).to_string())

# ---------- figure 1: the variables themselves
fig, ax = plt.subplots(2, 3, figsize=(21, 11))
for axis, (c, mx) in zip([ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 0]], LC.items()):
    pd.crosstab(df['L_' + c], df['typ']).reindex(order(df['L_' + c])).plot.bar(ax=axis, logy=True, rot=0, title=f'{c} (counts, log scale)')
for t in ['APARTMENT', 'HOUSE']:
    ax[1, 1].hist(df.loc[df['typ'] == t, 'area'].dropna().clip(upper=500), bins=50, alpha=0.5, label=t)
ax[1, 1].set_title('habitableArea (clipped at 500 m²)'); ax[1, 1].legend()
cols = ['numberOfBedrooms', 'numberOfBathrooms', 'numberOfToilets', 'numberOfFloors', 'habitableArea', 'buildingArea', 'estimatedArea', 'terraceArea']
pd.DataFrame({'% missing': df[cols].isna().mean() * 100,
              '% zero or negative': pd.Series({c: (num(c) <= 0).mean() * 100 for c in cols})}).plot.bar(ax=ax[1, 2], rot=60, title='missing and zero/negative values')
plt.tight_layout(); plt.show()

# ---------- figure 2: is a 0 real or "not filled in"?
fig2, ax2 = plt.subplots(2, 3, figsize=(21, 11))
ax2[0, 0].boxplot([df.loc[df['L_numberOfBathrooms'] == k, 'area'].dropna() for k in OB], showfliers=False)
ax2[0, 0].set_xticklabels(OB); ax2[0, 0].set_title('habitableArea by number of bathrooms')
new = df['buildingCondition'].astype(object).isin(['NEWBUILD', 'ISNEWBUILD']) | df['isNewBuild'].eq(True).fillna(False).astype(bool)
new.groupby(df['L_numberOfBathrooms']).mean().reindex(OB).plot.bar(ax=ax2[0, 1], rot=0, title='share new builds by number of bathrooms')
(df['typ'] == 'HOUSE').groupby(df['L_numberOfBathrooms']).mean().reindex(OB).plot.bar(ax=ax2[0, 2], rot=0, title='share houses by number of bathrooms')
for t in ['APARTMENT', 'HOUSE']:
    df[df['typ'] == t].groupby('L_numberOfBedrooms')['area'].median().reindex(OBD).plot(ax=ax2[1, 0], marker='o', label=t)
ax2[1, 0].set_title('median habitableArea by number of bedrooms'); ax2[1, 0].legend()
h = df[(df['typ'] == 'HOUSE')].dropna(subset=['area', 'barea']); h = h.sample(min(5000, len(h)), random_state=0)
ax2[1, 1].scatter(h['area'], h['barea'], s=4, alpha=0.3); ax2[1, 1].set_xscale('log'); ax2[1, 1].set_yscale('log')
ax2[1, 1].set_title('houses: habitableArea vs buildingArea'); ax2[1, 1].set_xlabel('habitableArea'); ax2[1, 1].set_ylabel('buildingArea')
e = df.dropna(subset=['area', 'earea']); e = e.sample(min(5000, len(e)), random_state=0)
ax2[1, 2].scatter(e['area'], e['earea'], s=4, alpha=0.3); ax2[1, 2].set_xscale('log'); ax2[1, 2].set_yscale('log')
ax2[1, 2].set_title('habitableArea vs estimatedArea'); ax2[1, 2].set_xlabel('habitableArea'); ax2[1, 2].set_ylabel('estimatedArea')
plt.tight_layout(); plt.show()

q = imputed_gla[imputed_gla['numberOfBedrooms'].isnull()]
print('missing bedrooms:', len(q))
print(q['secondaryHousingType'].astype(object).value_counts().to_string())
print(q['secondaryHousingType'].astype(object).value_counts(normalize=True).round(3).to_string())

t = imputed_gla.groupby(imputed_gla['secondaryHousingType'].astype(object))['numberOfBedrooms'].agg(n='size', missing=lambda s: s.isna().sum())
t['share_missing'] = (t['missing'] / t['n']).round(3)
print(t.sort_values('share_missing', ascending=False).to_string())

t = imputed_gla.groupby(imputed_gla['secondaryHousingType'].astype(object))['numberOfToilets'].agg(n='size', missing=lambda s: s.isna().sum(), zero=lambda s: (s == 0).sum())
t['share_missing'] = (t['missing'] / t['n']).round(3)
t['share_zero'] = (t['zero'] / t['n']).round(3)
print(t.sort_values('share_missing', ascending=False).to_string())

g = imputed_gla['secondaryHousingType'].astype(object)
t = imputed_gla.groupby(g)['numberOfBathrooms'].agg(n='size', missing=lambda s: s.isna().sum(), zero=lambda s: (s == 0).sum())
t['share_missing'] = (t['missing'] / t['n']).round(3)
t['share_zero'] = (t['zero'] / t['n']).round(3)
print(t.sort_values('share_zero', ascending=False).to_string())

s = imputed_gla[g == 'APT_SMALL']
print(s.groupby(s['numberOfBathrooms'].fillna(-1))['habitableArea'].agg(n='size', median='median').round(0).to_string())

# APT_SMALL with missing bedrooms → set to 0. It's a real value. A model that sees 0 bedrooms learns "studio", and imputing them would turn studios into 1-bedroom homes.
# 
# All other missing bedrooms → impute from housing type, secondary group and habitableArea. That is about 13,700 homes (6,737 of them standard apartments).


# APT_SMALL: 49.5% missing. Every other group is at 1.5–3.8%. This group is studios and rooms, which have no bedroom, so the field is probably left empty.
# OTHER: 16.1% missing. This is a mixed group.
# Everything else: 1.5–3.8% missing. Looks like ordinary missing data.


for d in (imputed_gla, test_gla):
    small = d['secondaryHousingType'].astype(object) == 'APT_SMALL'

    # bedrooms: APT_SMALL missing -> real 0 | all other groups: 0, -1 or missing -> missing
    d.loc[small & d['numberOfBedrooms'].isna(), 'numberOfBedrooms'] = 0
    d.loc[~small & (d['numberOfBedrooms'] <= 0), 'numberOfBedrooms'] = np.nan

    # toilets and bathrooms: 0 or -1 -> missing, in every group
    for c in ['numberOfToilets', 'numberOfBathrooms']:
        d.loc[d[c] <= 0, c] = np.nan

for name, d in [('train', imputed_gla), ('test', test_gla)]:
    print(name, 'missing:', d[['numberOfToilets', 'numberOfBathrooms', 'numberOfBedrooms']].isna().mean().round(3).to_dict(),
          '| zero bedrooms:', int((d['numberOfBedrooms'] == 0).sum()))

# We will not use numberOfToilets in the real dataset although we will use it later for imputing the avg bedrooms and avg bathrooms. 


# -> clearly see taking mScore linear is better


# ---
# 


# ## features
# 


#DELETE hasGarden and HasSwimmingPool
imputed_gla = imputed_gla.drop(columns=['hasSwimmingPool','hasGarden'],axis=1)
test_gla = test_gla.drop(columns=['hasSwimmingPool','hasGarden'],axis=1)

# # 7. Imputing the missing values (elastic net only)
# 


import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

RUN_HIDE_CHECK = True            # False = skip the hidden-values check (saves a few minutes)
M_CHAINS, N_ITER = 3, 5


YEARS = ['<1980', '1980-1999', '2000-2011', '2012+']

# ================================================================= 1. MICE with predictive mean matching
@dataclass
class Target:
    col: str
    kind: str                       # 'ordinal' (PMM on level order), 'nominal' (draw from predicted probabilities), 'numeric' (PMM)
    levels: Optional[list] = None


@dataclass
class Rule:
    """Where `when(d)` is True, the MISSING value of `target` must be one of `allow`, at most / at least the level
    returned by `at_most(d)` / `at_least(d)`. Observed values are never changed."""
    target: str
    when: Callable
    allow: Optional[list] = None
    at_most: Optional[Callable] = None
    at_least: Optional[Callable] = None
    name: str = ''


def _num(s):
    if pd.api.types.is_bool_dtype(s) or str(s.dtype) == 'boolean':
        return s.astype('Float64').to_numpy(dtype=float, na_value=np.nan)
    if s.dtype == object:
        try:
            return s.astype(float).to_numpy()
        except (TypeError, ValueError):
            pass
    return pd.to_numeric(s, errors='coerce').to_numpy(dtype=float, na_value=np.nan)


class MicePMM:
    def __init__(self, targets, predictors, rules=(), categorical=(), m=5, n_iter=5, k=5,
                 max_fit_rows=100_000, max_levels=25, seed=0, verbose=True):
        self.targets, self.predictors, self.rules = list(targets), list(predictors), list(rules)
        self.categorical, self.m, self.n_iter, self.k = set(categorical), m, n_iter, k
        self.max_fit_rows, self.max_levels, self.verbose = max_fit_rows, max_levels, verbose
        self.rng = np.random.default_rng(seed)
        self.conflicts_ = {r.name or f'rule{i}': 0 for i, r in enumerate(self.rules)}
        self._counting = False

    def _log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def _setup(self, d):
        self.levels, self.t_mu, self.t_sd = {}, {}, {}
        for tg in self.targets:
            if tg.kind in ('ordinal', 'nominal'):
                self.levels[tg.col] = list(tg.levels) if tg.levels is not None else sorted(d[tg.col].dropna().unique())
                v = self._codes(d, tg)
            else:
                v = _num(d[tg.col])
            self.t_mu[tg.col], self.t_sd[tg.col] = np.nanmean(v), (np.nanstd(v) or 1.0)
        self.num_cols, self.cat_levels, self.stats, self.ind_cols = [], {}, {}, []
        for c in self.predictors:
            col = d[c]
            if c in self.categorical or not (pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col)
                                             or str(col.dtype) == 'boolean'):
                s = col.astype(object).where(col.notna(), 'MISSING')
                top = [l for l in s.value_counts().head(self.max_levels).index.tolist() if l != 'OTHER']
                self.cat_levels[c] = top + ['OTHER']
            else:
                v = _num(col)
                med = np.nanmedian(v) if np.isfinite(v).any() else 0.0
                f = np.where(np.isnan(v), med, v)
                self.num_cols.append(c)
                self.stats[c] = (med, f.mean(), f.std() or 1.0)
                if np.isnan(v).any():
                    self.ind_cols.append(c)

    def _static_X(self, d):
        parts = []
        for c in self.num_cols:
            v = _num(d[c]); med, mu, sd = self.stats[c]
            parts.append(((np.where(np.isnan(v), med, v) - mu) / sd)[:, None])
            if c in self.ind_cols:
                parts.append(np.isnan(v).astype(float)[:, None])
        for c, lv in self.cat_levels.items():
            s = d[c].astype(object).where(d[c].notna(), 'MISSING')
            s = s.where(s.isin(lv), 'OTHER')
            parts.append(pd.get_dummies(pd.Categorical(s, categories=lv), dtype=float).to_numpy()[:, 1:])
        return np.hstack(parts).astype(np.float32) if parts else np.zeros((len(d), 0), np.float32)

    def _codes(self, d, tg):
        if tg.kind == 'numeric':
            return _num(d[tg.col])
        idx = {l: i for i, l in enumerate(self.levels[tg.col])}
        return d[tg.col].astype(object).map(idx).to_numpy(dtype=float, na_value=np.nan)

    def _labels(self, codes, tg):
        if tg.kind == 'numeric':
            return codes
        out = np.full(len(codes), np.nan, dtype=object)
        ok = ~np.isnan(codes)
        out[ok] = np.array(self.levels[tg.col], dtype=object)[codes[ok].astype(int)]
        return out

    def _Xt(self, state, exclude):
        parts = []
        for tg in self.targets:
            if tg.col == exclude:
                continue
            x = state[tg.col]
            if tg.kind == 'nominal':
                K = len(self.levels[tg.col])
                parts.append((x[:, None] == np.arange(1, K)[None, :]).astype(np.float32))
            else:
                parts.append(((x - self.t_mu[tg.col]) / self.t_sd[tg.col])[:, None].astype(np.float32))
        return parts

    def _w(self, d, state, idx):
        w = d.iloc[idx].copy()
        for tg in self.targets:
            w[tg.col] = self._labels(state[tg.col][idx], tg)
        return w

    def _allowed(self, tg, w):
        lv = self.levels[tg.col]; K = len(lv); n = len(w)
        pos = {l: i for i, l in enumerate(lv)}
        A = np.ones((n, K), bool)
        for i, r in enumerate(self.rules):
            if r.target != tg.col:
                continue
            m = pd.Series(np.asarray(r.when(w), dtype=object), index=w.index).fillna(False).to_numpy(dtype=bool)
            if not m.any():
                continue
            R = np.ones((n, K), bool)
            if r.allow is not None:
                R[:] = np.isin(lv, r.allow)[None, :]
            if r.at_most is not None:
                c = pd.Series(np.asarray(r.at_most(w), dtype=object)).map(pos).to_numpy(dtype=float, na_value=np.nan)
                R &= np.arange(K)[None, :] <= np.where(np.isnan(c), K - 1, c)[:, None]
            if r.at_least is not None:
                c = pd.Series(np.asarray(r.at_least(w), dtype=object)).map(pos).to_numpy(dtype=float, na_value=np.nan)
                R &= np.arange(K)[None, :] >= np.where(np.isnan(c), 0, c)[:, None]
            cand = A & (R | ~m[:, None])
            ok = cand.any(1)
            if self._counting:
                self.conflicts_[r.name or f'rule{i}'] += int((m & ~ok).sum())
            A = np.where(ok[:, None], cand, A)
        return A

    def _pmm(self, mu, d_yhat, d_val, allowed=None):
        n = len(mu); out = np.empty(n)
        if allowed is None:
            groups = [(np.arange(n), None)]
        else:
            pats, inv = np.unique(allowed, axis=0, return_inverse=True)
            inv = np.asarray(inv).ravel()
            groups = [(np.flatnonzero(inv == g), pats[g]) for g in range(len(pats))]
            d_int = d_val.astype(int)
        for idx, pat in groups:
            if pat is None:
                ys, vs = d_yhat, d_val
            elif pat.sum() == 1:
                out[idx] = np.flatnonzero(pat)[0]; continue
            else:
                keep = pat[d_int]
                ys, vs = d_yhat[keep], d_val[keep]
                if len(ys) == 0:
                    out[idx] = self.rng.choice(np.flatnonzero(pat), len(idx)); continue
            k = min(self.k, len(ys))
            lo = np.clip(np.searchsorted(ys, mu[idx]) - k // 2, 0, len(ys) - k)
            out[idx] = vs[lo + self.rng.integers(0, k, len(idx))]
        return out

    def _draw_nominal(self, P, allowed):
        if allowed is not None:
            P = P * allowed
            dead = P.sum(1) == 0
            P[dead] = allowed[dead]
        P = P / P.sum(1, keepdims=True)
        return np.minimum((self.rng.random(len(P))[:, None] > P.cumsum(1)).sum(1), P.shape[1] - 1).astype(float)

    def _fit_target(self, tg, Z, y, obs):
        fit = self.rng.choice(obs, self.max_fit_rows, replace=False) if len(obs) > self.max_fit_rows else obs
        boot = self.rng.choice(fit, len(fit), replace=True)
        if tg.kind == 'nominal':
            yb = y[boot].astype(int)
            if len(np.unique(yb)) < 2:
                return dict(const=int(yb[0]))
            return dict(model=LogisticRegression(max_iter=200).fit(Z[boot], yb))
        hat = LinearRegression().fit(Z[fit], y[fit])
        star = LinearRegression().fit(Z[boot], y[boot])
        yhat = hat.predict(Z[fit]); o = np.argsort(yhat, kind='stable')
        return dict(coef=star.coef_.astype(float), intercept=float(star.intercept_), d_yhat=yhat[o], d_val=y[fit][o])

    def _apply_target(self, tg, info, Z, d, state, mis_idx):
        allowed = None
        if tg.kind != 'numeric':
            allowed = self._allowed(tg, self._w(d, state, mis_idx))
        if tg.kind == 'nominal':
            K = len(self.levels[tg.col])
            if 'const' in info:
                P = np.zeros((len(mis_idx), K)); P[:, info['const']] = 1
            else:
                P = np.zeros((len(mis_idx), K)); P[:, info['model'].classes_.astype(int)] = info['model'].predict_proba(Z[mis_idx])
            return self._draw_nominal(P, allowed)
        mu = Z[mis_idx].astype(float) @ info['coef'] + info['intercept']
        return self._pmm(mu, info['d_yhat'], info['d_val'], allowed)

    def _check_levels(self, d, tg, codes, strict):
        if tg.kind == 'numeric':
            return
        bad = int((d[tg.col].notna().to_numpy() & np.isnan(codes)).sum())
        if bad:
            msg = (f"{bad:,} values in '{tg.col}' are not in the levels {self.levels[tg.col]} "
                   f"(first ones: {d[tg.col][d[tg.col].notna() & np.isnan(codes)].unique()[:5].tolist()}).")
            if strict:
                raise ValueError(msg)
            print('WARNING:', msg, '-> treated as missing and imputed')

    def _prep(self, d, strict=True):
        Xs = self._static_X(d)
        codes = {tg.col: self._codes(d, tg) for tg in self.targets}
        for tg in self.targets:
            self._check_levels(d, tg, codes[tg.col], strict)
        mis = {c: np.isnan(v) for c, v in codes.items()}
        return Xs, codes, mis

    def _init_state(self, codes, mis):
        st = {}
        for c, v in codes.items():
            x = v.copy()
            if mis[c].any():
                x[mis[c]] = self.rng.choice(self.marginal_[c], mis[c].sum())
            st[c] = x
        return st

    def _frame(self, d, state, mis, flags=True):
        out = d.copy()
        for tg in self.targets:
            out[tg.col] = self._labels(state[tg.col], tg)
            if flags:
                out[tg.col + '_imputed'] = mis[tg.col]
        return out

    def fit_transform(self, train):
        t0 = time.time()
        self._setup(train)
        Xs, codes, mis = self._prep(train)
        self.marginal_ = {c: v[~mis[c]] if len(v[~mis[c]]) < 50_000 else self.rng.choice(v[~mis[c]], 50_000)
                          for c, v in codes.items()}
        self.chains_, frames = [], []
        for ch in range(self.m):
            state = self._init_state(codes, mis)
            store = {}
            for it in range(self.n_iter):
                self._counting = it == self.n_iter - 1
                for tg in self.targets:
                    mi = np.flatnonzero(mis[tg.col])
                    if len(mi) == 0:
                        continue
                    Z = np.hstack([Xs] + self._Xt(state, tg.col))
                    obs = np.flatnonzero(~mis[tg.col])
                    info = self._fit_target(tg, Z, codes[tg.col], obs)
                    state[tg.col][mi] = self._apply_target(tg, info, Z, train, state, mi)
                    store[tg.col] = info
            self.chains_.append(store)
            frames.append(self._frame(train, state, mis))
            self._log(f'chain {ch + 1}/{self.m} done ({time.time() - t0:.0f}s)')
        self._counting = False
        return frames

    def transform(self, new, n_iter=None):
        Xs, codes, mis = self._prep(new, strict=False)
        frames = []
        for store in self.chains_:
            state = self._init_state(codes, mis)
            for it in range(n_iter or self.n_iter):
                self._counting = it == (n_iter or self.n_iter) - 1
                for tg in self.targets:
                    mi = np.flatnonzero(mis[tg.col])
                    if len(mi) == 0 or tg.col not in store:
                        continue
                    Z = np.hstack([Xs] + self._Xt(state, tg.col))
                    state[tg.col][mi] = self._apply_target(tg, store[tg.col], Z, new, state, mi)
            frames.append(self._frame(new, state, mis))
        self._counting = False
        return frames

    def pool(self, frames):
        """one dataset from the m completed ones: majority vote per cell (mean for numeric targets)"""
        out = frames[0].copy()
        for tg in self.targets:
            if tg.kind == 'numeric':
                out[tg.col] = np.mean([f[tg.col].to_numpy(dtype=float) for f in frames], axis=0)
                continue
            idx = {l: i for i, l in enumerate(self.levels[tg.col])}
            M = np.column_stack([f[tg.col].map(idx).to_numpy(dtype=float, na_value=np.nan) for f in frames])
            K = len(idx)
            counts = np.stack([(M == k).sum(1) for k in range(K)], axis=1)
            out[tg.col] = self._labels(counts.argmax(1).astype(float), tg)
        return out

    def check_rules(self, d):
        """how often do OBSERVED values already break each rule?"""
        if not getattr(self, 'chains_', None):
            self._setup(d)
        for tg in self.targets:
            self._check_levels(d, tg, self._codes(d, tg), strict=True)
        rows = []
        for i, r in enumerate(self.rules):
            tg = next(t for t in self.targets if t.col == r.target)
            codes = self._codes(d, tg)
            known = ~np.isnan(codes)
            saved = self.rules; self.rules = [r]
            A = self._allowed(tg, d.copy())
            self.rules = saved
            m = pd.Series(np.asarray(r.when(d), dtype=object), index=d.index).fillna(False).to_numpy(dtype=bool) & known
            ok = A[np.arange(len(d))[m], codes[m].astype(int)]
            rows.append({'rule': r.name or f'rule{i}', 'rows where rule applies': int(m.sum()),
                         'observed values that break it': int((~ok).sum()),
                         '% breaking': round(100 * (~ok).mean(), 2) if m.any() else np.nan})
        return pd.DataFrame(rows)


# ================================================================= 2. energy = median of the most specific group
class MiceGM(MicePMM):
    """buildYear (ordinal PMM), buildingCondition (nominal), energyConsumption = median of the most specific group
    (condition x type x year x heating -> condition x type x year -> condition x type -> year x type -> type)
    that has >= min_group known homes. No *_imputed columns."""
    TIERS = [['cond', 'type', 'year', 'heat'], ['cond', 'type', 'year'], ['cond', 'type'], ['year', 'type'], ['type']]

    def __init__(self, *a, energy='energyConsumption', cond='buildingCondition', year='buildYear',
                 type_col='housingType', heat_col='heatingType', min_group=50, **k):
        super().__init__(*a, **k)
        self.energy, self.cond, self.year, self.type_col, self.heat_col, self.min_group = energy, cond, year, type_col, heat_col, min_group

    def _frame(self, d, state, mis, flags=True):
        return super()._frame(d, state, mis, False)

    def _keys(self, d, state, idx):
        out = pd.DataFrame({'type': d[self.type_col].astype(str).to_numpy()[idx],
                            'heat': d[self.heat_col].astype(str).to_numpy()[idx]})
        for name, col in (('cond', self.cond), ('year', self.year)):
            lv = np.array(self.levels[col], dtype=object)
            out[name] = lv[state[col][idx].astype(int)]
        return out

    def _fit_target(self, tg, Z, y, obs):
        if tg.col == self.energy:
            return dict(obs=obs)
        return super()._fit_target(tg, Z, y, obs)

    def _apply_target(self, tg, info, Z, d, state, mis_idx):
        if tg.col != self.energy:
            return super()._apply_target(tg, info, Z, d, state, mis_idx)
        if 'tables' not in info:
            obs = info.pop('obs')
            k = self._keys(d, state, obs); k['v'] = state[tg.col][obs]
            info['tables'] = []
            for cols in self.TIERS:
                g = k.groupby(cols)['v'].agg(['median', 'size'])
                info['tables'].append((cols, g.loc[g['size'] >= self.min_group, 'median']))
            info['global'] = float(np.median(k['v']))
        k = self._keys(d, state, mis_idx)
        out = np.full(len(mis_idx), np.nan)
        for cols, tab in info['tables']:
            todo = np.isnan(out)
            if not todo.any():
                break
            idx = pd.MultiIndex.from_frame(k.loc[todo, cols]) if len(cols) > 1 else pd.Index(k.loc[todo, cols[0]])
            out[todo] = tab.reindex(idx).to_numpy()
        return np.where(np.isnan(out), info['global'], out)


# ================================================================= 3. rules, targets, predictors
def bucket(s):
    return pd.cut(pd.to_numeric(s, errors='coerce'), [0, 1980, 2000, 2012, 3000], right=False, labels=YEARS).astype(object)

COND_LEVELS = sorted(imputed_gla['buildingCondition'].dropna().astype(str).unique())
print('condition levels:', COND_LEVELS)
NOT_NEW = [c for c in COND_LEVELS if c != 'NEWBUILD']

RULES = [
    Rule('buildYear', when=lambda d: d['isNewBuild'] == True, allow=['2012+'], name='isNewBuild -> year 2012+'),
    Rule('buildYear', when=lambda d: d['buildingCondition'] == 'NEWBUILD', allow=['2012+'], name='NEWBUILD -> year 2012+'),
    Rule('buildYear', when=lambda d: d['buildingCondition'].isin(['TO_RENOVATE', 'TO_REFURBISH']),
         allow=['<1980', '1980-1999'], name='TO_RENOVATE/REFURBISH -> year <2000'),
    Rule('buildYear', when=lambda d: d['buildingCondition'] == 'TO_REBUILD',
         allow=['<1980', '1980-1999', '2000-2011'], name='TO_REBUILD -> year <2012'),
    Rule('buildYear', when=lambda d: d['renovationYear'].notna(), at_most=lambda d: bucket(d['renovationYear']),
         name='renovation -> build year not later'),
    Rule('buildingCondition', when=lambda d: d['renovationYear'].notna(), allow=NOT_NEW, name='renovated -> not NEWBUILD'),
]

TARGETS = [Target('buildYear', 'ordinal', YEARS),
           Target('buildingCondition', 'nominal', COND_LEVELS),
           Target('energyConsumption', 'numeric')]
WANT = ['housingType', 'hasSolarPanels', 'heatingType', 'renovationYear', 'isNewBuild',
        'habitableArea', 'locality', 'hasDoubleGlass', 'detachment', 'numberOfBedrooms', 'hasGarden']
PREDICTORS = [c for c in WANT if c in imputed_gla.columns and c in test_gla.columns]
print('predictors:', PREDICTORS)

def build(m=M_CHAINS, n_iter=N_ITER, seed=0):
    return MiceGM(TARGETS, PREDICTORS, rules=RULES, categorical=['housingType', 'heatingType', 'locality'],
                  m=m, n_iter=n_iter, max_fit_rows=60_000, seed=seed)

# ================================================================= 4. checks
print(build().check_rules(imputed_gla).to_string(index=False))

def hide_check(train, frac=0.1, seed=0):
    """hide 10% of the known values of each variable, refill, compare with simple baselines"""
    rng, d, hidden = np.random.default_rng(seed), train.copy(), {}
    for col in ['buildYear', 'buildingCondition', 'energyConsumption']:
        pos = np.flatnonzero(d[col].notna().to_numpy())
        h = rng.choice(pos, int(frac * len(pos)), replace=False)
        hidden[col] = (h, d[col].iloc[h].copy())
        d.iloc[h, d.columns.get_loc(col)] = np.nan
    imp = build(m=1, n_iter=4)
    out = imp.pool(imp.fit_transform(d))
    for col in ['buildYear', 'buildingCondition']:
        h, truth = hidden[col]
        acc = (out[col].iloc[h].astype(str).to_numpy() == truth.astype(str).to_numpy()).mean()
        base = d[col].dropna().astype(str).value_counts(normalize=True).iloc[0]
        print(f'{col}: accuracy {acc:.3f} (always the most common label: {base:.3f})')
    h, truth = hidden['energyConsumption']
    t = pd.to_numeric(truth).to_numpy()
    mae = np.abs(pd.to_numeric(out['energyConsumption'].iloc[h]).to_numpy() - t).mean()
    med = pd.to_numeric(d['energyConsumption']).groupby(d['housingType']).transform('median').iloc[h].to_numpy()
    print(f'energyConsumption: MAE {mae:.1f} (housingType median: {np.nanmean(np.abs(med - t)):.1f})')

if RUN_HIDE_CHECK:
    hide_check(imputed_gla)

# ================================================================= 5. the real imputation (fit on train, apply to test)
imp = build()
imputed_tri = imp.pool(imp.fit_transform(imputed_gla))
test_tri = imp.pool(imp.transform(test_gla))

cols = ['buildYear', 'buildingCondition', 'energyConsumption']
for n, d in [('train', imputed_tri), ('test', test_tri)]:
    print(f'\n{n}: missing', d[cols].isna().sum().to_dict(), '| flag columns:', [c for c in d.columns if c.endswith('_imputed')])
    print('  isNewBuild but year not 2012+:', int(((d['isNewBuild'] == True) & (d['buildYear'] != '2012+')).sum()),
          '| NEWBUILD but year not 2012+:', int(((d['buildingCondition'] == 'NEWBUILD') & (d['buildYear'] != '2012+')).sum()),
          '| renovated but NEWBUILD:', int((d['renovationYear'].notna() & (d['buildingCondition'] == 'NEWBUILD')).sum()))
print('\nrule conflicts:', imp.conflicts_)
print('energy median before -> after (train):',
      round(pd.to_numeric(imputed_gla['energyConsumption']).median(), 1), '->', round(imputed_tri['energyConsumption'].median(), 1))

for n, d in [('train', imputed_tri), ('test', test_tri)]:
    print(n, 'zeros or -1:', {c: int((d[c] <= 0).sum()) for c in ['numberOfToilets', 'numberOfBathrooms']},
          '| bedrooms 0 outside APT_SMALL:', int(((d['numberOfBedrooms'] == 0) & (d['secondaryHousingType'].astype(object) != 'APT_SMALL')).sum()))

 #================================================================= 6. imputation 2: habitableArea, numberOfBedrooms, numberOfBathrooms
COUNTS = ['numberOfBedrooms', 'numberOfBathrooms']
TARGETS2 = [Target('habitableArea', 'numeric'), Target('numberOfBedrooms', 'numeric'), Target('numberOfBathrooms', 'numeric')]
T_COLS = [t.col for t in TARGETS2]

SIZE = ["habitableArea", "buildingArea", "terraceArea", "estimatedArea", "estimatedGardenArea",
        "numberOfBedrooms", "numberOfBathrooms", "numberOfToilets", "numberOfFloors", "floor"]
CATS = ['housingType', 'secondaryHousingType']
PRED2 = [c for c in SIZE if c not in T_COLS] + CATS             # the targets are NOT listed: they enter through _Xt

class MiceLay(MicePMM):
    def _frame(self, d, state, mis, flags=True):
        return super()._frame(d, state, mis, False)             # no *_imputed columns
    def pool(self, frames):
        out = super().pool(frames)                              # numeric targets = mean of the chains
        for c in COUNTS:
            out[c] = out[c].round().astype('Int64')             # back to whole numbers
        return out

imp2 = MiceLay(TARGETS2, PRED2, categorical=CATS, m=M_CHAINS, n_iter=N_ITER, max_fit_rows=60_000, seed=0)
imputed_lay = imp2.pool(imp2.fit_transform(imputed_tri))        # fit on train only
test_lay = imp2.pool(imp2.transform(test_tri))                  # test only transformed

for n, before, after in [('train', imputed_tri, imputed_lay), ('test', test_tri, test_lay)]:
    print(n, 'missing before:', before[T_COLS].isna().sum().to_dict(), '| after:', after[T_COLS].isna().sum().to_dict(),
          '| flag columns:', [c for c in after.columns if c.endswith('_imputed')])
print(imputed_lay[T_COLS].astype(float).describe().round(1).to_string())

S = 'secondaryHousingType'
BINS = [0, 40, 60, 80, 100, 130, 170, 250, 1e9]
ORDER = ['habitableArea', 'numberOfBedrooms', 'numberOfBathrooms']
COUNTS = ['numberOfBedrooms', 'numberOfBathrooms']
MIN_GROUP = 30
TIERS = {'habitableArea':     [[S, 'numberOfBedrooms', 'numberOfBathrooms'], [S, 'numberOfBedrooms'], [S]],
         'numberOfBedrooms':  [[S, 'abin', 'numberOfBathrooms'], [S, 'abin'], [S]],
         'numberOfBathrooms': [[S, 'abin', 'numberOfBedrooms'], [S, 'abin'], [S]]}

def fit_tiers(d, col):
    v = pd.to_numeric(d[col]); tabs = []
    for cols in TIERS[col]:
        g = v.groupby([d[c].astype(str) for c in cols]).agg(['median', 'count'])
        tabs.append((cols, g.loc[g['count'] >= MIN_GROUP, 'median']))
    return tabs, float(v.median())

def apply_tiers(d, tabs, glob):
    out = np.full(len(d), np.nan)
    for cols, tab in tabs:
        todo = np.isnan(out)
        if not todo.any():
            break
        parts = [d[c].astype(str).to_numpy()[todo] for c in cols]
        idx = pd.MultiIndex.from_arrays(parts) if len(parts) > 1 else pd.Index(parts[0])
        out[todo] = tab.reindex(idx).to_numpy()
    return np.where(np.isnan(out), glob, out)

def fill(d, col, tabs, glob):
    miss = d[col].isna().to_numpy()
    if col in COUNTS:
        d[col] = pd.to_numeric(d[col]).astype(float)
    p = apply_tiers(d, tabs, glob)
    if col in COUNTS:
        p = np.round(p)
    d.loc[miss, col] = p[miss]                                    # observed values are never changed

imputed_lay, test_lay = imputed_tri.copy(), test_tri.copy()
for col in ORDER:
    for d in (imputed_lay, test_lay):
        d['abin'] = pd.cut(pd.to_numeric(d['habitableArea']), BINS).astype(str)   # band of the area filled so far
    tabs, glob = fit_tiers(imputed_lay, col)                      # fit on train only
    fill(imputed_lay, col, tabs, glob)
    fill(test_lay, col, tabs, glob)                               # test only receives the train tables
for d in (imputed_lay, test_lay):
    d.drop(columns='abin', inplace=True)
    for c in COUNTS:
        d[c] = d[c].round().astype('Int64')

for n, before, after in [('train', imputed_tri, imputed_lay), ('test', test_tri, test_lay)]:
    print(n, 'missing before:', before[ORDER].isna().sum().to_dict(), '| after:', after[ORDER].isna().sum().to_dict())
print(imputed_lay[ORDER].astype(float).describe().round(1).to_string())

print(imputed_lay[COUNTS].dtypes.to_dict(), test_lay[COUNTS].dtypes.to_dict())
print('non-integer:', {c: int((imputed_lay[c].astype(float) % 1 != 0).sum()) for c in COUNTS},
      '| test:', {c: int((test_lay[c].astype(float) % 1 != 0).sum()) for c in COUNTS})

col_to_delete = ['terraceArea', 'buildingArea', 'estimatedArea','isNewBuild','renovationYear',"certificateDate", "eLevel", "kLevel",
          "hasCentralHeating", "hasSolarBoiler", "hasSingleGlass", "hasDoubleGlass",'numberOfToilets', 'numberOfFloors', 'floor', 'distanceToNearestCenter',
       'busStopDistance','hasSingleGlass', 'hasDoubleGlass', 'hasSolarPanels',
       'hasCentralHeating', 'hasSolarBoiler', 'marker' ]

imputed_lay = imputed_lay.drop(columns=col_to_delete,axis=1)
test_lay= test_lay.drop(columns=col_to_delete,axis=1)

imputed_gla = imputed_gla.drop(columns=col_to_delete,axis=1)
test_gla = test_gla.drop(columns=col_to_delete,axis=1)

col_to_delete = ['timeOnTheMarket']
imputed_lay = imputed_lay.drop(columns=col_to_delete,axis=1)
test_lay= test_lay.drop(columns=col_to_delete,axis=1)

imputed_gla = imputed_gla.drop(columns=col_to_delete,axis=1)
test_gla = test_gla.drop(columns=col_to_delete,axis=1)

# # 8. split imputed data (real training data and imputed data)


training_years = [2023, 2024, 2025]
test_year = 2026

is_train = imputed_lay["lastListing_year"].isin(training_years)
is_test = test_lay["lastListing_year"] == test_year
train_data = imputed_lay[is_train].copy()
test_data = test_lay[is_test].copy()

print("\n" + "=" * 70)
print("TRAINING AND TEST DATA")
print("=" * 70)
print(f"Training data (last listing in 2023-2025): {train_data.shape[0]} observations")
print(f"Test data (last listing in 2026):          {test_data.shape[0]} observations")
print(f"Not used (last listing before 2023):       {(~is_train & ~is_test).sum()} observations")



# import gc, re
# 
# target = "ln(price)"
# # backup on disk, and the building-level columns kept for the CV folds later
# train_data.to_pickle('train_data.pkl'); test_data.to_pickle('test_data.pkl')
# 
# # delete everything big that we no longer need
# keep = {'train_data', 'test_data'}
# for name, obj in list(globals().items()):
#     if name in keep or name.startswith('__'): continue
#     if isinstance(obj, (pd.DataFrame, pd.Series, np.ndarray)) or re.fullmatch(r'_\d+', name):
#         del globals()[name]
# try: Out.clear()                                               # notebook output cache also holds references
# except NameError: pass
# gc.collect()
# 
# try:
#     import psutil, os; print(f'memory in use: {psutil.Process(os.getpid()).memory_info().rss / 1e9:.1f} GB')
# except ImportError: pass
# print('kept:', sorted(k for k in keep if k in globals()))


from sklearn.impute import SimpleImputer

target = "ln(price)"
GARDEN_APT_ZERO = True      # apartments without garden area -> 0 (houses keep the median); set False for plain median

# --- copies for the elastic net, starting again from train_data / test_data ---
training_data_en, test_data_en = train_data.copy(), test_data.copy()

category_definitions = {
    "numberOfBedrooms":  {"bins": [-np.inf, 1, 2, 3, np.inf], "labels": ["1", "2", "3", "3+"]},
    "numberOfBathrooms": {"bins": [-np.inf, 1, 2, np.inf],    "labels": ["1", "2", "2+"]},
}
for df in [training_data_en, test_data_en]:
    for var, definition in category_definitions.items():
        if pd.api.types.is_numeric_dtype(df[var]):                         # only cut columns that are still numbers
            df[var] = pd.cut(df[var].astype(float), bins=definition["bins"], labels=definition["labels"]).astype(str)

numeric_vars = [var for var in training_data_en.select_dtypes(include="number").columns
                if var != target]
categorical_vars = [var for var in training_data_en.columns
                    if var not in numeric_vars + [target]]

def to_object(df):
    return df.astype(object).where(df.notna(), np.nan)

numeric_imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
categorical_imputer = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")

# Fit on the training data only (this determines the medians and modes) ...
numeric_imputer.fit(training_data_en[numeric_vars].astype(float))
categorical_imputer.fit(to_object(training_data_en[categorical_vars]))

was_missing_train = training_data_en.isna().sum()
was_missing_test = test_data_en.isna().sum()

# ... and transform both the training and the test data
for df in [training_data_en, test_data_en]:
    if GARDEN_APT_ZERO:     # after the fit, so the median still comes from the observed values only
        df.loc[df["housingType"].astype(str).eq("APARTMENT") & df["estimatedGardenArea"].isna(), "estimatedGardenArea"] = 0
    imputed_numeric = numeric_imputer.transform(df[numeric_vars].astype(float))
    imputed_categorical = categorical_imputer.transform(to_object(df[categorical_vars]))
    for var in numeric_vars:
        df[var] = imputed_numeric[var].astype("Float64")
    for var in categorical_vars:
        if isinstance(df[var].dtype, pd.CategoricalDtype):
            df[var] = pd.Categorical(imputed_categorical[var],
                                     categories=df[var].cat.categories,
                                     ordered=df[var].cat.ordered)
        else:
            df[var] = imputed_categorical[var].astype(df[var].dtype)

fill_values = pd.concat([
    pd.Series(numeric_imputer.statistics_, index=numeric_vars),
    pd.Series(categorical_imputer.statistics_, index=categorical_vars),
])
overview = pd.DataFrame({
    "imputed (training)": was_missing_train,
    "imputed (test)": was_missing_test,
    "value filled in": fill_values,
}).reindex(training_data_en.columns)  # same order as in the dataset
overview = overview[overview[["imputed (training)", "imputed (test)"]].sum(axis=1) > 0]

print("\n" + "=" * 70)
print("SIMPLE IMPUTER: NUMBER OF IMPUTED VALUES AND VALUE FILLED IN")
print("=" * 70)
print(overview.to_string())

print("\n" + "=" * 70)
print("MISSING VALUES AFTER IMPUTATION")
print("=" * 70)
print(f"Training data: {training_data_en.isna().sum().sum()}")
print(f"Test data:     {test_data_en.isna().sum().sum()}")
print(f"Rows  training: {len(training_data_en)} | test: {len(test_data_en)}   (expected 174,940 / 46,273)")


y_train_en = training_data_en[target].astype(float)
y_test_en = test_data_en[target].astype(float)
X_train_en = training_data_en.drop(columns=[target])
X_test_en = test_data_en.drop(columns=[target])



from sklearn.preprocessing import OneHotEncoder

y_train_en = training_data_en[target].astype(float)
y_test_en = test_data_en[target].astype(float)
X_train_en = training_data_en.drop(columns=[target])
X_test_en = test_data_en.drop(columns=[target])

# Booleans are already "dummies", so we simply convert True/False into 1/0
bool_features = X_train_en.select_dtypes(include="boolean").columns.tolist()
for X in [X_train_en, X_test_en]:
    X[bool_features] = X[bool_features].astype(int)

numeric_features = X_train_en.select_dtypes(include="number").columns.tolist()
numeric_features = [var for var in numeric_features if var not in bool_features]
categorical_features = [var for var in X_train_en.columns
                        if var not in numeric_features + bool_features]

one_hot_encoder = OneHotEncoder(drop="first", handle_unknown="ignore",
                                sparse_output=False).set_output(transform="pandas")
one_hot_encoder.fit(X_train_en[categorical_features].astype(str))

X_train_en = pd.concat([X_train_en[numeric_features + bool_features].astype(float),
                        one_hot_encoder.transform(X_train_en[categorical_features].astype(str))],
                       axis=1)
X_test_en = pd.concat([X_test_en[numeric_features + bool_features].astype(float),
                       one_hot_encoder.transform(X_test_en[categorical_features].astype(str))],
                      axis=1)

print(f"Total number of features: {X_train_en.shape[1]}   (should be about 440)")
print("text columns left:", X_train_en.select_dtypes(exclude="number").columns.tolist())

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

RUN_TEST = False                       # True once, at the very end, for the single test evaluation

LOG = ["habitableArea", "cadastralIncome"]
E_COL, D_COLS = "energyConsumption", ["trainStopDistance", "schoolDistance"]
E_BRU, E_OTHER = [0, 45, 95, 150, 210, 275, 345], [0, 100, 200, 300, 400, 500]   # Brussels / everyone else
D_EDGES = [0, 100, 250, 500, 1000, 1500, 2000]

X_tr, X_te = X_train_en.copy(), X_test_en.copy()                  # X_train_en / X_test_en stay untouched
for X in (X_tr, X_te):
    for c in LOG: X[c] = np.log1p(X[c])

is_brussels = lambda d: d["admin1"].astype(str).str.contains("Région de Bruxelles-Capitale", case=False).to_numpy(float)
b_tr, b_te = is_brussels(training_data_en), is_brussels(test_data_en)

# ---- buckets (energy: own edges in Brussels; distances: same for everyone; lowest bucket = reference) ----
def bins(x, edges, name, idx):
    M = np.eye(len(edges))[np.digitize(x, edges[1:])][:, 1:]
    return pd.DataFrame(M, index=idx, columns=[f"{name}_{i}" for i in range(1, len(edges))])
def bucket_block(X, b):
    e = X[E_COL].to_numpy(float)
    parts = [bins(e, E_OTHER, "energy_other", X.index).mul(1 - b, axis=0), bins(e, E_BRU, "energy_bxl", X.index).mul(b, axis=0)]
    parts += [bins(X[c].to_numpy(float), D_EDGES, c, X.index) for c in D_COLS]
    return pd.concat(parts, axis=1)

# ---- interactions: area x type, Brussels x area, buildYear x type ----
types = sorted(training_data_en["secondaryHousingType"].astype(str).unique())
years = sorted(training_data_en["buildYear"].astype(str).unique())
def dummies(d, col, levels):
    M = pd.get_dummies(pd.Categorical(d[col].astype(str), categories=levels)).astype(float).to_numpy()
    return pd.DataFrame(M, index=d.index, columns=levels)
def inter(X, d, b):
    area = X["habitableArea"].to_numpy(float)
    Dt, Dy = dummies(d, "secondaryHousingType", types), dummies(d, "buildYear", years)
    area_type = Dt.mul(area, axis=0).add_prefix("area*")
    brus_area = pd.DataFrame({"brussels*area": b * area}, index=X.index)
    year_type = pd.concat([(Dy[y] * Dt[t]).rename(f"{y}*{t}") for y in years for t in types], axis=1)
    return area_type, brus_area, year_type

B_tr, B_te = bucket_block(X_tr, b_tr), bucket_block(X_te, b_te)
(A1_tr, A2_tr, A3_tr), (A1_te, A2_te, A3_te) = inter(X_tr, training_data_en, b_tr), inter(X_te, test_data_en, b_te)
for name, tr_, te_ in [("A1", A1_tr, A1_te), ("A2", A2_tr, A2_te)]:           # scale the two area blocks, fitted on train
    s = StandardScaler().fit(tr_); tr_[:] = s.transform(tr_); te_[:] = s.transform(te_)

X_tr = X_tr.drop(columns=[E_COL] + D_COLS); X_te = X_te.drop(columns=[E_COL] + D_COLS)
X_train_final = pd.concat([X_tr, B_tr, A1_tr, A2_tr, A3_tr], axis=1)
X_test_final  = pd.concat([X_te, B_te, A1_te, A2_te, A3_te], axis=1)
const = X_train_final.columns[X_train_final.std() == 0]                         # columns that never vary in train
X_train_final, X_test_final = X_train_final.drop(columns=const), X_test_final.drop(columns=const)
X_test_final = X_test_final[X_train_final.columns]
cols_to_scale = [c for c in numeric_features if c not in [E_COL] + D_COLS]      # for the elastic net later
print("final matrix  train:", X_train_final.shape, "| test:", X_test_final.shape, "| dropped constant columns:", len(const))
print("numeric columns to standardise in the elastic net:", cols_to_scale)

# ---- OLS: CV on train ----
Xa, Xb = X_train_final.to_numpy(np.float32), X_test_final.to_numpy(np.float32)
ya, yb = y_train_en.to_numpy(), y_test_en.to_numpy()
lo, hi = ya.min(), ya.max()
mape_of = lambda p, y: np.abs(np.exp(np.clip(p, lo, hi)) - np.exp(y)) / np.exp(y) * 100
def cv_ols(X, y, seed):
    return np.mean([mape_of(LinearRegression().fit(X[a], y[a]).predict(X[b]), y[b]).mean()
                    for a, b in KFold(5, shuffle=True, random_state=seed).split(X)])
print(f"OLS CV MAPE  seed 1: {cv_ols(Xa, ya, 1):.3f}   seed 2: {cv_ols(Xa, ya, 2):.3f}")

if RUN_TEST:                                                                    # the single test evaluation
    ols = LinearRegression().fit(Xa, ya)
    for name, X, y in [("train", Xa, ya), ("test", Xb, yb)]:
        ape = mape_of(ols.predict(X), y); print(f"{name:6s} MAPE {ape.mean():.3f}   median APE {np.median(ape):.3f}   n = {len(y):,}")

from sklearn.preprocessing import RobustScaler

scale_cols = [c for c in cols_to_scale + list(A1_tr.columns) + list(A2_tr.columns) if c in X_train_final.columns]
robust_scaler = RobustScaler().fit(X_train_final[scale_cols])      # fitted on train only

X_train_s, X_test_s = X_train_final.copy(), X_test_final.copy()
X_train_s[scale_cols] = robust_scaler.transform(X_train_final[scale_cols])
X_test_s[scale_cols]  = robust_scaler.transform(X_test_final[scale_cols])
print('columns scaled:', len(scale_cols), '| train:', X_train_s.shape, '| test:', X_test_s.shape)

import time, warnings
from sklearn.linear_model import enet_path
from sklearn.model_selection import KFold

N_SAMPLE, N_FOLDS = 50_000, 5                          # lower N_SAMPLE if the first l1_ratio takes more than ~100 s
ALPHAS = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5]    # descending = warm start along the path
L1S = [0.1, 0.5, 0.9]

Xall, yall = X_train_s.to_numpy(np.float32), y_train_en.to_numpy()
lo, hi = yall.min(), yall.max()
idx = np.random.RandomState(0).choice(len(yall), N_SAMPLE, replace=False)
Xs_, ys_ = Xall[idx], yall[idx]

oof = {l1: np.zeros((N_SAMPLE, len(ALPHAS))) for l1 in L1S}     # out-of-fold predictions per alpha
nonzero = {}
t0 = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")                              # loose tolerance -> convergence warnings are expected here
    for l1 in L1S:
        for a, b in KFold(N_FOLDS, shuffle=True, random_state=1).split(Xs_):
            xm, ym = Xs_[a].mean(0), ys_[a].mean()
            _, coefs, _ = enet_path(np.asfortranarray(Xs_[a] - xm), ys_[a] - ym, l1_ratio=l1,
                                    alphas=ALPHAS, max_iter=2000, tol=1e-3)
            oof[l1][b] = (Xs_[b] - xm) @ coefs + ym
        nonzero[l1] = (coefs != 0).sum(axis=0)                  # non-zero coefficients (last fold)
        print(f"l1_ratio {l1} done, {time.time() - t0:.0f} s elapsed")

def mape(P, y):                                                 # P: (n, n_alphas) predictions on the log scale
    y = np.exp(y)[:, None]
    return np.mean(np.abs(np.exp(np.clip(P, lo, hi)) - y) / y, axis=0) * 100

table = pd.DataFrame({l1: mape(oof[l1], ys_) for l1 in L1S}, index=[f"{a:.0e}" for a in ALPHAS])
table.columns = [f"l1={l1}" for l1 in L1S]
print("\nCV MAPE (sample, 5-fold):"); print(table.round(3).to_string())
print("\nnon-zero coefficients:", {l1: nonzero[l1].tolist() for l1 in L1S})

# the best pair, and what a shrink factor on the predictions would add (chosen on out-of-fold predictions)
j = np.unravel_index(table.to_numpy().argmin(), table.shape)
best_alpha, best_l1 = ALPHAS[j[0]], L1S[j[1]]
Pbest = oof[best_l1][:, j[0]]
print(f"\nbest: alpha {best_alpha:.0e}, l1_ratio {best_l1}, MAPE {table.iloc[j]:.3f}")
for c in [0.94, 0.96, 0.98, 1.00, 1.02]:
    y_ = np.exp(ys_); p_ = np.exp(np.clip(Pbest, lo, hi)) * c
    print(f"  prediction x {c:.2f}: MAPE {np.mean(np.abs(p_ - y_) / y_) * 100:.3f}")

import time, warnings
from sklearn.linear_model import enet_path, ElasticNet
from sklearn.model_selection import KFold

RUN_TEST = False                                              # True once, at the very end
ALPHAS = [3e-4, 1e-4, 5e-5, 3e-5, 1e-5, 3e-6, 1e-6]           # descending = warm start
L1S = [0.05, 0.1, 0.2, 0.4]

Xall, yall = X_train_s.to_numpy(np.float32), y_train_en.to_numpy()
lo, hi = yall.min(), yall.max()
oof = {l1: np.zeros((len(yall), len(ALPHAS))) for l1 in L1S}
t0 = time.time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for l1 in L1S:
        for a, b in KFold(5, shuffle=True, random_state=1).split(Xall):
            xm, ym = Xall[a].mean(0), yall[a].mean()
            _, coefs, _ = enet_path(np.asfortranarray(Xall[a] - xm), yall[a] - ym, l1_ratio=l1,
                                    alphas=ALPHAS, max_iter=5000, tol=1e-4)
            oof[l1][b] = (Xall[b] - xm) @ coefs + ym
        print(f"l1_ratio {l1} done, {time.time() - t0:.0f} s elapsed")

yl = np.exp(yall)[:, None]
mape = lambda P, c=1.0: np.mean(np.abs(np.exp(np.clip(P, lo, hi)) * c - yl) / yl, axis=0) * 100
table = pd.DataFrame({f"l1={l1}": mape(oof[l1]) for l1 in L1S}, index=[f"{a:.0e}" for a in ALPHAS])
print("\nCV MAPE (full train, 5-fold, no shrink):"); print(table.round(3).to_string())

j = np.unravel_index(table.to_numpy().argmin(), table.shape)
best_alpha, best_l1 = ALPHAS[j[0]], L1S[j[1]]
Pbest = oof[best_l1][:, [j[0]]]
cs = np.arange(0.93, 1.0001, 0.005)
cs_mape = np.array([mape(Pbest, c)[0] for c in cs])
best_c = cs[cs_mape.argmin()]
print(f"\nbest: alpha {best_alpha:.0e}, l1_ratio {best_l1}: {table.iloc[j]:.3f}  ->  with shrink factor {best_c:.3f}: {cs_mape.min():.3f}")

if RUN_TEST:                                                   # the single test evaluation
    m = ElasticNet(alpha=best_alpha, l1_ratio=best_l1, max_iter=20000, tol=1e-6).fit(Xall, yall)
    yt = np.exp(y_test_en.to_numpy())
    for name, c in [("no shrink", 1.0), (f"shrink {best_c:.3f}", best_c)]:
        p = np.exp(np.clip(m.predict(X_test_s.to_numpy(np.float32)), lo, hi)) * c
        ape = np.abs(p - yt) / yt * 100
        print(f"test {name:14s} MAPE {ape.mean():.3f}   median APE {np.median(ape):.3f}")

# Flat plateau: the CV table is flat from alpha 3e-5 down to 1e-6, at 16.451 ± 0.002. Wherever the solver stops on that plateau, the predictions are almost the same.
# Slow convergence: at alpha 1e-5 the penalty is tiny, and the many correlated dummies and interactions make coordinate descent crawl. Slow convergence is a sign of a near-flat problem, not of a big remaining error.
# OLS agreement: OLS, which has no iterations at all, gives 15.653 against 15.643 for the elastic net. A mismatch from non-convergence would show up there as a larger gap.


import warnings
from sklearn.linear_model import ElasticNet, LinearRegression

Xtr, ytr = X_train_s.to_numpy(np.float32), y_train_en.to_numpy()
Xte, yte = X_test_s.to_numpy(np.float32), y_test_en.to_numpy()
lo, hi = ytr.min(), ytr.max()
y_true = np.exp(yte)
print(f"final model: alpha {best_alpha:.0e}, l1_ratio {best_l1}, shrink factor {best_c:.3f}  (all chosen by CV on train)")

def report(name, model, c=1.0):
    p = np.exp(np.clip(model.predict(Xte), lo, hi)) * c
    ape = np.abs(p - y_true) / y_true * 100
    print(f"{name:34s} test MAPE {ape.mean():.3f}   median APE {np.median(ape):.3f}   n = {len(y_true):,}")

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    en = ElasticNet(alpha=best_alpha, l1_ratio=best_l1, max_iter=20000, tol=1e-6).fit(Xtr, ytr)
print("non-zero coefficients:", int((en.coef_ != 0).sum()), "of", Xtr.shape[1], "| iterations:", en.n_iter_)
report("elastic net", en)
report(f"elastic net x {best_c:.3f}  (FINAL)", en, best_c)

ols = LinearRegression().fit(Xtr, ytr)                              # for the report only
report("OLS, for comparison", ols)
report(f"OLS x {best_c:.3f}, for comparison", ols, best_c)

# We found: Brussels admin1 is very important x habitable Area
# Habitable area and cadastralIncome need to be in log$
# habitable area x housingType are important
# 
# garden x type + Brussels x area + buildYr x type  + BrusselsxType      
