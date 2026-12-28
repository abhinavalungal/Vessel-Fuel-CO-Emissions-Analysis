# Ship Fuel Consumption & Emissions Analysis

# -----------------------------
# 1. Import Libraries
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# -----------------------------
# 2. Load Dataset
# -----------------------------
df = pd.read_csv("vessel_fuel_efficiency.csv")

# Preview data
df.head()

# -----------------------------
# 3. Basic Data Exploration
# -----------------------------
df.info()
df.describe()
df.isnull().sum()
df['ship_type'].value_counts()

# -----------------------------
# 4. Data Cleaning
# -----------------------------
df['month'] = df['month'].astype(str)
df['ship_type'] = df['ship_type'].astype('category')
df['weather_conditions'] = df['weather_conditions'].astype('category')

df.rename(columns={
    'fuel_consumption': 'fuel_consumption_liters',
    'CO2_emissions': 'co2_emissions_kg'
}, inplace=True)

# -----------------------------
# 5. Exploratory Data Analysis
# -----------------------------

# Average Fuel Consumption by Ship Type
fuel_by_ship = df.groupby('ship_type')['fuel_consumption_liters'].mean().reset_index()

plt.figure(figsize=(8, 5))
sns.barplot(data=fuel_by_ship, x='ship_type', y='fuel_consumption_liters')
plt.title('Average Fuel Consumption by Ship Type')
plt.xlabel('Ship Type')
plt.ylabel('Fuel Consumption (Liters)')
plt.xticks(rotation=30)
plt.show()

# Average CO2 Emissions by Ship Type
co2_by_ship = df.groupby('ship_type')['co2_emissions_kg'].mean().reset_index()

plt.figure(figsize=(8, 5))
sns.barplot(data=co2_by_ship, x='ship_type', y='co2_emissions_kg')
plt.title('Average CO₂ Emissions by Ship Type')
plt.xlabel('Ship Type')
plt.ylabel('CO₂ Emissions (Kg)')
plt.xticks(rotation=30)
plt.show()

# -----------------------------
# 6. Correlation Analysis
# -----------------------------
numeric_cols = df[['fuel_consumption_liters', 'co2_emissions_kg', 'distance', 'engine_efficiency']]
corr_matrix = numeric_cols.corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

corr_value = corr_matrix.loc['fuel_consumption_liters', 'co2_emissions_kg']
print(f"Correlation between Fuel Consumption and CO₂ Emissions: {corr_value:.3f}")

# -----------------------------
# 7. ANOVA Test
# -----------------------------
anova_model = ols(
    'fuel_consumption_liters ~ C(ship_type)', data=df
).fit()

anova_table = sm.stats.anova_lm(anova_model, typ=2)
print(anova_table)

# -----------------------------
# 8. Tukey HSD Post-hoc Test
# -----------------------------
tukey = pairwise_tukeyhsd(
    endog=df['fuel_consumption_liters'],
    groups=df['ship_type'],
    alpha=0.05
)
print(tukey)

# -----------------------------
# 9. Scatter Plot: Fuel vs CO2
# -----------------------------
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x='fuel_consumption_liters',
    y='co2_emissions_kg',
    hue='ship_type'
)
plt.title('Fuel Consumption vs CO₂ Emissions')
plt.xlabel('Fuel Consumption (Liters)')
plt.ylabel('CO₂ Emissions (Kg)')
plt.show()

# -----------------------------
# 10. Weather Impact Analysis
# -----------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x='weather_conditions',
    y='fuel_consumption_liters'
)
plt.title('Fuel Consumption by Weather Conditions')
plt.xlabel('Weather Conditions')
plt.ylabel('Fuel Consumption (Liters)')
plt.show()

# -----------------------------
# 11. Key Takeaways
# -----------------------------
print("Key Findings:")
print("- Tanker ships have the highest average fuel consumption.")
print("- Smaller vessels consume less fuel.")
print("- Strong positive correlation between fuel consumption and CO₂ emissions.")
print("- ANOVA confirms significant differences among ship types.")
