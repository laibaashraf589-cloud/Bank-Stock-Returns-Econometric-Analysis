import pandas as pd
import statsmodels.formula.api as smf
df = pd.read_csv('bank_panel_practice.csv')
model = smf.ols("stock_return_pct ~ ln_assets + deposit_ratio + cash_to_asset_ratio + car_ratio", data=df,).fit()
print(model.summary())
import matplotlib.pyplot as plt
import seaborn as sns

# chart of coefficients
coefs = model.params.drop("Intercept")
plt.figure(figsize=(8, 5))
sns.barplot(x=coefs.values, y=coefs.index, palette="viridis")
plt.title("Impact of Bank Ratios on Stock Returns (Beta Coefficients)")
plt.xlabel("Coefficient Value")
plt.ylabel("Financial Ratios")
plt.tight_layout()
plt.savefig("regression_results.png")  
plt.show()