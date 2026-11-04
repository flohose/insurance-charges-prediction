import pandas as pd
import matplotlib.pyplot as plt
##Part 1: Load and clean the data
##Load raw data 
df = pd.read_csv('Data/insurance_charges_prediction.csv')
print(df.shape)
print(df.head())

##Check for missing values

print(df.isna().sum())
##Duplicate values 
print(df.duplicated().sum())
##Remove duplicates
df = df.drop_duplicates()
print(df.shape)

##Convert text columns to 0/1
df = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True, dtype=int)
print(df.head())
print(df.shape)

# AI-generated (Claude): histogram code
# AI note: parts of this script were written with help from Claude (AI).
# I understand every line and can explain it.

##Histogram of charges
plt.hist(df['charges'], bins=40)
plt.xlabel('Yearly medical charges ($)')
plt.ylabel('Number of people')
plt.title('How medical charges are distributed')
plt.savefig('figures/charges_distribution.png')
plt.close()
##Save the cleaned data
df.to_csv('Data/insurance_clean.csv', index=False)
print('Saved Data/insurance_clean.csv', df.shape)