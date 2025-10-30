import seaborn as sns
df = sns.load_dataset('titanic')


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
    
df = sns.load_dataset('titanic')       


print("\n--- Basic Info ---")
print(df.info())

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Missing Values ---")
print(df.isnull().sum())


df['age'].fillna(df['age'].median(), inplace=True)

df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

df.drop(columns=['deck'], inplace=True)

print("\n--- Summary Statistics ---")
print(df.describe(include='all'))


sns.countplot(x='survived', data=df)
plt.title("Survival Count")
plt.show()

sns.countplot(x='pclass', hue='survived', data=df)
plt.title("Survival by Passenger Class")
plt.show()

sns.histplot(df['age'], kde=True)
plt.title("Age Distribution")
plt.show()

sns.boxplot(x='pclass', y='age', data=df)
plt.title("Age vs Passenger Class")
plt.show()

sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

