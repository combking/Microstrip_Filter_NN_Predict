import pandas as pd


data = pd.read_csv(
    "data/microstrip_filter.csv"
)


print(data.head())

print("----------------")

print(data.shape)

print(data.columns)
