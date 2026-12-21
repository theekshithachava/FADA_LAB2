import time
import numpy as np
import pandas as pd

def print_header(title):
    line = "=" * 78
    print("\n" + line)
    print(title.center(78))
    print(line)

# ==========================================
# PART 1: DATA LOADING & INSPECTION
# ==========================================
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

raw_shape = df.shape
raw_missing = df.isnull().sum()
raw_duplicates = df.duplicated().sum()

print_header("1. INITIAL DATASET INSPECTION (TITANIC)")
print(f"Dataset Shape  : {raw_shape[0]} rows x {raw_shape[1]} columns")
print(f"Duplicate Rows : {raw_duplicates}")
print("\nSample Preview (First 5 Passengers):")
print(df[["PassengerId", "Survived", "Pclass", "Sex", "Age", "Fare", "Embarked"]].head().to_string(index=False))
# ==========================================
# PART 2: DATA CLEANING
# ==========================================
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.drop(columns=["Cabin"])  # >75% missing values
df = df.drop_duplicates()
df["Survived"] = df["Survived"].astype("category")
df["Pclass"] = df["Pclass"].astype("int64")
df["Age"] = df["Age"].astype("float64")

clean_missing = df.isnull().sum()

print_header("2. DATA CLEANING SUMMARY (BEFORE VS AFTER)")
print(f"{'Column':<15} | {'Missing Before':<15} | {'Missing After':<15} | {'Data Type'}")
print("-" * 78)
for col in df.columns:
    print(f"{col:<15} | {raw_missing[col]:<15} | {clean_missing[col]:<15} | {str(df[col].dtype)}")
print("-" * 78)
print(f"Dropped Column : Cabin ({raw_missing['Cabin']} missing values)")
print(f"Cleaned Shape  : {df.shape[0]} rows x {df.shape[1]} columns")

# ==========================================
# PART 3: FILTERING, SORTING, GROUPING & AGGREGATION
# ==========================================
high_fare_first_class = df[(df["Pclass"] == 1) & (df["Fare"] > 100)]
top_fares = high_fare_first_class.sort_values(by="Fare", ascending=False)[
    ["Name", "Sex", "Age", "Fare", "Survived"]
].head(5)

grouped_summary = df.groupby(["Pclass", "Sex"]).agg(
    passenger_count=("PassengerId", "count"),
    avg_age=("Age", "mean"),
    avg_fare=("Fare", "mean")
).round(2)

print_header("3. FILTERING, SORTING & GROUPED ANALYSIS")
print(f"Filter Result  : {len(high_fare_first_class)} First-Class passengers paid Fare > 100")

print("\nTop 5 Highest Fares:")
print("-" * 78)
print(f"{'Name':<38} | {'Sex':<8} | {'Age':<6} | {'Fare':<10} | {'Survived'}")
print("-" * 78)
for _, row in top_fares.iterrows():
    short_name = row["Name"][:36] + ".." if len(row["Name"]) > 38 else row["Name"]
    print(f"{short_name:<38} | {row['Sex']:<8} | {row['Age']:<6.1f} | {row['Fare']:<10.2f} | {row['Survived']}")

print("\nClass & Gender Summary:")
print("-" * 78)
print(f"{'Class':<8} | {'Sex':<10} | {'Passengers':<12} | {'Avg Age':<10} | {'Avg Fare'}")
print("-" * 78)
for (pclass, sex), row in grouped_summary.iterrows():
    print(f"{pclass:<8} | {sex:<10} | {int(row['passenger_count']):<12} | {row['avg_age']:<10.2f} | {row['avg_fare']:.2f}")

# Export cleaned data & summary
df.to_csv("cleaned_titanic.csv", index=False)
grouped_summary.to_csv("titanic_summary.csv")

# ==========================================
# PART 4: NUMPY VECTORISATION VS PYTHON LOOP
# ==========================================
size = 1_000_000
py_list = list(range(size))
np_array = np.arange(size, dtype=np.float64)

start_loop = time.perf_counter()
loop_result = [x * 1.18 + 50 for x in py_list]
loop_time = time.perf_counter() - start_loop

start_np = time.perf_counter()
np_result = np_array * 1.18 + 50
np_time = time.perf_counter() - start_np
print_header("4. NUMPY VECTORISATION VS PYTHON LOOP (1,000,000 ELEMENTS)")
print(f"{'Method':<25} | {'Execution Time':<20} | {'Speedup'}")
print("-" * 78)
print(f"{'Python Loop':<25} | {loop_time:<20.5f} | 1.00x (baseline)")
print(f"{'NumPy Vectorised':<25} | {np_time:<20.5f} | {loop_time / np_time:.2f}x faster")
print("-" * 78)
print(f"Results Match  : {np.allclose(np_result, loop_result)}")
print("Exported Files : cleaned_titanic.csv, titanic_summary.csv")
print("=" * 78 + "\n")