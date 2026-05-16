import sys
import yaml
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

params = yaml.safe_load(open("params.yaml"))["split"]

input_path = sys.argv[1]
output_dir = Path(sys.argv[2])
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_path)

# Ordinal encoding. these categoricals have natural orderings
cut_order = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
color_order = ["J", "I", "H", "G", "F",
               "E", "D"]            # J worst -> D best
clarity_order = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

df["cut"] = df["cut"].map({v: i for i, v in enumerate(cut_order)})
df["color"] = df["color"].map({v: i for i, v in enumerate(color_order)})
df["clarity"] = df["clarity"].map({v: i for i, v in enumerate(clarity_order)})

# Some versions of the CSV include an unnamed index column
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

train_df, test_df = train_test_split(
    df,
    test_size=params["test_size"],
    random_state=params["random_state"],
)

train_df.to_csv(output_dir / "train.csv", index=False)
test_df.to_csv(output_dir / "test.csv", index=False)

print(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")
