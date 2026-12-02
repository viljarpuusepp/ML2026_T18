from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
from datetime import datetime

def read_csv(filepath):
    data = pd.read_csv(filepath)
    data['timestamp'] = pd.to_datetime(data['timestamp'], format="%Y-%m-%dT%H:%M:%S.%fZ")
    #data['timestamp_mod'] = pd.to_datetime(data["timestamp"]).dt.floor("s")
    
    current_filter = ((data["apn_name"] != "ims") & (data["cell_updated_flag"].isna()))
    #current_filter2 = ((data["apn_name"] != "ims") & (data["cell_updated_flag"] != 1))
    filtered_data = data[current_filter]
    #filtered_data2 = data[current_filter2]
    excluded_data = data[~current_filter]

    data['removed_by_filter1'] = data.index.isin(excluded_data.index)
    
    return data

def label_files(input_dirpath, output_dirpath, labeling_fn):
    
    if output_dirpath.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dirpath = output_dirpath.with_name(f"{output_dirpath.name}_{ts}")

    output_dirpath.mkdir(parents=True)

    csv_files = [f for f in input_dirpath.iterdir() if f.suffix == ".csv"]

    for filepath in tqdm(csv_files, desc="Processing CSVs"):
        data = read_csv(filepath)
        labeling_fn(data)
        data.to_csv(output_dirpath / filepath.name, index=False)
            
def label_patterns(df):
    coords = list(zip(df["latitude"], df["longitude"]))

    labels = np.zeros(len(df), dtype=int)
    label_reasons = np.full(len(df), np.nan, dtype=object)

    MAX_WINDOW = 20

    for i in range(len(coords)):
        end = min(len(coords), i + MAX_WINDOW)

        for j in range(i + 2, end):
            # Detect a return to the same location: A ... A
            if coords[i] != coords[j]:
                continue

            middle = coords[i + 1:j]

            # Ignore nested returns to A
            if coords[i] in middle:
                continue

            # Label the points between the two A's
            labels[i + 1:j] = 1

            if len(middle) == 1:
                reason = "ABA"
            elif len(set(middle)) == 1:
                reason = "ABBA"
            else:
                reason = "ABnA"

            label_reasons[i + 1:j] = reason

    df["label"] = labels
    df["pattern"] = label_reasons
    #print(df["label"].value_counts())
     
if __name__ == "__main__":
    dirpath = Path("Reach-U trajectory cleanup ML project v3")
    label_files(dirpath, Path("labels_pattern"), label_patterns)
