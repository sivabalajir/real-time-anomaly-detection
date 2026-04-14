import pandas as pd

def load_data():
    df = pd.read_csv("system_metrics.csv", header=None)
    df.columns = [
        "timestamp",
        "cpu_percent",
        "memory_percent",
        "disk_percent",
        "bytes_sent",
        "bytes_recv"
    ]
    return df

def process_data(df):
    # Convert timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Sort data
    df = df.sort_values("timestamp")

    # Create new features (VERY IMPORTANT)
    df["cpu_memory_ratio"] = df["cpu_percent"] / (df["memory_percent"] + 1)
    df["network_total"] = df["bytes_sent"] + df["bytes_recv"]

    return df

def save_processed_data(df):
    df.to_csv("processed_metrics.csv", index=False)
    print("Processed data saved!")

if __name__ == "__main__":
    df = load_data()
    df = process_data(df)
    save_processed_data(df)