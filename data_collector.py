import psutil
import pandas as pd
import time
from datetime import datetime

def collect_metrics():
    data = {
        "timestamp": datetime.now(),
        "cpu_percent": psutil.cpu_percent(interval=1),
        "memory_percent": psutil.virtual_memory().percent,
        "disk_percent": psutil.disk_usage('/').percent,
        "bytes_sent": psutil.net_io_counters().bytes_sent,
        "bytes_recv": psutil.net_io_counters().bytes_recv
    }
    return data

def run_collector():
    all_data = []

    while True:
        metrics = collect_metrics()
        print(metrics)

        all_data.append(metrics)

        if len(all_data) >= 20:
            df = pd.DataFrame(all_data)
            df.to_csv("system_metrics.csv", mode='a', header=False, index=False)
            all_data = []

        time.sleep(5)

if __name__ == "__main__":
    run_collector()