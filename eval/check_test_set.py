from datasets import load_from_disk
import json
import pyarrow.ipc as ipc
import pyarrow as pa
import os

def load_dataset_from_arrow(dataset_dir):
    arrow_files = [os.path.join(dataset_dir, f) for f in os.listdir(dataset_dir) if f.endswith('.arrow')]
    tables = []
    for f in arrow_files:
        with ipc.open_stream(f) as reader:
            tables.append(reader.read_all())
    final_table = pa.concat_tables(tables)
    return final_table.to_pydict()

def main():
    print("=== INSPECTING CONVERTED DATASET ===")
    dataset = load_from_disk("./data_tooluse")
    test_data = dataset["test"]
    print(f"Test dataset size: {len(test_data)}")
    print("Keys available:", list(test_data[0].keys()))
    print(f"First item solution: {repr(test_data[0]['solution'][:100])}")
    
    print("\n=== INSPECTING ORIGINAL RAW TEST DATASET ===")
    try:
        raw_test = load_dataset_from_arrow("./data_tooluse/test")
        print("Raw keys available:", list(raw_test.keys()))
        print("Sample of raw keys content:")
        for k in raw_test.keys():
            val_str = str(raw_test[k][0])
            if len(val_str) > 100: val_str = val_str[:100] + "..."
            print(f"  {k}: {repr(val_str)}")
    except Exception as e:
        print("Could not load raw dataset:", e)

if __name__ == "__main__":
    main()