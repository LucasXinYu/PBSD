import json
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Calculate Majority Vote from evaluation results")
    parser.add_argument("json_file", type=str, help="Path to the JSON file containing evaluation results")
    args = parser.parse_args()

    with open(args.json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    maj_votes = [r.get("majority_vote_correct", False) for r in results]
    
    correct_count = sum(maj_votes)
    total_count = len(maj_votes)
    
    print(f"\nFile: {Path(args.json_file).name}")
    print(f"Total Questions: {total_count}")
    print(f"Majority Vote Correct: {correct_count}")
    print(f"Accuracy: {correct_count/total_count*100:.2f}%\n")
    
    print("Detailed Results List (Length={}):".format(total_count))
    print(maj_votes)
    print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    main()