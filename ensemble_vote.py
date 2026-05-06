"""
Majority vote ensemble across multiple submission CSVs.
Where 2+ models agree, take that answer. No retraining needed.
"""
import pandas as pd
from collections import Counter

# Load all submissions
r7 = pd.read_csv("/Users/jyotiyadav/Desktop/submission_r7.csv")
r8a = pd.read_csv("/Users/jyotiyadav/Desktop/submission_8a.csv")
r8b = pd.read_csv("/Users/jyotiyadav/Desktop/submission_8r_b.csv")

# Align by id
r7 = r7.sort_values("id").reset_index(drop=True)
r8a = r8a.sort_values("id").reset_index(drop=True)
r8b = r8b.sort_values("id").reset_index(drop=True)

assert list(r7["id"]) == list(r8a["id"]) == list(r8b["id"]), "IDs don't match!"

# Majority vote
ensemble_preds = []
agree_count = 0
disagree_count = 0

for i in range(len(r7)):
    votes = [r7.loc[i, "answer"], r8a.loc[i, "answer"], r8b.loc[i, "answer"]]
    counts = Counter(votes)
    winner = counts.most_common(1)[0][0]

    if counts.most_common(1)[0][1] >= 2:
        agree_count += 1
    else:
        # All 3 disagree - pick Run 7 (best individual score)
        winner = r7.loc[i, "answer"]
        disagree_count += 1

    ensemble_preds.append(int(winner))

print(f"Total: {len(r7)}")
print(f"  2+ agree: {agree_count} ({agree_count/len(r7)*100:.1f}%)")
print(f"  All disagree (used R7): {disagree_count} ({disagree_count/len(r7)*100:.1f}%)")

# Check how often ensemble differs from Run 7
diff_from_r7 = sum(e != r for e, r in zip(ensemble_preds, r7["answer"]))
print(f"\nEnsemble differs from Run 7 on {diff_from_r7} questions")

# Show which way the votes went for disagreements
r7_wins = 0
r8a_wins = 0
r8b_wins = 0
for i in range(len(r7)):
    votes = [r7.loc[i, "answer"], r8a.loc[i, "answer"], r8b.loc[i, "answer"]]
    if len(set(votes)) > 1:
        # There's a disagreement
        winner = Counter(votes).most_common(1)[0][0]
        if winner == r7.loc[i, "answer"]:
            r7_wins += 1
        elif winner == r8a.loc[i, "answer"]:
            r8a_wins += 1
        else:
            r8b_wins += 1

print(f"\nIn disagreements, majority sided with:")
print(f"  Run 7:  {r7_wins}")
print(f"  Run 8a: {r8a_wins}")
print(f"  Run 8b: {r8b_wins}")

# Save
submission = pd.DataFrame({"id": r7["id"], "answer": ensemble_preds})
out_path = "/Users/jyotiyadav/Desktop/pixels-competition/submission_ensemble.csv"
submission.to_csv(out_path, index=False)
print(f"\nSaved to: {out_path}")
print(f"\nAnswer distribution:")
print(submission["answer"].value_counts().sort_index())
