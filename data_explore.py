import pandas as pd, json, os

train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/val.csv")
test = pd.read_csv("data/test.csv")
sample = pd.read_csv("data/sample_submission.csv")

print("=== SHAPES ===")
print(f"Train: {train.shape}, Val: {val.shape}, Test: {test.shape}")
print(f"Sample submission: {sample.shape}")

print("\n=== ANSWER DISTRIBUTION (train) ===")
print(train["answer"].value_counts().sort_index())

print("\n=== NUM_CHOICES DISTRIBUTION (train) ===")
print(train["num_choices"].value_counts().sort_index())

print("\n=== SUBJECT DISTRIBUTION (train) ===")
print(train["subject"].value_counts())

print("\n=== GRADE DISTRIBUTION (train) ===")
print(train["grade"].value_counts().sort_index())

print("\n=== MISSING VALUES (train) ===")
print(train.isnull().sum())

print("\n=== SAMPLE SUBMISSION ===")
print(sample.head())

has_hint = train["hint"].notna().sum()
has_lec = train["lecture"].notna().sum()
has_sol = train["solution"].notna().sum()
n = len(train)
print(f"\n=== CONTEXT AVAILABILITY ===")
print(f"hint: {has_hint}/{n} ({has_hint/n*100:.1f}%)")
print(f"lecture: {has_lec}/{n} ({has_lec/n*100:.1f}%)")
print(f"solution: {has_sol}/{n} ({has_sol/n*100:.1f}%)")

train["choices"] = train["choices"].apply(json.loads)
print("\n=== SAMPLE QUESTIONS ===")
for i in [0, 100, 500, 3000]:
    r = train.iloc[i]
    print(f"[{r['num_choices']} ch] Q: {r['question'][:100]}")
    print(f"  Choices: {r['choices']}")
    print(f"  Answer: {r['answer']}, Subject: {r['subject']}, Grade: {r['grade']}")
    print()

# Image stats
sizes = []
for f in os.listdir("data/images/train")[:200]:
    sizes.append(os.path.getsize(os.path.join("data/images/train", f)))
print(f"=== IMAGE STATS (first 200 train) ===")
print(f"Avg: {sum(sizes)/len(sizes)/1024:.1f}KB, Min: {min(sizes)/1024:.1f}KB, Max: {max(sizes)/1024:.1f}KB")

for split in ["train", "val", "test"]:
    n_imgs = len(os.listdir(f"data/images/{split}"))
    print(f"{split} images: {n_imgs}")
