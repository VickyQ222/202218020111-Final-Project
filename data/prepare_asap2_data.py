import pandas as pd
from sklearn.model_selection import train_test_split

print("Loading dataset...")

df = pd.read_csv("data/ASAP2_train_sourcetexts 3.csv", encoding="utf-8")

print("Original columns:", df.columns)
print("Original size:", len(df))

df = df[["essay_id", "full_text", "score", "prompt_name"]]

df = df.dropna()

df = df.drop_duplicates(subset=["essay_id"])

print("After cleaning:", len(df))

df["prompt_id"] = df["prompt_name"].astype("category").cat.codes

print("\nPrompt distribution:")
print(df["prompt_name"].value_counts())

print("\nPrompt ID mapping:")
print(dict(enumerate(df["prompt_name"].astype("category").cat.categories)))

def clean_text(text):
    text = str(text).replace("\n", " ")
    text = text.replace("\t", " ")
    return text.strip()

df["full_text"] = df["full_text"].apply(clean_text)

train, temp = train_test_split(
    df,
    test_size=0.2,
    stratify=df["prompt_id"],
    random_state=42
)

dev, test = train_test_split(
    temp,
    test_size=0.5,
    stratify=temp["prompt_id"],
    random_state=42
)

print("\nDataset split:")
print("Train:", len(train))
print("Dev:", len(dev))
print("Test:", len(test))

def save_file(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for _, row in data.iterrows():
            f.write(
                f"{row['essay_id']}\t{row['full_text']}\t{row['score']}\t{row['prompt_id']}\n"
            )

save_file(train, "data/train.txt")
save_file(dev, "data/dev.txt")
save_file(test, "data/test.txt")

print("\nDataset prepared successfully!")