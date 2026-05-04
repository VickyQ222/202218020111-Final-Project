import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from torch import nn
from evaluate import evaluation

class EssayDataset(Dataset):
    def __init__(self, file_path, tokenizer, use_length=True, use_prompt=True, max_len=512):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.use_length = use_length
        self.use_prompt = use_prompt

        with open(file_path, "r", encoding="utf8") as f:
            for line in f:
                essay_id, text, label, prompt_id = line.strip().split("\t")
                self.samples.append((text, float(label), int(prompt_id)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label, prompt_id = self.samples[idx]

        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        length_feature = len(text.split()) / 500.0 if self.use_length else 0.0
        prompt_id = prompt_id if self.use_prompt else 0

        return (
            input_ids,
            attention_mask,
            torch.tensor(length_feature, dtype=torch.float),
            torch.tensor(prompt_id, dtype=torch.long),
            torch.tensor(label, dtype=torch.float)
        )

class AttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states, mask):
        scores = self.attention(hidden_states).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(hidden_states * weights.unsqueeze(-1), dim=1)
        return pooled

class AESModel(nn.Module):
    def __init__(self, bert_path, num_prompts, use_length=True, use_prompt=True):
        super().__init__()

        self.use_length = use_length
        self.use_prompt = use_prompt

        self.bert = BertModel.from_pretrained(
            bert_path,
            local_files_only=True
        )

        hidden = self.bert.config.hidden_size

        self.attention_pool = AttentionPooling(hidden)

        prompt_dim = 16 if use_prompt else 0
        length_dim = 1 if use_length else 0

        if use_prompt:
            self.prompt_embed = nn.Embedding(num_prompts, 16)

        self.regressor = nn.Sequential(
            nn.Linear(hidden + prompt_dim + length_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )

    def forward(self, input_ids, attention_mask, length_feature, prompt_id):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        pooled = self.attention_pool(outputs.last_hidden_state, attention_mask)

        features = [pooled]

        if self.use_length:
            features.append(length_feature.unsqueeze(1))

        if self.use_prompt:
            features.append(self.prompt_embed(prompt_id))

        x = torch.cat(features, dim=1)

        return self.regressor(x).squeeze(-1)

def evaluate_model(model, loader, device):

    model.eval()

    preds = []
    labels_all = []

    with torch.no_grad():
        for input_ids, mask, length_feature, prompt_id, labels in loader:

            input_ids = input_ids.to(device)
            mask = mask.to(device)
            length_feature = length_feature.to(device)
            prompt_id = prompt_id.to(device)

            pred = model(input_ids, mask, length_feature, prompt_id)

            preds.extend(pred.cpu().numpy())
            labels_all.extend(labels.numpy())

    result = evaluation(labels_all, preds)

    print("\n===== TEST RESULT =====")
    print("QWK:", round(float(result[8]), 4))
    print("Pearson:", round(float(result[7]), 4))

def main():

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-uncased",
        local_files_only=True
    )

    train_data = open("data/train.txt").readlines()
    num_prompts = len(set([int(x.strip().split("\t")[3]) for x in train_data]))

    model = AESModel(
        "bert-base-uncased",
        num_prompts,
        use_length=False,
        use_prompt=False
    )

    model.load_state_dict(
        torch.load("model/run_20260502-101030/best_model.pt", map_location=device)
    )

    model.to(device)

    test_dataset = EssayDataset(
        "data/test.txt",
        tokenizer,
        use_length=False,
        use_prompt=False
    )

    test_loader = DataLoader(test_dataset, batch_size=8)

    print("Testing best model...")

    evaluate_model(model, test_loader, device)


if __name__ == "__main__":
    main()