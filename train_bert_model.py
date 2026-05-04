import os
import time
import torch
import configargparse
import numpy as np
import matplotlib.pyplot as plt

from torch import nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader

from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from evaluate import evaluation

best_qwk = -1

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

        self.bert = BertModel.from_pretrained(bert_path, local_files_only=True)
        self.bert.gradient_checkpointing_enable()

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

        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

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

    qwk = float(result[8])
    pearson = float(result[7])

    mse = mean_squared_error(labels_all, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(labels_all, preds)
    r2 = r2_score(labels_all, preds)

    print("\n===== DEV RESULT =====")
    print("QWK:", round(qwk, 4))
    print("Pearson:", round(pearson, 4))
    print("RMSE:", round(rmse, 4))
    print("MAE:", round(mae, 4))
    print("R2:", round(r2, 4))

    return qwk, rmse

def plot_curves(loss, qwk, rmse, save_dir):

    epochs = range(1, len(loss) + 1)

    plt.figure()
    plt.plot(epochs, loss)
    plt.title("Training Loss")
    plt.savefig(os.path.join(save_dir, "loss.png"))

    plt.figure()
    plt.plot(epochs, qwk)
    plt.title("QWK")
    plt.savefig(os.path.join(save_dir, "qwk.png"))

    plt.figure()
    plt.plot(epochs, rmse)
    plt.title("RMSE")
    plt.savefig(os.path.join(save_dir, "rmse.png"))

def train():

    global best_qwk

    p = configargparse.ArgParser()

    p.add('--bert_model_path', default='bert-base-uncased')
    p.add('--batch_size', type=int, default=8)
    p.add('--epochs', type=int, default=10)
    p.add('--lr', type=float, default=2e-5)

    p.add('--use_length', action='store_true')
    p.add('--use_prompt', action='store_true')

    p.add('--data_dir', default="data")
    p.add('--model_dir', default="model")

    args = p.parse_args()

    args.use_length = False
    args.use_prompt = False

    print("Running BASELINE model")
    print("use_length:", args.use_length)
    print("use_prompt:", args.use_prompt)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Using device:", device)

    tokenizer = BertTokenizer.from_pretrained(args.bert_model_path, local_files_only=True)

    train_data = open(os.path.join(args.data_dir, "train.txt")).readlines()
    num_prompts = len(set([int(x.strip().split("\t")[3]) for x in train_data]))

    train_dataset = EssayDataset(os.path.join(args.data_dir, "train.txt"), tokenizer, args.use_length, args.use_prompt)
    dev_dataset = EssayDataset(os.path.join(args.data_dir, "dev.txt"), tokenizer, args.use_length, args.use_prompt)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size)

    model = AESModel(args.bert_model_path, num_prompts, args.use_length, args.use_prompt).to(device)

    criterion = nn.SmoothL1Loss()
    optimizer = AdamW(model.parameters(), lr=args.lr)

    total_steps = len(train_loader) * args.epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(0.1 * total_steps),
        total_steps
    )

    loss_list, qwk_list, rmse_list = [], [], []

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    save_dir = os.path.join(args.model_dir, f"run_{timestamp}")
    os.makedirs(save_dir, exist_ok=True)

    patience = 3
    no_improve = 0

    for epoch in range(args.epochs):

        model.train()
        total_loss = 0

        for input_ids, mask, length_feature, prompt_id, labels in train_loader:

            input_ids = input_ids.to(device)
            mask = mask.to(device)
            length_feature = length_feature.to(device)
            prompt_id = prompt_id.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            preds = model(input_ids, mask, length_feature, prompt_id)
            loss = criterion(preds, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        print(f"\nEpoch {epoch} Loss: {total_loss:.4f}")

        qwk, rmse = evaluate_model(model, dev_loader, device)

        loss_list.append(total_loss)
        qwk_list.append(qwk)
        rmse_list.append(rmse)

        if qwk > best_qwk:
            best_qwk = qwk
            no_improve = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))
            print("New best model saved!")
        else:
            no_improve += 1
            print("No improvement:", no_improve)

        if no_improve >= patience:
            print("Early stopping triggered")
            break

    np.save(os.path.join(save_dir, "loss.npy"), loss_list)
    np.save(os.path.join(save_dir, "qwk.npy"), qwk_list)

    plot_curves(loss_list, qwk_list, rmse_list, save_dir)

    print("\nTraining finished")
    print("Best QWK:", best_qwk)


if __name__ == "__main__":
    train()