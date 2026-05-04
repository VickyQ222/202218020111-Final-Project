import torch
from torch import nn
from transformers import BertTokenizer, BertModel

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
    def __init__(self, bert_path, num_prompts=7):
        super().__init__()

        self.bert = BertModel.from_pretrained(bert_path)
        hidden = self.bert.config.hidden_size  # 768

        self.attention_pool = AttentionPooling(hidden)

        self.prompt_embed = nn.Embedding(num_prompts, 16)

        self.regressor = nn.Sequential(
            nn.Linear(hidden + 1 + 16, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1)
        )

    def forward(self, input_ids, attention_mask, length_feature, prompt_id):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        pooled = self.attention_pool(
            outputs.last_hidden_state,
            attention_mask
        )

        length_feature = length_feature.unsqueeze(1)

        prompt_vec = self.prompt_embed(prompt_id)

        x = torch.cat([pooled, length_feature, prompt_vec], dim=1)

        score = self.regressor(x)
        return score.squeeze(-1)

MODEL = None
TOKENIZER = None
DEVICE = "cpu"

def load_model():
    global MODEL, TOKENIZER, DEVICE

    if torch.backends.mps.is_available():
        DEVICE = "mps"

    bert_model_name = "bert-base-uncased"

    model_path = "model/Proposed_best_model/best_model.pt"

    print("Load the tokenizer:", bert_model_name)
    TOKENIZER = BertTokenizer.from_pretrained(bert_model_name)

    print("Initialize the model structure...")
    MODEL = AESModel(
        bert_model_name,
        num_prompts=7
    )

    print("Load the model weights:", model_path)
    state_dict = torch.load(model_path, map_location=DEVICE)

    if list(state_dict.keys())[0].startswith("module."):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}

    MODEL.load_state_dict(state_dict)

    MODEL.to(DEVICE)
    MODEL.eval()

    print("The model has been loaded successfully！")

def score_essay(text, prompt_id=0):

    if MODEL is None or TOKENIZER is None:
        raise RuntimeError("The model is not loaded.")

    encoding = TOKENIZER(
        text,
        padding="max_length",
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    length_feature = torch.tensor(
        [len(text.split()) / 500.0],
        dtype=torch.float
    ).to(DEVICE)

    prompt_id = torch.tensor([prompt_id], dtype=torch.long).to(DEVICE)

    with torch.no_grad():
        score = MODEL(
            input_ids,
            attention_mask,
            length_feature,
            prompt_id
        )

    return score.item()