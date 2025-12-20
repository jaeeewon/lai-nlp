import numpy as np
import pandas as pd
import random
import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

RANDOM_SEED = 42

MULTI_GPU_TRAIN = False

VAL_RATIO = 0.1
TEST_RATIO = 0.1

DEVICE = "cuda"

MAX_MISLABELED_TO_PRINT = -1

# torch.autograd.set_detect_anomaly(True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EmbeddingDataset(Dataset):
    def __init__(self, texts: list[str], embeddings: np.ndarray, labels: np.ndarray):
        self.texts = texts
        self.embeds = torch.from_numpy(embeddings).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return self.embeds.shape[0]

    def __getitem__(self, idx):
        return self.embeds[idx], self.labels[idx], self.texts[idx]


def load_datasets(
    csv_path: str, text_col: str, label_col: str, label_map: dict, encoding: str
) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(csv_path, encoding=encoding)
    # https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset/discussion/371255#2790980

    df = df.rename(columns={label_col: "label", text_col: "text"})
    df = df[["label", "text"]].dropna()

    df["label_id"] = df["label"].map(label_map)

    sum_null = df["label_id"].isnull().sum()
    assert sum_null == 0, f"failed to map {sum_null} labels using {label_map}"

    texts = df["text"].astype(str).tolist()
    labels = df["label_id"].astype(int).to_numpy()

    return texts, labels


def encode_texts(
    model: SentenceTransformer,
    pool,
    texts: list[str],
    batch_size: int = 64,
    device: str = "cuda",
) -> np.ndarray:
    # normalize_embeddings
    emb = model.encode(
        texts,
        pool=pool,
        batch_size=batch_size,
        device=device,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return np.asarray(emb, dtype=np.float32)


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cuda",
    criterion: nn.Module = None,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    mislabeled = []  # (true, pred, text)

    with torch.no_grad():
        for x, y, t in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            if criterion is not None:
                loss = criterion(logits, y)
                total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

            mislabeled_indices = torch.where(y != preds)[0].cpu().numpy()
            mislabeled += [[y[i], preds[i], t[i]] for i in mislabeled_indices]

    for i, (true, pred, text) in enumerate(mislabeled[:MAX_MISLABELED_TO_PRINT]):
        print(
            f"mislabeled example {i:02d}: "
            f"true={config['class_names'][true]} | "
            f"pred={config['class_names'][pred]} | "
            f"text={text}"
        )

    avg_loss = total_loss / total_samples if criterion is not None else 0.0
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def plot_curves(train_losses, val_losses, train_accs, val_accs, out_path_prefix="output"):
    epochs = np.arange(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 4))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label="train loss")
    plt.plot(epochs, val_losses, label="val loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("loss over epochs")
    plt.legend()
    plt.grid(True)

    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, label="train acc")
    plt.plot(epochs, val_accs, label="val acc")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title("accuracy over epochs")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(f"{out_path_prefix}_loss_acc.png", dpi=200)
    plt.close()


def plot_confusion(y_true, y_pred, class_names, out_path_prefix="output"):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    plt.figure(figsize=(4, 4))
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix (Test)")
    plt.tight_layout()
    plt.savefig(f"{out_path_prefix}_confusion_matrix.png", dpi=200)
    plt.close()


def train(config: dict):
    set_seed(RANDOM_SEED)
    texts, labels = load_datasets(
        config["csv_path"],
        config["text_col"],
        config["label_col"],
        config["label_map"],
        config["encoding"],
    )

    print(f"labels: {len(labels)}")
    unique, counts = np.unique(labels, return_counts=True)
    dist = ", ".join(f"{config['class_names'][u]}: {c}" for u, c in zip(unique, counts))
    print(f"> {dist}")
    print(f"avg text length: {np.mean([len(t) for t in texts]):.2f}")

    # keep class distribution: stratify=labels
    text_train_full, text_test, label_train_full, label_test = train_test_split(
        texts,
        labels,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    text_train, text_val, label_train, label_val = train_test_split(
        text_train_full,
        label_train_full,
        test_size=VAL_RATIO / (1.0 - TEST_RATIO),
        random_state=RANDOM_SEED,
        stratify=label_train_full,
    )

    print(f"train: {len(text_train)}, val: {len(text_val)}, test: {len(text_test)}")

    save_prefix = f"embeds/{config['out_prefix']}_{config['model_name'].replace('/', '_')}"
    train_path = f"{save_prefix}_train_emb.npy"
    val_path = f"{save_prefix}_val_emb.npy"
    test_path = f"{save_prefix}_test_emb.npy"

    if os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path):
        train_emb = np.load(train_path)
        val_emb = np.load(val_path)
        test_emb = np.load(test_path)
        emb_dim = train_emb.shape[1]
        print("loaded cached embeddings with dim", emb_dim)
    else:
        print("cache embeddings not found")

        emb_model = SentenceTransformer(
            config["model_name"],
            model_kwargs={"torch_dtype": torch.float16},
            tokenizer_kwargs={"padding_side": "left"},
            trust_remote_code=True,
            device="cpu",
        )

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]

        pool = emb_model.start_multi_process_pool(target_devices=devices)

        try:
            print("embedding train")
            train_emb = encode_texts(
                emb_model,
                pool,
                [config["format"](t) for t in text_train],
                batch_size=config["batch_size_emb"],
                device=DEVICE,
            )

            print("embedding val")
            val_emb = encode_texts(
                emb_model,
                pool,
                [config["format"](t) for t in text_val],
                batch_size=config["batch_size_emb"],
                device=DEVICE,
            )

            print("embedding test")
            test_emb = encode_texts(
                emb_model,
                pool,
                [config["format"](t) for t in text_test],
                batch_size=config["batch_size_emb"],
                device=DEVICE,
            )

            np.save(train_path, train_emb)
            np.save(val_path, val_emb)
            np.save(test_path, test_emb)

            emb_dim = train_emb.shape[1]
            print("finish embedding with dim", emb_dim)
        except Exception as e:
            emb_model.stop_multi_process_pool(pool)
            print("failed to embed texts:", e)
            exit(1)
        finally:
            emb_model.stop_multi_process_pool(pool)

        del emb_model
        torch.cuda.empty_cache()

    if np.isnan(train_emb).any() or np.isnan(val_emb).any() or np.isnan(test_emb).any():
        print(f"found NaN in cached embeddings")
        nan_indices = list(set(np.where(np.isnan(train_emb))[0]))
        for i in nan_indices:
            print(f"train embedding NaN at index {i}: text='{text_train[i]}' label={label_train[i]}")
            # "importance of percentage boy: teri 12 me kitni age thi? girl: 97 boy: baap re! itne me to kisi gareeb k 2no bacche pass ho jate !!" -> NaN
            # "importance of percentage boy tere 12th me kitne percentage the? girl 97 b baap re itne me to kisi gareeb k 2 bache pass ho jate" -> NaN
            # https://huggingface.co/Qwen/Qwen3-Embedding-8B/discussions/21
            # https://github.com/huggingface/sentence-transformers/issues/2886
        if input("remove cached embeddings? (y/n): ").lower() == "y":
            os.remove(train_path)
            os.remove(val_path)
            os.remove(test_path)
            print("removed cached embeddings")
        exit(1)

    train_ds = EmbeddingDataset(text_train, train_emb, label_train)
    val_ds = EmbeddingDataset(text_val, val_emb, label_val)
    test_ds = EmbeddingDataset(text_test, test_emb, label_test)

    train_loader = DataLoader(train_ds, batch_size=config["batch_size_train"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size_train"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config["batch_size_train"], shuffle=False)
    eval_loader = get_eval_loader(config)

    model = config["model"]

    if MULTI_GPU_TRAIN and torch.cuda.device_count() > 1:
        print(f"using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for x, y, _ in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            if loss.item() != loss.item():
                print("loss is NaN")
                return
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples

        val_loss, val_acc = evaluate_epoch(model, val_loader, DEVICE, criterion)
        _, eval_acc = evaluate_epoch(model, eval_loader, DEVICE)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"[epoch {epoch:02d}] "
            f"train loss={train_loss:.4f}, acc={train_acc:.4f} | "
            f"val loss={val_loss:.4f}, acc={val_acc:.4f} | "
            f"eval acc={eval_acc:.4f}"
        )

        if train_loss < 1e-5 or val_acc >= 0.999:
            print("stop training since early stopping criteria met")
            break

    plot_curves(
        train_losses,
        val_losses,
        train_accs,
        val_accs,
        out_path_prefix=config["out_prefix"],
    )

    model.eval()
    all_preds = []
    all_labels = []

    mislabeled = []  # (true, pred, text)

    with torch.no_grad():
        for x, y, t in test_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy())

            mislabeled_indices = torch.where(y != preds)[0].cpu().numpy()
            mislabeled += [[y[i], preds[i], t[i]] for i in mislabeled_indices]

    for i, (true, pred, text) in enumerate(mislabeled[:MAX_MISLABELED_TO_PRINT]):
        print(
            f"mislabeled example {i:02d}: "
            f"true={config['class_names'][true]} | "
            f"pred={config['class_names'][pred]} | "
            f"text={text}"
        )

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    test_acc = accuracy_score(all_labels, all_preds)
    print(f"test accuracy: {test_acc * 100:.4f}%")

    plot_confusion(
        all_labels,
        all_preds,
        class_names=config["class_names"],
        out_path_prefix=config["out_prefix"],
    )

    model_to_save = model.module if isinstance(model, nn.DataParallel) else model
    torch.save(model_to_save.state_dict(), f"{config['out_prefix']}_linear.pt")


def get_eval_loader(config: dict):
    texts, labels = load_datasets(
        config["eval_csv_path"],
        config["eval_text_col"],
        config["eval_label_col"],
        config["label_map"],
        config["encoding"],
    )

    save_prefix = f"embeds/{config['out_prefix']}_{config['model_name'].replace('/', '_')}"
    eval_path = f"{save_prefix}_eval_emb.npy"

    if os.path.exists(eval_path):
        eval_emb = np.load(eval_path)
    else:
        print("cache eval embeddings not found")
        emb_model = SentenceTransformer(
            config["model_name"],
            model_kwargs={"torch_dtype": torch.float16},
            tokenizer_kwargs={"padding_side": "left"},
            trust_remote_code=True,
            device="cpu",
        )

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]

        pool = emb_model.start_multi_process_pool(target_devices=devices)

        try:
            print("embedding eval")
            eval_emb = encode_texts(
                emb_model,
                pool,
                [config["format"](t) for t in texts],
                batch_size=config["batch_size_emb"],
                device=DEVICE,
            )

            np.save(eval_path, eval_emb)

            emb_dim = eval_emb.shape[1]
            print("finish embedding with dim", emb_dim)
        except Exception as e:
            emb_model.stop_multi_process_pool(pool)
            print("failed to embed texts:", e)
            exit(1)
        finally:
            emb_model.stop_multi_process_pool(pool)

        del emb_model
        torch.cuda.empty_cache()

    test_ds = EmbeddingDataset(texts, eval_emb, labels)
    test_loader = DataLoader(test_ds, batch_size=config["batch_size_eval"], shuffle=False)
    return test_loader


def evaluate(config: dict):
    set_seed(RANDOM_SEED)

    test_loader = get_eval_loader(config)

    model = config["model"]
    model_to_load = model.module if isinstance(model, nn.DataParallel) else model
    model_to_load.load_state_dict(torch.load(f"{config['out_prefix']}_linear.pt"))

    model = model.to(DEVICE)
    model.eval()

    all_preds = []
    all_labels = []
    mislabeled = []  # (true, pred, text)

    with torch.no_grad():
        for x, y, t in test_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(y.cpu().numpy())

            mislabeled_indices = torch.where(y != preds)[0].cpu().numpy()
            mislabeled += [[y[i], preds[i], t[i]] for i in mislabeled_indices]

    for i, (true, pred, text) in enumerate(mislabeled):
        print(
            f"mislabeled example {i:02d}: "
            f"true={config['class_names'][true]} | "
            f"pred={config['class_names'][pred]} | "
            f"text={text}"
        )

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    df = pd.DataFrame(
        {
            "label": [config['class_names'][pred] for pred in all_preds],
        }
    )
    df.to_csv(f"{config['out_prefix']}_predictions.csv", index=False)

    test_acc = accuracy_score(all_labels, all_preds)
    print(f"test accuracy: {test_acc * 100:.4f}%")

    plot_confusion(
        all_labels,
        all_preds,
        class_names=config["class_names"],
        out_path_prefix=config["out_prefix"],
    )


class Classifier(nn.Module):
    def __init__(self, input_dim=4096, hidden_dim=256, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.net(x)


spam_config = {
    "csv_path": "merged_spam.csv",
    "eval_csv_path": "spam_test.csv",
    "text_col": "v2",
    "label_col": "v1",
    "eval_text_col": "messages",
    "eval_label_col": "label",
    "label_map": {"ham": 0, "spam": 1},
    "class_names": ["ham", "spam"],
    "out_prefix": "sms_spam",
    "encoding": "utf-8",
    "batch_size_emb": 32,
    "batch_size_train": 128,
    "batch_size_eval": 128,
    "epochs": 10,
    "lr": 1e-5,
    "model": nn.Linear(4096, 2),
    "model_name": "Qwen/Qwen3-Embedding-8B",
    "format": lambda x: f"Instruct: Classify the intent of the following message as 'spam' or 'ham'. 'spam' includes phishing, scams, and suspicious social engineering. 'ham' includes personal plans and official service alerts.\nQuery: {x}",
}
sentiment_config = {
    "csv_path": "imdb.csv",
    "eval_csv_path": "imdb_test.csv",
    "text_col": "review",
    "label_col": "sentiment",
    "eval_text_col": "review",
    "eval_label_col": "label",
    "label_map": {"negative": 0, "positive": 1},
    "class_names": ["negative", "positive"],
    "out_prefix": "imdb_sentiment",
    "encoding": "utf-8",
    "batch_size_emb": 16,
    "batch_size_train": 128,
    "batch_size_eval": 128,
    "epochs": 50000,
    "lr": 1e-5,
    "model": Classifier(),  #  nn.Linear(4096, 2),
    "model_name": "Qwen/Qwen3-Embedding-8B",
    "format": lambda x: x,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["spam", "sentiment"],
        required=True,
        help="target dataset",
    )
    parser.add_argument(
        "--mode",
        choices=["train", "eval"],
        required=True,
        help="mode",
    )
    args = parser.parse_args()

    if args.dataset == "spam":
        config = spam_config
    else:
        config = sentiment_config

    if args.mode == "train":
        train(config)
    else:
        evaluate(config)
