from datasets import load_dataset, concatenate_datasets
import pandas as pd

ds = load_dataset("FredZhang7/all-scam-spam")
ds = ds.rename_columns({"is_spam": "v1", "text": "v2"})
ds = ds.map(lambda x: {"v1": "spam" if x["v1"] == 1 else "ham"})
print("before filtering:", len(ds["train"])) #  + len(ds["validation"]) + len(ds["test"]))
ds = ds.filter(lambda x: len(x["v2"]) < 1000)

# skip_list = [
#     "importance of percentage boy: teri 12 me kitni age thi? girl: 97 boy: baap re! itne me to kisi gareeb k 2no bacche pass ho jate !!",
#     "importance of percentage boy tere 12th me kitne percentage the? girl 97 b baap re itne me to kisi gareeb k 2 bache pass ho jate",
# ]

ds = ds.filter(lambda x: not x["v2"].startswith("import"))
print("after filtering:", len(ds["train"])) # + len(ds["validation"]) + len(ds["test"]))
# ds = concatenate_datasets([ds["train"], ds["validation"], ds["test"]])
ds = ds["train"]


ds.to_csv("merged_spam_2.csv", index=False)

df = pd.read_csv("merged_spam_2.csv")
print(df)

# The dataset is composed of messages labeled by ham or spam, merged from three data sources:

# SMS Spam Collection https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
# Telegram Spam Ham https://huggingface.co/datasets/thehamkercat/telegram-spam-ham/tree/main
# Enron Spam: https://huggingface.co/datasets/SetFit/enron_spam/tree/main (only used message column and labels)
