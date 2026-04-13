"""this is the second part of our model with the use of DistilBERT transformer +
   pythorch for more detailed classification of text in their corresponding labels
   and this was made by group 32 comprised of:
   Miruna Lungu (S5882206)
   Andrejs Tupikins (S5607442)
   Prayer Aguebor (S5901782)
"""

import torch as pt
import os
from datasets import load_dataset
from transformers import DistilBertTokenizer
from transformers import DistilBertForSequenceClassification, get_scheduler
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
target_names = ["sadness", "joy", "love", "anger", "fear", "surprise"]
ds = load_dataset("dair-ai/emotion", "split")

train_ds = ds["train"]
val_ds = ds["validation"]
test_ds = ds["test"]
X_train = list(train_ds["text"])
y_train = list(train_ds["label"])
X_val = list(val_ds["text"])
y_val = list(val_ds["label"])
X_test = list(test_ds["text"])
y_test = list(test_ds["label"])
y_train = pt.tensor(y_train, dtype=pt.long)
y_val = pt.tensor(y_val, dtype=pt.long)
y_test = pt.tensor(y_test, dtype=pt.long)
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

train_code = tokenizer(X_train, truncation=True, padding=True, return_tensors="pt")
val_code = tokenizer(X_val, truncation=True, padding=True, return_tensors="pt")
input_ids_train = train_code["input_ids"].clone()
attention_mask_train = train_code["attention_mask"].clone()
labels_train = y_train.clone()

input_ids_val = val_code["input_ids"].clone()
attention_mask_val = val_code["attention_mask"].clone()
labels_val = y_val.clone()

train_dataset = TensorDataset(input_ids_train, attention_mask_train, labels_train)
val_dataset = TensorDataset(input_ids_val, attention_mask_val, labels_val)

train_data = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

save_dir_bert = "saved_models"
device = pt.device("cuda" if pt.cuda.is_available() else "cpu")

if os.path.isdir(save_dir_bert):
    tokenizer_FT = DistilBertTokenizer.from_pretrained(save_dir_bert)
    model_FT = DistilBertForSequenceClassification.from_pretrained(save_dir_bert).to(device)
else:
    print("Training model...")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=6
    ).to(device)

    optimizer = pt.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)

    num_train_epochs = 5
    num_training_steps = num_train_epochs * len(train_data)

    class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train.cpu().numpy()),
    y=y_train.cpu().numpy()
    )

    class_weights = pt.tensor(class_weights, dtype=pt.float).to(device)

    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=500,
        num_training_steps=num_training_steps,
    )

    loss_fn = pt.nn.CrossEntropyLoss(weight = class_weights)

    for epoch in range(num_train_epochs):
        model.train()
        for batch in train_data:
            optimizer.zero_grad()
            input_ids, attention_mask, labels = [x.to(device) for x in batch]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, labels)

            loss.backward()
            optimizer.step()
            scheduler.step()

        print(f"Epoch {epoch + 1} completed")

    model.eval()
    model.save_pretrained(save_dir_bert)
    tokenizer.save_pretrained(save_dir_bert)

    tokenizer_FT = DistilBertTokenizer.from_pretrained(save_dir_bert)
    model_FT = DistilBertForSequenceClassification.from_pretrained(save_dir_bert).to(device)

model_FT.eval()  # set model to evaluation mode

all_preds = []
all_labels = []

with pt.no_grad():  # no gradient computation needed
    for batch in val_loader:
        input_ids, attention_mask, labels = [x.to(device) for x in batch]

        outputs = model_FT(input_ids=input_ids, attention_mask=attention_mask)

        # Get predicted class indices
        preds = pt.argmax(outputs.logits, dim=1)

        all_preds.append(preds.cpu())  # move to CPU
        all_labels.append(labels.cpu())  # move to CPU

# Concatenate all batches
val_preds = pt.cat(all_preds).numpy()
y_val_np = pt.cat(all_labels).numpy()

print(classification_report(y_val_np, val_preds, target_names=target_names, digits=4))

"""testing accuracy of the fine tuned model on test data split"""
test_code = tokenizer_FT(X_test, truncation=True, padding=True, return_tensors="pt")
labels_test = y_test.clone()

test_dataset = TensorDataset(
    test_code["input_ids"], test_code["attention_mask"], labels_test
)

test_loader = DataLoader(test_dataset, batch_size=32)
model_FT.eval()
device = pt.device("cuda" if pt.cuda.is_available() else "cpu")
model_FT.to(device)

correct = 0
total = 0

with pt.no_grad():
    for batch in test_loader:
        input_ids = batch[0].to(device)
        attention_mask = batch[1].to(device)
        labels = batch[2].to(device)

        outputs = model_FT(input_ids=input_ids, attention_mask=attention_mask)
        predictions = pt.argmax(outputs.logits, dim=-1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total
print(f"Test Accuracy: {accuracy:.4f}")

model_FT.eval()  # set model to evaluation mode

all_preds = []
all_labels = []

with pt.no_grad(): 
    for batch in test_loader:
        input_ids, attention_mask, labels = [x.to(device) for x in batch]

        outputs = model_FT(input_ids=input_ids, attention_mask=attention_mask)
        preds = pt.argmax(outputs.logits, dim=1)

        all_preds.append(preds.cpu()) 
        all_labels.append(labels.cpu())

# Concatenate all batches
test_preds = pt.cat(all_preds).numpy()
y_test_np = pt.cat(all_labels).numpy()


ConfusionMatrixDisplay.from_predictions(
    y_test_np, test_preds, display_labels=target_names, cmap="Blues"
)

sentences = [
    "She was sad when she heard the news.",
    "today is a sad day for the johnson family.",
    "He jumped with joy when he won the prize.",
    "Their laughter filled the room with joy.",
    "i think she likes me back",
    "The painting was of a sunny beach side and it was lovely.",
    "His anger was evident after the argument.",
    "She slammed the door in anger.",
    "A sudden fear gripped him in the dark alley.",
    "She hesitated, paralyzed by fear.",
    "i was so surprised when she told me she won the lottery",
    "The unexpected visitor caused a moment of surprise.",
]

my_input = tokenizer_FT(sentences, return_tensors="pt", padding=True, truncation=True)

device = next(model_FT.parameters()).device 
my_input = {k: v.to(device) for k, v in my_input.items()}

model_FT.eval()
with pt.no_grad():
    outputs = model_FT(**my_input)
    logits = outputs.logits

predictions = pt.argmax(logits, dim=-1)  
predictions = predictions.tolist()

predicted_labels = [target_names[i] for i in predictions]

for sentence, label in zip(sentences, predicted_labels):
    print(f'Sentence: "{sentence}"\nPredicted emotion: {label}\n')
