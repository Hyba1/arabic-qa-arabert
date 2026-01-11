from datasets import load_dataset
from transformers import AutoTokenizer

# Charger la dataset
dataset = load_dataset("Mostafa3zazi/Arabic_SQuAD")

# Charger le tokenizer AraBERT
tokenizer = AutoTokenizer.from_pretrained(
    "aubmindlab/bert-base-arabert"
)

MAX_LENGTH = 512

def preprocess_function(examples):
    questions = [q.strip() for q in examples["question"]]

    tokenized = tokenizer(
        questions,
        examples["context"],
        max_length=MAX_LENGTH,
        truncation="only_second",
        padding="max_length",
        return_offsets_mapping=True
    )

    offset_mapping = tokenized.pop("offset_mapping")

    start_positions = []
    end_positions = []

    for i, offsets in enumerate(offset_mapping):
        answer_start = examples["answer_start"][i]
        answer_text = examples["text"][i]
        answer_end = answer_start + len(answer_text)

        sequence_ids = tokenized.sequence_ids(i)

        # Trouver la partie contexte
        context_start = sequence_ids.index(1)
        context_end = len(sequence_ids) - 1 - sequence_ids[::-1].index(1)

        start_pos = 0
        end_pos = 0

        for idx in range(context_start, context_end):
            if offsets[idx][0] <= answer_start < offsets[idx][1]:
                start_pos = idx
            if offsets[idx][0] < answer_end <= offsets[idx][1]:
                end_pos = idx

        start_positions.append(start_pos)
        end_positions.append(end_pos)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions

    return tokenized


tokenized_dataset = dataset["train"].map(
    preprocess_function,
    batched=True,
    remove_columns=dataset["train"].column_names
)

print(tokenized_dataset)

tokenized_dataset.save_to_disk(
    "data/processed/arabic_squad_arabert"
)

print("Processed dataset saved")

