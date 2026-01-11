from datasets import load_dataset

# Charger la dataset
dataset = load_dataset("Mostafa3zazi/Arabic_SQuAD")

train_data = dataset["train"]

print("Colonnes :", train_data.column_names)
print("Nombre d'exemples :", len(train_data))

# Vérifier quelques exemples
for i in range(3):
    sample = train_data[i]
    print("\n--- Exemple", i, "---")
    print("Question :", sample["question"])
    print("Réponse :", sample["text"])
    print("Position début :", sample["answer_start"])
    print("Extrait du contexte :")
    print(sample["context"][sample["answer_start"]: sample["answer_start"] + len(sample["text"])])
