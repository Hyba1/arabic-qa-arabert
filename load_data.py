from datasets import load_dataset

dataset = load_dataset("Mostafa3zazi/Arabic_SQuAD")

print(dataset)

sample = dataset["train"][0]

print("\nQUESTION:")
print(sample["question"])

print("\nCONTEXT:")
print(sample["context"][:200])

print("\nANSWER:")
print(sample["text"])


dataset.save_to_disk("arabic_squad")
print("Dataset sauvegardée sur le PC")
