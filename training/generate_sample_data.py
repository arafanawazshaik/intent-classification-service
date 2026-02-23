"""
Generate Training Data from Seed Examples.
Augments the base intent examples with variations to create
a realistic training dataset for model training.
"""

import json
import random
import os

# Augmentation templates - prefixes and suffixes customers commonly add
PREFIXES = [
    "", "Hi, ", "Hello, ", "Hey, ", "Um, ", "So, ", "Yeah, ",
    "Look, ", "Listen, ", "Okay so ", "I need help, ",
    "Can someone help me? ", "Please help, ", "I'm calling because ",
    "I need to talk to someone about this, ", "I have a problem, ",
]

SUFFIXES = [
    "", ".", "!", " please", " thanks", " thank you",
    " can you help", " what do I do", " this is urgent",
    " I need this resolved", " ASAP", " right away",
    " I've been dealing with this for days",
    " and I'm really frustrated",
    " and nobody seems to be able to help",
]

# Typo simulation
TYPO_MAP = {
    "internet": ["intenet", "internt", "internett"],
    "service": ["servce", "serivce", "servise"],
    "payment": ["payemnt", "paymnet", "payement"],
    "account": ["acount", "acccount", "acconut"],
    "cancel": ["cancle", "cancell", "cansel"],
    "phone": ["phon", "fone", "pbone"],
    "charge": ["chrge", "chrage", "chareg"],
    "network": ["netwok", "netwerk", "nework"],
    "device": ["devie", "devcie", "divice"],
    "upgrade": ["upgarde", "updgrade", "upgraed"],
}


def add_typo(text, probability=0.15):
    """Randomly introduce a typo into the text."""
    if random.random() > probability:
        return text

    words = text.split()
    for i, word in enumerate(words):
        lower_word = word.lower()
        if lower_word in TYPO_MAP:
            typo = random.choice(TYPO_MAP[lower_word])
            # Preserve original case
            if word[0].isupper():
                typo = typo.capitalize()
            words[i] = typo
            break
    return " ".join(words)


def augment_example(text, num_augments=5):
    """Generate augmented variations of a single example."""
    variations = [text]  # Always include original

    for _ in range(num_augments):
        prefix = random.choice(PREFIXES)
        suffix = random.choice(SUFFIXES)
        variation = f"{prefix}{text}{suffix}"

        # Random case changes
        r = random.random()
        if r < 0.1:
            variation = variation.upper()
        elif r < 0.2:
            variation = variation.lower()

        # Random typos
        variation = add_typo(variation)

        variations.append(variation.strip())

    return variations


def generate_dataset(input_path, output_dir, train_ratio=0.8, augments_per_example=8):
    """
    Generate train and test datasets from seed examples.

    Args:
        input_path: Path to intents.json seed file.
        output_dir: Directory to write train.jsonl and test.jsonl.
        train_ratio: Fraction of data for training.
        augments_per_example: Number of augmented copies per seed example.
    """
    # Load seed data
    with open(input_path, "r") as f:
        data = json.load(f)

    all_examples = []

    for intent in data["intents"]:
        label = intent["label"]
        for example in intent["examples"]:
            # Generate augmented variations
            variations = augment_example(example, num_augments=augments_per_example)
            for variation in variations:
                all_examples.append({
                    "text": variation,
                    "intent": label,
                })

    # Shuffle
    random.seed(42)
    random.shuffle(all_examples)

    # Split train/test
    split_idx = int(len(all_examples) * train_ratio)
    train_data = all_examples[:split_idx]
    test_data = all_examples[split_idx:]

    # Write JSONL files
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train.jsonl")
    with open(train_path, "w") as f:
        for example in train_data:
            f.write(json.dumps(example) + "\n")

    test_path = os.path.join(output_dir, "test.jsonl")
    with open(test_path, "w") as f:
        for example in test_data:
            f.write(json.dumps(example) + "\n")

    print(f"Generated {len(all_examples)} total examples")
    print(f"  Training: {len(train_data)} examples → {train_path}")
    print(f"  Testing:  {len(test_data)} examples → {test_path}")
    print(f"\nIntent distribution:")
    for intent in data["intents"]:
        label = intent["label"]
        count = sum(1 for ex in all_examples if ex["intent"] == label)
        print(f"  {label}: {count}")

    return train_path, test_path


if __name__ == "__main__":
    generate_dataset(
        input_path="data/sample/intents.json",
        output_dir="data",
        train_ratio=0.8,
        augments_per_example=8,
    )