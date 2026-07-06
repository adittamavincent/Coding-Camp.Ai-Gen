"""Reference snippets for fine-tuning notebook cells."""

INSTALL_CELL = """
!pip install -q -U pip
!pip install -q -r requirements.txt
"""

DATASET_PREVIEW_CELL = """
from datasets import load_dataset

dataset = load_dataset("Ichsan2895/alpaca-gpt4-indonesian", split="train")
print(dataset)
print(dataset.column_names)
print(dataset[0])
"""
