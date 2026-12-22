"""Validate included baseline dataset and print quality evidence."""

from src.data.ingestion import load

if __name__ == "__main__":
    _, _, quality = load()
    print(quality)
