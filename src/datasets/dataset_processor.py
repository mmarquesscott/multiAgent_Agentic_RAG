import pandas as pd


class DatasetProcessor:
    """Load datasets and convert rows into text."""

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load_dataset(self):
        if self.file_path.endswith(".csv"):
            return pd.read_csv(self.file_path)

        elif self.file_path.endswith(".xlsx"):
            return pd.read_excel(self.file_path)

        elif self.file_path.endswith(".json"):
            return pd.read_json(self.file_path)

        else:
            raise ValueError(
                f"Unsupported dataset format: {self.file_path}"
            )

    def process_dataset(self, max_rows: int = None):
        df = self.load_dataset()

        if max_rows is not None:
            df = df.head(max_rows)

        pages = []

        for idx, row in df.iterrows():

            text = "\n".join(
                [
                    f"{col}: {value}"
                    for col, value in row.items()
                    if pd.notna(value)
                ]
            )

            pages.append(
                {
                    "content": text,
                    "source": self.file_path,
                    "page_number": idx,
                }
            )

        return pages