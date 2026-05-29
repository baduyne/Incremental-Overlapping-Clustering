from typing import List, Union

from langchain_text_splitters import RecursiveCharacterTextSplitter
import pandas as pd

def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
    chunks = splitter.split_text(text)
    return chunks

def preprocessing(
    self,
    df: Union[pd.DataFrame, pd.Series],
    columns: Union[List[str], str],
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    if isinstance(columns, str):
        columns = [columns]

    if isinstance(df, pd.Series):
        df = df.to_frame()

    all_chunks = []

    for _, row in df.iterrows():
        combined_text = " ".join([str(row[col]) for col in columns])
        chunks = self.chunk_text(combined_text, chunk_size, chunk_overlap)
        all_chunks.extend(chunks)

    return all_chunks

