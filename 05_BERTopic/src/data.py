import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    """
    df = pd.read_csv(file_path)
    return df

def get_negative_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter and return negative reviews from the dataset.
    """
    negative_reviews = df[df['labels'] == 'negative'].copy().reset_index(drop=True)
    return negative_reviews