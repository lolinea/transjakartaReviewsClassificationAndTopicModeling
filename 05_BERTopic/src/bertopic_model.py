from bertopic import BERTopic
from hdbscan import HDBSCAN
from umap import UMAP
from sklearn.feature_extraction.text import CountVectorizer

def build_bertopic_model(embedding_model,
                         umap_params: dict,
                         hdbscan_params: dict,
                         vectorizer_params: dict,
                         nr_topics: int | str | None = 10,
                         top_n_words: int = 15,
                         random_state: int = 42) -> BERTopic:
    """
    Build a BERTopic model.
    """

    umap_model = UMAP(**umap_params,
                      random_state=random_state)

    hdbscan_model = HDBSCAN(**hdbscan_params,
                            prediction_data=True)

    vectorizer_model = CountVectorizer(**vectorizer_params)

    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        nr_topics=nr_topics,
        top_n_words=top_n_words,
        verbose=True
    )

    return topic_model
    