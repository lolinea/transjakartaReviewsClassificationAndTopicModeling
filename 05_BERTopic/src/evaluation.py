import numpy as np
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from topmost import eva

def tokenize_documents(documents, vectorizer):
    """
    Tokenize documents using the provided vectorizer.
    """

    analyzer = vectorizer.build_analyzer()

    return [analyzer(doc) for doc in documents]

def get_topic_words(topic_model, top_n_words=15):
    """
    Extract the top words for each non-outlier topic in the BERTopic model.
    """

    topic_words = []

    for topic_id in topic_model.get_topics():
        if topic_id == -1:
            continue  # Skip outlier topic

        words = [word for word, score in topic_model.get_topic(topic_id)[:top_n_words]]
        topic_words.append(words)

    return topic_words

def calculate_cv_coherence(
        tokenized_docs,
        topic_words
):
    """
    Calculate Gensim C_v coherence
    """

    dictionary = Dictionary(tokenized_docs)

    coherence_model = CoherenceModel(
        topics=topic_words,
        texts=tokenized_docs,
        dictionary=dictionary,
        coherence="c_v"
    )

    return coherence_model.get_coherence()

def calculate_topic_diversity(topic_words):
    """
    Calculate topic diversity
    """

    unique_words = {word for topic in topic_words for word in topic}
    total_words = sum(len(topic) for topic in topic_words)

    return len(unique_words) / total_words if total_words > 0 else 0

def calculate_topmost_score(
        documents,
        tokenized_docs,
        topic_words
):
    """
    Calculate Topmost TC, TD, Quality score
    """

    space_strings = [" ".join(words) for words in topic_words]

    td_score = eva._diversity(space_strings)
    gensim_dict = Dictionary(tokenized_docs)
    tc_score = eva._coherence(documents,
                              list(gensim_dict.token2id.keys()),
                              space_strings)

    quality_score = tc_score * td_score

    return {
        "tc": tc_score,
        "td": td_score,
        "quality": quality_score
    }

def calculate_outlier_percentage(topics):
    """
    Calculate the percentage of outlier topics (-1) in the topic assignments.
    """

    total_docs = len(topics)
    outlier_docs = np.sum(np.array(topics) == -1)

    return (outlier_docs / total_docs) * 100 if total_docs > 0 else 0

def evaluate_bertopic(
        topic_model,
        documents,
        topics,
        top_n_words=15
):
    """
    Run the complete BERTopic evaluation pipeline

    Returns: dictionary containing all evaluation metrics
    """

    vectorizer = topic_model.vectorizer_model

    tokenized_docs = tokenize_documents(documents, vectorizer)
    topic_words = get_topic_words(topic_model, top_n_words)

    cv_coherence = calculate_cv_coherence(tokenized_docs, topic_words)
    topic_diversity = calculate_topic_diversity(topic_words)
    topmost_scores = calculate_topmost_score(documents, tokenized_docs, topic_words)
    outlier_percentage = calculate_outlier_percentage(topics)

    return {
        "cv_coherence": cv_coherence,
        "topic_diversity": topic_diversity,
        "topmost_tc": topmost_scores["tc"],
        "topmost_td": topmost_scores["td"],
        "topmost_quality": topmost_scores["quality"],
        "outlier_percentage": outlier_percentage,
        "num_topics": len(topic_words),
        "top_n_words": top_n_words
    }
