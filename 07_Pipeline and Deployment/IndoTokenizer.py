import re
from nltk.tokenize import word_tokenize


class IndoTokenizer:
    def __init__(self, slangs, stopwordsList, stemmer, minLength=3):
        self.slangs = slangs
        self.stopwordsList = set(stopwordsList)
        self.stemmer = stemmer
        self.minLength = minLength

    def __call__(self, text):
        text = re.sub(r'\d+', ' ', text)
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        words = word_tokenize(text)

        preprocessedWord = []
        for word in words:
            word = self.slangs.get(word, word)

            if word in self.stopwordsList:
                continue

            stemmedWord = self.stemmer.stem(word)

            if stemmedWord not in self.stopwordsList and len(stemmedWord) >= self.minLength:
                preprocessedWord.append(stemmedWord)

        return preprocessedWord