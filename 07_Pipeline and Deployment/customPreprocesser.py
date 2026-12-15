import torch
import re

import pandas as pd
import numpy as np

from tqdm import tqdm
from sklearn.base import TransformerMixin, BaseEstimator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, Dataset
from mlx_lm import load, generate

from fastopic import FASTopic


class RemoveNullAndDupe(BaseEstimator, TransformerMixin):
    def fit(self, x, y=None):
        return self

    def transform(self, x):
        df = x.dropna(axis=0).reset_index(drop=True)
        df = df.drop_duplicates().reset_index(drop=True)
        return df

class TextPreprocess(BaseEstimator, TransformerMixin):
    def __init__(self):
        self = self

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        x = x.copy()
        x['preprocessedContent'] = x['content'].apply(self.cleanText)
        return x

    def cleanText(self, text: str) -> str: 
        text = re.sub(r'@\w+|#\w+', '', text) 
        text = re.sub(r'([a-zA-Z])\1{2,}', r'\1', text)
        text = re.sub(r'\s+', ' ', text).strip()

        return text

class DatasetUnlabeledMaker(Dataset):
    def __init__(self, texts, tokenizer):
        self.texts = list(texts)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, index):
        text = self.texts[index]

        tokenized = self.tokenizer(str(text), 
                                padding='max_length', 
                                truncation=True, 
                                max_length=128, 
                                return_tensors='pt')
        
        return {
            'input_ids' : tokenized['input_ids'].squeeze(0), 
            'attention_mask' : tokenized['attention_mask'].squeeze(0), 
            'token_type_ids' : tokenized['token_type_ids'].squeeze(0)
        }

class IndoBERTClassifier(BaseEstimator, TransformerMixin):
    def __init__(
            self,
            classificationModel: str, 
            column: str = 'content', 
            maxLength: int = 128, 
            device: str = None, 
            batchSize: int = 16
    ): 
        self.classificationModel = classificationModel
        self.column = column
        self.maxLength = maxLength
        self.device = device or (
            'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
        self.batchSize = batchSize

        self.reverseEncoding = {
            0 : 'negative', 
            1 : 'nonNegative'
        }

        self.tokenizer = AutoTokenizer.from_pretrained(classificationModel)
        self.model = AutoModelForSequenceClassification.from_pretrained(classificationModel).to(self.device)
        self.model.eval()

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        labeledData = self.IndoBert(x)
        newDf = x.copy()
        newDf['label'] = labeledData

        outputDf = newDf[['content', 'preprocessedContent', 'label']].copy()
        outputDf = outputDf[outputDf['label'] == 'negative'].copy().reset_index(drop=True)

        return outputDf

    def IndoBert(self, x):
        dataset = DatasetUnlabeledMaker(x[self.column], self.tokenizer)
        loader = DataLoader(dataset, batch_size = self.batchSize)

        labeledData = []
        with torch.no_grad():
            for input in tqdm(loader):
                mask = input['attention_mask'].to(self.device)
                inputId = input['input_ids'].to(self.device)
                tokenTypeIds = input['token_type_ids'].to(self.device)
                output = self.model(inputId, mask, tokenTypeIds)
    
                logits = output.logits
                preds = logits.argmax(dim=1)
                
                labeledData.extend(preds.cpu().numpy())

        labeledData = [self.reverseEncoding[pred] for pred in labeledData]
        return labeledData

class TopicModeling(BaseEstimator, TransformerMixin):
    def __init__(self, topicModelingModel):
        self.topicModelingModel = topicModelingModel
        self.model = FASTopic.from_pretrained(self.topicModelingModel)
    
    def fit(self, x, y=None):
        return self

    def transform(self, x):
        dataset = x['preprocessedContent']
        datasetInput = dataset.tolist()

        result = self.model.transform(datasetInput)
        k = result.shape[1]

        topWordsList = [[word for word, _ in self.model.get_topic(i, num_top_words=5)] for i in range(k)]
        
        return self.model, topWordsList, result, x['content'].tolist()

class SummarizationLLM(BaseEstimator, TransformerMixin):
    def __init__(self, llmModel):
        self.llmModel = llmModel
        self.model, self.tokenizer = load(self.llmModel)

    def dfPreparation(self, x):
        model, topWordsList, docTopicDist, reviews = x

        if hasattr(docTopicDist, 'cpu'):
            docTopicDist = docTopicDist.cpu().numpy()

        if hasattr(docTopicDist, 'toarray'):
            docTopicDist = docTopicDist.toarray()

        if hasattr(docTopicDist, 'detach'):
            docTopicDist = docTopicDist.detach().cpu().numpy()

        k = docTopicDist.shape[1]

        topicLabels = [", ".join([w for w, _ in model.get_topic(i, num_top_words=5)])
            for i in range(k)]
        topicWeights = docTopicDist.mean(axis=0)
        dominantTopics = np.argmax(docTopicDist, axis=1)

        docCounts = [np.sum(dominantTopics == i) for i in range(k)]
        docPercentages = [(count / len(docTopicDist)) * 100 for count in docCounts]

        topicDf = pd.DataFrame(
            {
                'topic' : topicLabels,
                'weight' : topicWeights, 
                'documentCount' : docCounts, 
                'documentPercentage' : docPercentages, 
                'reviews' : [[text for text, topic in zip(reviews, dominantTopics) if topic == i] for i in range(k)]
            }
        )

        topicDf = topicDf.sort_values(by=['documentPercentage', 'weight'], ascending=False).reset_index(drop=True)

        return k, topicDf

    def summarize(self, key):
        messages = [
                {
                    'role': 'system',
                    'content': (
                        'Buatkan rangkuman singkat (maksimal 5 kata) dari kata kunci yang diberikan. Data berupa ulasan negatif atau keluhan pengguna aplikasi Transjakarta, sehingga hasil rangkuman harus selalu menunjukkan masalah. Berikan judul berupa nama topik saja, tanpa tanda petik dan tanpa kata \'Judul:\' di awal.'
                    ),
                },
                {'role': 'user', 'content': f'Kata kunci: {key}'}
        ]
    
        prompt = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt = True
        )
    
        response = generate(
            self.model, 
            self.tokenizer, 
            prompt=prompt, 
            max_tokens = 25,
            verbose=False
        )
    
        text = response.split('\n')
    
        return text[0]

    def fit(self, x, y=None):
        return self

    def transform(self, x):
        k, topicDf = self.dfPreparation(x)
        results = {}

        for i in range(k):
            key = topicDf.loc[i, 'topic']
            label = self.summarize(key)

            results[i] = {
                'summary' : label, 
                'keyword' : key, 
                'weight' : topicDf.loc[i, 'weight'], 
                'documentCount' : topicDf.loc[i, 'documentCount'], 
                'documentPercentage' : topicDf.loc[i, 'documentPercentage'], 
                'reviews' : topicDf.loc[i, 'reviews']
            }

        resultDf = pd.DataFrame(results).T

        return resultDf


