import re
import json

import joblib
import nltk
import pandas as pd
import streamlit as st

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

@st.cache_resource
def nltkSetup():
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')


@st.cache_resource
def loadPipeline():
    pipeline = joblib.load('pipelineMulti.joblib')
    return pipeline, 'indoBertDirectory'


@st.cache_resource
def loadSlangs():
    with open('slangs.json', 'r') as file:
        return json.load(file)


@st.cache_resource
def loadStemmer():
    return StemmerFactory().create_stemmer()

nltkSetup()
slangs = loadSlangs()
stemmer = loadStemmer()
stopwordsSet = set(stopwords.words('indonesian'))

forbiddenColumns = ['userName', 'score', 'at']

def indoTokenizer(text):
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = word_tokenize(text)

    preprocessedWord = []
    for word in words:
        word = slangs.get(word, word)
        stemmedWord = stemmer.stem(word)
        preprocessedWord.append(stemmedWord)

    return preprocessedWord

def showTopicModelingResults(topicResults):
    st.markdown('# 🚨 Permasalahan pada Aplikasi Transjakarta 🚨')

    for i in range(3):
        st.markdown(f"<h2>{i+1}. {topicResults.loc[i, 'summary']}</h2>", unsafe_allow_html=True)
        st.caption("Persentase keluhan dari total ulasan: %.2f" %(topicResults.loc[i, 'documentPercentage']) + f"% ({topicResults.loc[i, 'documentCount']}/{topicResults['documentCount'].sum()} Ulasan)", unsafe_allow_html=True)
        st.caption(f"**Kata Kunci:** {topicResults.loc[i, 'keyword']}")

    for i in range(3, len(topicResults)):
        st.markdown(f"<h4>{i+1}. {topicResults.loc[i, 'summary']}</h4>", unsafe_allow_html=True)
        st.caption("Persentase keluhan dari total ulasan: %.2f" %(topicResults.loc[i, 'documentPercentage']) + f"% ({topicResults.loc[i, 'documentCount']}/{topicResults['documentCount'].sum()} Ulasan)", unsafe_allow_html=True)
        st.caption(f"**Kata Kunci:** {topicResults.loc[i, 'keyword']}")

    
def main():
    st.set_page_config(page_title='Prioritas Perbaikan Fitur Aplikasi TJ: Transjakarta', layout='wide')
    st.title('Prioritas Perbaikan Fitur Aplikasi TJ: Transjakarta')

    pipeline, bertDirectory = loadPipeline()

    pipeline.named_steps['Classification'].model_dir = bertDirectory
    pipeline.named_steps['Topic Modeling'].model_path = './fastopicFinetunedMulti.zip'
    pipeline.named_steps['LLM Summarization'].model_name = 'mlx-community/Qwen2.5-14B-Instruct-4bit'

    if 'topicResults' not in st.session_state:
        st.session_state.topicResults = None

    inputData, outputData = st.columns([2, 4], border=True)

    with inputData:
        data = st.file_uploader('Unggah File CSV', type='csv')
        st.caption('File berisi ulasan aplikasi TJ: Transjakarta yang akan di analisa')
        column = st.text_input('Nama Kolom', value='content')
        st.caption('Nama kolom yang berisi ulasan dalam file.')

        if st.button('Analisa File'):
            if data is None:
                st.error('Unggah sebuah file.')
                return

            df = pd.read_csv(data)

            if column not in df.columns:
                st.error('Kolom tidak ditemukan, periksa kembali.')
                return
            elif column in forbiddenColumns:
                st.error('Kolom tidak berisi ulasan, periksa kembali.')
                return

            with st.spinner('Running topic modeling...'):
                pipeline.named_steps['Preprocess Classification'].column = column
                pipeline.named_steps['Classification'].column = column
                st.session_state.topicResults = pipeline.fit_transform(df)

    with outputData:
        if (st.session_state.topicResults is None):
            st.markdown(f"<h2> 📁 Unggah File untuk Mulai Menganalisa</h2>", unsafe_allow_html=True)
        else:
            showTopicModelingResults(st.session_state.topicResults)


if __name__ == '__main__':
    main()