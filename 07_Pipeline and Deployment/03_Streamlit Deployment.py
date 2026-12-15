import re
import json

import joblib
import nltk
import pandas as pd
import streamlit as st

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

tempDf = pd.DataFrame({'content' : [
    'Baru berapa hari di pakai sudah error, kacaw 🫠', 'Smoga apk ini sukses dan berkualitas serta bermanfaat 🙏👍',
    'aplikasi nya praktis bikin pengguna nya sangat nyaman apalagi pelayanan yang cepat' ,'Aplikasinya gampang', 
    'Sering force close saat mau beli tiket harus di ulang bisa 2 atau 3 kali.',
    'Bus Metrotrans SH1 (SOETTA - KALIDERES) sering tidak update posisi Bus nya, Rute bus nya sering tidak sesuai jalur dan berpindah pindah, Tolong di update supaya lebih Akurat, Terimakasih',
    'Aplikasinya oke dan sangat membantu buat cek rute TransJakarta. Jadi nggak perlu bingung nunggu bus. Semoga kedepannya makin ditingkatkan lagi fiturnya.',
    'Alhamdulillah ada transportasi yang nyaman, murah bagi masyarakat. Terima kasih. Jazakumullah Khoir.🙏🏻👍🏻❤️',
    'Good apply',
    'tidak bisa daftar, internal server error']})
csvBytes = tempDf.to_csv(index=False).encode("utf-8")

@st.cache_resource
def nltkSetup():
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')


@st.cache_resource
def loadPipeline():
    pipeline = joblib.load('altMulti.joblib')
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
    st.markdown("<h1 style='margin-bottom: 0.75rem;'> 🚨 Permasalahan pada Aplikasi Transjakarta 🚨 </h1>", unsafe_allow_html=True)

    totalDocs = topicResults['documentCount'].sum()

    for i in range(len(topicResults)): 
        percent = topicResults.loc[i, 'documentPercentage']
        summary = f"{i+1}. {topicResults.loc[i, 'summary']}"
        percentage = f"{percent:.2f}%"
        count = f"{topicResults.loc[i, 'documentCount']}/{totalDocs} Ulasan"
        keywords = f"{topicResults.loc[i, 'keyword']}"

        badge = (
            """<span style = "background-color: #B60000; 
                           color: white; 
                           font-size: 1rem;
                           padding: 2px 6px; 
                           border-radius: 4px; 
                           vertical-align: middle;
                           margin-left: 6px;"> URGENT </span>
            """
        )


        if ( percent > 40 and i < 3):
            # st.markdown(f"## :red[{summary}] :red-badge[URGENT]")

            st.markdown(f"""
                <div style="margin-bottom: 1.25rem; padding-bottom: 0.9rem;">
                    <div style="color: #fb7c7e; font-size: 2rem; line-height: 1.3;"> 
                    <strong> {summary} {badge} </strong> </div>
                    <div style="font-size: 1.5rem;"> 
                    Persentase keluhan dari total ulasan: <strong>{percentage}</strong> ({count}) </div>
                    <div style="font-size:1rem; opacity: 0.7;">
                        <strong> Kata Kunci: </strong> {keywords} </div>
                </div>
            """, unsafe_allow_html=True)
        elif (i < 3):
        #     st.markdown(f"## :red[{summary_text}]")
            st.markdown(f"""
                <div style="margin-bottom: 1.25rem; padding-bottom: 0.9rem;">
                    <div style="color: #fb7c7e; font-size: 2rem; line-height: 1.3;"> 
                    <strong> {summary} </strong> </div>
                    <div style="font-size: 1.5rem;"> 
                    Persentase keluhan dari total ulasan: <strong>{percentage}</strong> ({count}) </div>
                    <div style="font-size:1rem; opacity: 0.7;">
                        <strong> Kata Kunci: </strong> {keywords} </div>
                </div>
            """, unsafe_allow_html=True)
        else:
        #     st.markdown(f"## {summary_text}")
            st.markdown(f"""
                <div style="margin-bottom: 1.25rem; padding-bottom: 0.9rem;">
                    <div style="font-size: 2rem; line-height: 1.3;"> 
                    <strong> {summary} </strong> </div>
                    <div style="font-size: 1.5rem;"> 
                    Persentase keluhan dari total ulasan: <strong>{percentage}</strong> ({count}) </div>
                    <div style="font-size:1rem; opacity: 0.7;">
                        <strong> Kata Kunci: </strong> {keywords} </div>
                </div>
            """, unsafe_allow_html=True)

        with st.expander("Lihat semua ulasan"):
            reviewDf = pd.DataFrame({'Ulasan': topicResults.loc[i, 'reviews']})
            st.dataframe(reviewDf, hide_index=True)

        # st.markdown(f"### Persentase keluhan dari total ulasan: {topicResults.loc[i, 'documentPercentage']:.2f}% ({topicResults.loc[i, 'documentCount']}/{topicResults['documentCount'].sum()} Ulasan)")
        # st.caption(f"**Kata Kunci:** ")
    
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
        st.caption('File berisi ulasan aplikasi TJ: Transjakarta yang akan di analisa. Pastikan kolom ulasan bernama \'content\' dan sesuai dengan template.')

        if st.button('Analisa File'):
            st.session_state.topicResults = None
            if data is None:
                st.error('Unggah sebuah file.')
            else:
                df = pd.read_csv(data)
                column = 'content'

                if (column not in df.columns):
                    st.error('Tidak ditemukan kolom \'content\', pastikan data sesuai dengan format')
                else:
                    with st.spinner('Running topic modeling...'):
                        pipeline.named_steps['Preprocess Classification'].column = column
                        pipeline.named_steps['Classification'].column = column
                        st.session_state.topicResults = pipeline.fit_transform(df)

        st.divider()

        st.markdown(f"""
            File ulasan <strong> harus </strong> memiliki kolom bernama <strong><i> content </i></strong> yang berisi ulasan dari aplikasi TJ: Transjakarta. Contoh <i> Template </i>:
        """, unsafe_allow_html=True)

        st.image("https://cdn.discordapp.com/attachments/807597492941881354/1572798388267647076/Screenshot_2026-11-19_at_09.18.44.png?ex=6affae24&is=6afe5ca4&hm=37cbdbf2eb32f0b7733fda27599af8b1616f04b7abdb0d095e212136c775b042&")

        st.download_button(
            label="Unduh Template File CSV",
            data=csvBytes,
            file_name="FileTemplate.csv",
            mime="text/csv",
        )

    with outputData:
        if (st.session_state.topicResults is None):
            st.markdown(f"<h2> 📁 Unggah File untuk Mulai Menganalisa</h2>", unsafe_allow_html=True)
        else:
            showTopicModelingResults(st.session_state.topicResults)


if __name__ == '__main__':
    main()