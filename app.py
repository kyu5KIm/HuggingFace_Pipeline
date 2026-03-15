import streamlit as st
import pandas as pd
import re
from transformers import pipeline

st.set_page_config(page_title="대화 기반 후속조치 시스템", layout="wide")

st.title("대화 기반 후속조치 시스템")
st.write("대화 내용을 입력하면 문장별로 유형, 담당자, 할 일, 기한을 추출합니다.")

@st.cache_resource
def load_models():
    zero_shot_clf = pipeline(
        "zero-shot-classification",
        model="pongjin/roberta_with_kornli"
    )
    return zero_shot_clf

zero_shot_clf = load_models()

labels = ["지시", "약속", "정보공유", "질문"]
thresholds = {
    "지시": 0.5,
    "약속": 0.4
}

def split_sentences(text: str):
    sentences = re.split(r'(?<=[.!?])\s+|\n+', text.strip())
    return [s.strip() for s in sentences if s.strip()]

def extract_person(sentence: str):
    m = re.match(r"^\s*([가-힣A-Za-z0-9]+)\s*:\s*", sentence)
    if m:
        return m.group(1)

    m = re.match(r"^\s*([가-힣A-Za-z0-9]+팀)\s*(은|는|이|가)", sentence)
    if m:
        return m.group(1)

    m = re.match(r"^\s*([가-힣A-Za-z0-9]+)(은|는|이|가)", sentence)
    if m:
        candidate = m.group(1)
        if candidate not in ["회의", "자료", "기능", "상황", "보고서", "결과"]:
            return candidate

    return None

def extract_deadline(sentence: str):
    patterns = [
        r'(다음 주 [가-힣]+요일? 전)',
        r'(다음 주 [가-힣]+요일?까지)',
        r'(이번 주 [가-힣]+요일?까지)',
        r'([가-힣0-9\s]+ 오전까지)',
        r'([가-힣0-9\s]+ 오후까지)',
        r'([가-힣0-9\s]+ 아침에)',
        r'([가-힣0-9\s]+까지)',
        r'([가-힣0-9\s]+전에)',
        r'(오늘 중으로)',
        r'(내일까지)'
    ]

    for pattern in patterns:
        m = re.search(pattern, sentence)
        if m:
            return m.group(1).strip()

    return None

def clean_task_from_sentence(sentence: str):
    s = re.sub(r"^\s*[가-힣A-Za-z0-9]+\s*:\s*", "", sentence)
    s = re.sub(
        r'(다음 주 [가-힣]+요일? 전|다음 주 [가-힣]+요일?까지|이번 주 [가-힣]+요일?까지|'
        r'[가-힣0-9\s]+오전까지|[가-힣0-9\s]+오후까지|[가-힣0-9\s]+까지|[가-힣0-9\s]+전에|'
        r'오늘 중으로|내일까지)',
        '',
        s
    )
    s = re.sub(
        r'(부탁드립니다|해주세요|공유해 주세요|공유하겠습니다|제출하겠습니다|정리하겠습니다|업로드하겠습니다|마치겠습니다)',
        '',
        s
    )
    s = s.strip(" .,")
    return s if s else None

def analyze_text(text: str):
    sentences = split_sentences(text)

    result = [
        zero_shot_clf(sentence, candidate_labels=labels)
        for sentence in sentences
    ]

    qa_targets = []
    for item in result:
        top_label = item["labels"][0]
        top_score = item["scores"][0]
        sentence = item["sequence"]

        if top_label in thresholds and top_score >= thresholds[top_label]:
            if not any(k in sentence for k in ["알겠습니다", "확인했습니다", "좋습니다"]):
                qa_targets.append({
                    "label": top_label,
                    "sentence": sentence,
                    "score": top_score
                })

    action_items = []
    for item in qa_targets:
        sentence = item["sentence"]
        who = extract_person(sentence)
        deadline = extract_deadline(sentence)
        what = clean_task_from_sentence(sentence)

        action_items.append({
            "문장": sentence,
            "유형": item["label"],
            "담당자": who,
            "할 일": what,
            "기한": deadline
        })

    return pd.DataFrame(action_items)

user_input = st.text_area("대화 내용을 입력하세요", value="", height=300, placeholder="여기에 대화 내용을 붙여넣으세요.")

if st.button("분석하기"):
    if not user_input.strip():
        st.warning("대화 내용을 입력해주세요.")
    else:
        df = analyze_text(user_input)

        st.subheader("분석 결과")
        if df.empty:
            st.warning("추출된 후속조치가 없습니다.")
        else:
            st.dataframe(df, use_container_width=True)
