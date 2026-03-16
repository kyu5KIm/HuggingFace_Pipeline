import streamlit as st
import pandas as pd
import re
from transformers import pipeline

st.set_page_config(page_title="대화 기반 후속조치 시스템", layout="wide")

st.title("대화 기반 후속조치 시스템")
st.write("대화 내용을 입력하면 문장별로 유형, 담당자, 할 일, 기한을 추출합니다.")
st.write("예시 - 이름: 대화내용 형식으로 기입")

@st.cache_resource
def load_models():
    zero_shot_clf = pipeline(
        "zero-shot-classification",
        model="pongjin/roberta_with_kornli"
    )
    return zero_shot_clf

zero_shot_clf = load_models()

labels = ["지시", "약속", "정보공유", "질문"]

# 로컬 코드와 비슷하게 완화
thresholds = {
    "지시": 0.4,
    "약속": 0.3
}

def split_sentences(text: str):
    sentences = re.split(r"\n+", text.strip())
    return [s.strip() for s in sentences if s.strip()]

def extract_person(sentence: str, label: str):
    # 화자 / 본문 분리
    speaker_match = re.match(r"^\s*([가-힣A-Za-z0-9]+)\s*:\s*(.*)$", sentence)
    if speaker_match:
        speaker = speaker_match.group(1)
        content = speaker_match.group(2).strip()
    else:
        speaker = None
        content = sentence.strip()

    # 지시 문장: "개발팀은", "디자인팀은" 같은 실제 수행 대상을 우선
    if label == "지시":
        m = re.search(r'([가-힣A-Za-z0-9]+팀)\s*(은|는|이|가)', content)
        if m:
            return m.group(1)

        m = re.search(r'([가-힣A-Za-z0-9]+)\s*(은|는|이|가)', content)
        if m:
            candidate = m.group(1)
            if candidate not in [
                "회의", "자료", "기능", "상황", "보고서", "결과",
                "테스트", "환경", "시안", "문서", "서버"
            ]:
                return candidate

    # 약속 문장: 보통 화자가 담당자
    if label == "약속" and speaker:
        return speaker

    return speaker

def extract_deadline(sentence: str):
    patterns = [
        r'(다음 주 [월화수목금토일]요일(?:\s*전|\s*전에|\s*까지)?)',
        r'(이번 주 [월화수목금토일]요일(?:\s*전|\s*전에|\s*까지)?)',
        r'((?:월요일|화요일|수요일|목요일|금요일|토요일|일요일)\s*(?:오전|오후|아침)?\s*까지)',
        r'(내일\s*(?:오전|오후)?\s*까지)',
        r'(오늘 중으로)',
        r'(내일까지)'
    ]

    for pattern in patterns:
        m = re.search(pattern, sentence)
        if m:
            return re.sub(r'\s+', ' ', m.group(1)).strip()

    return None

def clean_task_from_sentence(sentence: str):
    s = re.sub(r"^\s*[가-힣A-Za-z0-9]+\s*:\s*", "", sentence)

    # 앞쪽 군더더기 제거
    s = re.sub(r'^(네,?\s*|알겠습니다\.?\s*|좋습니다\.?\s*|그러면\s*)', '', s)

    # 기한 제거
    s = re.sub(
        r'(다음 주 [월화수목금토일]요일(?:\s*전|\s*전에|\s*까지)?|'
        r'이번 주 [월화수목금토일]요일(?:\s*전|\s*전에|\s*까지)?|'
        r'(?:월요일|화요일|수요일|목요일|금요일|토요일|일요일)\s*(?:오전|오후|아침)?\s*까지|'
        r'내일\s*(?:오전|오후)?\s*까지|오늘 중으로|내일까지)',
        '',
        s
    )

    # 주어성 표현 제거
    s = re.sub(r'^(제가|저는)\s+', '', s)

    # 종결 표현 제거
    s = re.sub(
        r'(부탁드립니다|해주세요|해 주세요|공유해 주세요|공유하겠습니다|제출하겠습니다|'
        r'정리하겠습니다|업로드하겠습니다|마치겠습니다|전달하겠습니다|구축해 주세요|'
        r'준비하겠습니다|작성해서|작성하겠습니다)',
        '',
        s
    )

    s = re.sub(r'\s+', ' ', s).strip(" .,")
    return s if s else None

def analyze_text(text: str):
    sentences = split_sentences(text)

    results = [
        zero_shot_clf(sentence, candidate_labels=labels)
        for sentence in sentences
    ]

    qa_targets = []
    for item in results:
        sentence = item["sequence"]

        # 너무 의미 없는 응답만 제외
        if any(k in sentence for k in ["확인했습니다"]):
            continue

        # top1만 보지 말고, 조건 만족하는 지시/약속 후보 전체 확인
        valid_pairs = [
            (label, score)
            for label, score in zip(item["labels"], item["scores"])
            if label in thresholds and score >= thresholds[label]
        ]

        if valid_pairs:
            best_label, best_score = max(valid_pairs, key=lambda x: x[1])
            qa_targets.append({
                "label": best_label,
                "sentence": sentence,
                "score": round(best_score, 4),
                "raw_labels": item["labels"],
                "raw_scores": [round(s, 4) for s in item["scores"]]
            })

    action_items = []
    for item in qa_targets:
        sentence = item["sentence"]
        label = item["label"]
        who = extract_person(sentence, label)
        deadline = extract_deadline(sentence)
        what = clean_task_from_sentence(sentence)

        action_items.append({
            "문장": sentence,
            "유형": label,
            "담당자": who,
            "할 일": what,
            "기한": deadline
        })

    return pd.DataFrame(action_items), results

user_input = st.text_area(
    "대화 내용을 입력하세요",
    value="",
    height=300,
    placeholder="여기에 대화 내용을 붙여넣으세요."
)

show_debug = st.checkbox("모델 원본 결과 보기")

if st.button("분석하기"):
    if not user_input.strip():
        st.warning("대화 내용을 입력해주세요.")
    else:
        df, raw_results = analyze_text(user_input)

        if show_debug:
            st.subheader("모델 원본 결과")
            debug_rows = []
            for r in raw_results:
                debug_rows.append({
                    "문장": r["sequence"],
                    "labels": ", ".join(r["labels"]),
                    "scores": ", ".join([str(round(s, 4)) for s in r["scores"]])
                })
            st.dataframe(pd.DataFrame(debug_rows), use_container_width=True)

        st.subheader("분석 결과")
        if df.empty:
            st.warning("추출된 후속조치가 없습니다.")
        else:
            st.dataframe(df, use_container_width=True)
