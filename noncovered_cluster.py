"""
noncovered_cluster_v4.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
비급여 항목 클러스터링 v4 — 리셋 & 재설계

설계 원칙:
  1. 데이터 로드 시 복합 코드를 행 분리 (1회만 처리, 이후 단일 코드만 존재)
  2. 무효 코드 필터 → 코드 매칭 (전체 레벨) → 중분류 다수결 보정
  3. 잔여 항목만 중분류별 AI 클러스터링 (텍스트 0.7 + 가격 0.3)
  4. 코드 무결성 위반 = 0이 목표

사용법:
    pip install torch transformers scikit-learn pandas numpy
    python noncovered_cluster_v4.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import json
import csv
import os
import re
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────

SIMILARITY_THRESHOLD = 0.85
TEXT_WEIGHT = 0.7
PRICE_WEIGHT = 0.3
BERT_MODEL_NAME = "klue/bert-base"
BATCH_SIZE = 64

INVALID_CODES = {
    '-', '--', '---', 'SSSSSS', 'JJJJJJ', 'XXXXXX', 'ZZZZZZ',
    'nan', 'None', '', '미정', '없음', '해당없음',
}
INVALID_CODE_PATTERNS = [
    r'^(.)\1{3,}$',
    r'^-+$',
    r'^\d{1,2}$',
]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(SCRIPT_DIR, "all_hospitals_data_20260303_160253.json")
PHASE1_FILE = os.path.join(SCRIPT_DIR, "Phase 1 중분류 매핑작업용 - 시트1.csv")
PHASE2_FILE = os.path.join(SCRIPT_DIR, "phase2_소분류_매핑작업용.csv")


# ──────────────────────────────────────────────
# 유틸리티
# ──────────────────────────────────────────────

def is_valid_code(code):
    if not code or str(code).strip() == '' or str(code) == 'nan':
        return False
    code = str(code).strip()
    if code in INVALID_CODES:
        return False
    for p in INVALID_CODE_PATTERNS:
        if re.match(p, code):
            return False
    return True


def normalize_text(text):
    if not isinstance(text, str):
        return ''
    text = re.sub(r'\([노너누나]\d+[가-힣()\d/]*\)', '', text)
    text = re.sub(r'\((?:국외)?(?:외국)?위탁\)', '', text)
    text = re.sub(r'\(국외\)', '', text)
    text = re.sub(r'\[?비급여\]?', '', text)
    text = re.sub(r'비\]', '', text)
    text = re.sub(r'\[본인부담\d+\]', '', text)
    text = re.sub(r'\[신의료\]', '', text)
    text = re.sub(r'\[평가유예\]', '', text)
    text = re.sub(r'\(EY\)', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_gene_name(text):
    for pattern in [
        r'유전자[돌연변이]*검사[-\s]*([A-Z][A-Z0-9]+)',
        r'([A-Z][A-Z0-9]{2,})\s*(?:유전자|gene|Gene)',
        r'([A-Z][A-Z0-9]{2,})\s*\[',
    ]:
        m = re.search(pattern, text)
        if m:
            return m.group(1)
    return None


def build_embedding_text(row):
    name = normalize_text(str(row['명칭']))
    gene = extract_gene_name(str(row['명칭']))
    if gene:
        name = f"{gene} {name}"
    parts = [name]
    if row['구분'] and str(row['구분']).strip() and str(row['구분']) != 'nan':
        parts.append(str(row['구분']))
    return " ".join(parts)


def select_representative_name(names, hospitals):
    if len(names) == 0:
        return ''
    count = defaultdict(int)
    for n, h in zip(names, hospitals):
        count[n] += 1
    def has_korean(t):
        return bool(re.search(r'[가-힣]', str(t)))
    return sorted(count.keys(), key=lambda x: (-int(has_korean(x)), -count[x], len(x)))[0]


# ──────────────────────────────────────────────
# 1. 데이터 로드 + 복합 코드 행 분리
# ──────────────────────────────────────────────

def load_data():
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        raw = json.load(f)

    hospital_short = {
        'snu_hospital': '서울대', 'samsung_medical_center': '삼성',
        'severance_hospital': '세브란스', 'asan_medical_center': '아산',
        'seoul_st_marys_hospital': '서울성모'
    }
    tab_normalize = {
        '행위료': '행위', '행위': '행위', '치료재료': '치료재료', '치료재료대': '치료재료',
        '약제': '약제', '약제비': '약제', '제증명수수료': '제증명수수료'
    }

    phase1 = {}
    with open(PHASE1_FILE, 'r', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            key = (r['최상위계층'].strip(), r['병원'].strip(), r['병원_중분류명'].strip())
            phase1[key] = r['표준_중분류명'].strip()

    phase2 = {}
    with open(PHASE2_FILE, 'r', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            key = (r['최상위계층'].strip(), r['표준_중분류명'].strip(), r['병원'].strip(), r['병원_소분류명'].strip())
            phase2[key] = r['표준_소분류명'].strip()

    items = []
    original_count = 0
    expanded_count = 0

    for key, val in raw.items():
        short = hospital_short[key]
        for tab_name, tab_data in val['tabs'].items():
            norm_tab = tab_normalize.get(tab_name, tab_name)
            for item in tab_data['data']:
                original_count += 1
                mid_raw = item.get('중분류', '(없음)') or '(없음)'
                sub_raw = item.get('소분류', '(없음)') or '(없음)'
                std_mid = phase1.get((norm_tab, short, mid_raw), '(매핑없음)')
                std_sub = phase2.get((norm_tab, std_mid, short, sub_raw), '(매핑없음)')

                cost = item.get('비용')
                if cost is None:
                    low = item.get('최저비용')
                    high = item.get('최고비용')
                    if low and high:
                        cost = (low + high) / 2

                code_raw = item.get('코드', '')
                if code_raw is None:
                    code_raw = ''
                code_raw = str(code_raw).strip()

                # 복합 코드 분리: "CZ212, CZ215" → ["CZ212", "CZ215"]
                if code_raw and any(sep in code_raw for sep in [',', '+', '~']):
                    split = re.split(r'[,+~]+', code_raw)
                    split = [c.strip() for c in split if c.strip()]
                else:
                    split = [code_raw] if code_raw else ['']

                # 각 코드를 개별 행으로
                for single_code in split:
                    expanded_count += 1
                    items.append({
                        '병원': short,
                        '최상위계층': norm_tab,
                        '표준_중분류명': std_mid,
                        '표준_소분류명': std_sub,
                        '명칭': item.get('명칭', ''),
                        '코드': single_code,
                        '코드_원본': code_raw,
                        '구분': item.get('구분', ''),
                        '비용': cost,
                        '특이사항': item.get('특이사항', ''),
                    })

    df = pd.DataFrame(items)
    print(f"[로드] 원본: {original_count}건 → 행 분리 후: {expanded_count}건 (+{expanded_count - original_count}건)")
    print(f"[로드] 코드 현황: 유효 {df['코드'].apply(is_valid_code).sum()}건, "
          f"무효/빈값 {(~df['코드'].apply(is_valid_code)).sum()}건")
    return df


# ──────────────────────────────────────────────
# 2. 코드 매칭 (전체 레벨)
# ──────────────────────────────────────────────

def code_matching(df):
    print(f"\n{'=' * 60}")
    print(f"  Step 1: 코드 매칭")
    print(f"{'=' * 60}")

    df = df.copy()
    df['cluster_id'] = -1
    df['match_method'] = ''

    valid_mask = df['코드'].apply(is_valid_code)
    code_hospital_count = df[valid_mask].groupby('코드')['병원'].nunique()
    matchable = sorted(code_hospital_count[code_hospital_count >= 2].index.tolist())

    print(f"  2개+ 병원 공통 코드: {len(matchable)}개")

    cid = 0
    for code in matchable:
        mask = df['코드'] == code
        df.loc[mask, 'cluster_id'] = cid
        df.loc[mask, 'match_method'] = '코드매칭'
        cid += 1

    matched = (df['match_method'] == '코드매칭').sum()
    print(f"  코드 매칭: {matched}건 → {cid}개 클러스터")
    print(f"  AI 대상: {(df['cluster_id'] == -1).sum()}건")

    return df, cid


# ──────────────────────────────────────────────
# 3. 중분류 다수결 보정
# ──────────────────────────────────────────────

def fix_categories(df):
    print(f"\n{'=' * 60}")
    print(f"  Step 2: 중분류 다수결 보정")
    print(f"{'=' * 60}")

    code_matched = df[df['match_method'] == '코드매칭']
    fix_logs = []

    for cid in code_matched['cluster_id'].unique():
        cluster = df[df['cluster_id'] == cid]
        cats = cluster['표준_중분류명'].value_counts()
        if len(cats) <= 1:
            continue
        majority = cats.index[0]
        minority_mask = (df['cluster_id'] == cid) & (df['표준_중분류명'] != majority)
        for _, item in df[minority_mask].iterrows():
            fix_logs.append({
                '코드': item['코드'], '병원': item['병원'], '명칭': item['명칭'],
                '변경전': item['표준_중분류명'], '변경후': majority,
            })
        df.loc[minority_mask, '표준_중분류명'] = majority

    print(f"  보정: {len(fix_logs)}건")

    fix_df = pd.DataFrame(fix_logs)
    if len(fix_df) > 0:
        fix_path = os.path.join(SCRIPT_DIR, "v4_category_fix_log.csv")
        fix_df.to_csv(fix_path, index=False, encoding='utf-8-sig')
        print(f"  로그: {fix_path}")

    return df


# ──────────────────────────────────────────────
# 4. BERT 임베딩 + 가격 유사도
# ──────────────────────────────────────────────

_tokenizer = None
_model = None

def get_model():
    global _tokenizer, _model
    if _tokenizer is None:
        from transformers import AutoTokenizer, AutoModel
        print("[BERT] 모델 로딩 중...")
        _tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
        _model = AutoModel.from_pretrained(BERT_MODEL_NAME)
        _model.eval()
        print("[BERT] 로드 완료")
    return _tokenizer, _model


def create_embeddings(texts):
    import torch
    tokenizer, model = get_model()
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            out = model(**enc)
            embs.append(out.last_hidden_state[:, 0, :].numpy())
    return np.vstack(embs)


def price_similarity(prices):
    n = len(prices)
    sim = np.full((n, n), 0.5)
    valid_idx = []
    log_p = []
    for i, p in enumerate(prices):
        if p is not None and not np.isnan(p) and p > 0:
            valid_idx.append(i)
            log_p.append(np.log(p))
    if len(valid_idx) < 2:
        return sim
    log_p = np.array(log_p)
    max_diff = max(log_p.max() - log_p.min(), 1e-6)
    for ii, i in enumerate(valid_idx):
        for jj, j in enumerate(valid_idx):
            sim[i, j] = 1.0 if i == j else max(0.0, 1.0 - abs(log_p[ii] - log_p[jj]) / max_diff)
    return sim


# ──────────────────────────────────────────────
# 5. 중분류별 AI 클러스터링
# ──────────────────────────────────────────────

def cluster_one_category(df_cat, start_id):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics.pairwise import cosine_similarity

    ai_mask = df_cat['cluster_id'] == -1
    ai = df_cat[ai_mask]

    if len(ai) == 0:
        return df_cat, start_id
    if len(ai) == 1:
        df_cat.loc[ai_mask, 'cluster_id'] = start_id
        df_cat.loc[ai_mask, 'match_method'] = 'AI클러스터링'
        return df_cat, start_id + 1

    texts = [build_embedding_text(row) for _, row in ai.iterrows()]
    embs = create_embeddings(texts)

    text_sim = cosine_similarity(embs)
    p_sim = price_similarity(ai['비용'].tolist())
    combined = 1 - (text_sim * TEXT_WEIGHT + p_sim * PRICE_WEIGHT)
    np.fill_diagonal(combined, 0)
    combined = np.maximum(combined, 0)

    try:
        labels = AgglomerativeClustering(
            n_clusters=None, distance_threshold=1 - SIMILARITY_THRESHOLD,
            metric='precomputed', linkage='average'
        ).fit_predict(combined)
    except:
        labels = list(range(len(ai)))

    label_map = {}
    nid = start_id
    result = []
    for lb in labels:
        if lb not in label_map:
            label_map[lb] = nid
            nid += 1
        result.append(label_map[lb])

    df_cat.loc[ai_mask, 'cluster_id'] = result
    df_cat.loc[ai_mask, 'match_method'] = 'AI클러스터링'
    return df_cat, nid


def run_ai_clustering(df, start_id):
    print(f"\n{'=' * 60}")
    print(f"  Step 3: 중분류별 AI 클러스터링")
    print(f"{'=' * 60}")

    groups = df.groupby(['최상위계층', '표준_중분류명'])
    total = len(groups)
    nid = start_id
    stats = []

    for idx, ((tab, mid), group) in enumerate(groups):
        ai_count = (group['cluster_id'] == -1).sum()
        if ai_count == 0:
            stats.append({'최상위계층': tab, '표준_중분류명': mid, '전체': len(group), 'AI대상': 0, 'AI클러스터': 0, '2개+병원': 0})
            continue

        print(f"  [{idx+1}/{total}] {tab} > {mid} (AI대상: {ai_count}건)")

        cat = group.copy()
        cat, nid = cluster_one_category(cat, nid)
        df.loc[cat.index, 'cluster_id'] = cat['cluster_id']
        df.loc[cat.index, 'match_method'] = cat['match_method']

        ai_done = cat[cat['match_method'] == 'AI클러스터링']
        n_clusters = ai_done['cluster_id'].nunique()
        n_multi = sum(1 for c in ai_done['cluster_id'].unique() if ai_done[ai_done['cluster_id'] == c]['병원'].nunique() >= 2)
        stats.append({'최상위계층': tab, '표준_중분류명': mid, '전체': len(group), 'AI대상': ai_count, 'AI클러스터': n_clusters, '2개+병원': n_multi})

    return df, pd.DataFrame(stats)


# ──────────────────────────────────────────────
# 6. 결과 분석 + 저장
# ──────────────────────────────────────────────

def analyze_and_save(df, cat_stats):
    total = len(df)
    code_matched = (df['match_method'] == '코드매칭').sum()
    ai_matched = (df['match_method'] == 'AI클러스터링').sum()
    total_clusters = df['cluster_id'].nunique()

    multi_clusters = sum(1 for c in df['cluster_id'].unique() if df[df['cluster_id'] == c]['병원'].nunique() >= 2)

    # 코드 무결성 검증
    valid_mask = df['코드'].apply(is_valid_code)
    violations = 0
    violation_details = []
    for code, group in df[valid_mask].groupby('코드'):
        if group['cluster_id'].nunique() > 1:
            violations += 1
            if violations <= 10:
                violation_details.append(f"  {code}: 클러스터 {sorted(group['cluster_id'].unique())}")

    print(f"\n{'=' * 60}")
    print(f"  v4 결과 요약")
    print(f"{'=' * 60}")
    print(f"  전체 항목 (행 분리 후) : {total:>6}건")
    print(f"  코드 매칭            : {code_matched:>6}건 ({code_matched/total*100:.1f}%)")
    print(f"  AI 클러스터링         : {ai_matched:>6}건 ({ai_matched/total*100:.1f}%)")
    print(f"  전체 클러스터         : {total_clusters:>6}개")
    print(f"  2개+병원 클러스터      : {multi_clusters:>6}개")
    print(f"  ────────────────────────────────")
    print(f"  코드 무결성 위반       : {violations:>6}개")
    print(f"{'=' * 60}")

    if violations > 0:
        print(f"\n  ⚠️ 위반 상세:")
        for d in violation_details:
            print(d)

    # 클러스터 요약
    summaries = []
    for cid in sorted(df['cluster_id'].unique()):
        c = df[df['cluster_id'] == cid]
        hospitals = sorted(c['병원'].unique())
        costs = c['비용'].dropna()
        codes = c['코드'].replace('', pd.NA).dropna().unique()

        summaries.append({
            'cluster_id': cid,
            '최상위계층': c['최상위계층'].iloc[0],
            '표준_중분류명': c['표준_중분류명'].iloc[0],
            '매칭방법': c['match_method'].iloc[0],
            '대표명칭': select_representative_name(c['명칭'].tolist(), c['병원'].tolist()),
            '항목수': len(c), '병원수': len(hospitals),
            '병원목록': ', '.join(hospitals),
            '코드': ', '.join(sorted(set(str(x) for x in codes))) if len(codes) > 0 else '',
            '명칭목록': ' | '.join(sorted(set(c['명칭'].tolist()))),
            '평균비용': int(costs.mean()) if len(costs) > 0 else None,
            '최저비용': int(costs.min()) if len(costs) > 0 else None,
            '최고비용': int(costs.max()) if len(costs) > 0 else None,
        })

    summary_df = pd.DataFrame(summaries)

    # 저장
    result_path = os.path.join(SCRIPT_DIR, "v4_cluster_result.csv")
    summary_path = os.path.join(SCRIPT_DIR, "v4_cluster_summary.csv")
    cat_path = os.path.join(SCRIPT_DIR, "v4_category_stats.csv")
    report_path = os.path.join(SCRIPT_DIR, "v4_report.txt")

    df.to_csv(result_path, index=False, encoding='utf-8-sig')
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    cat_stats.to_csv(cat_path, index=False, encoding='utf-8-sig')

    report = [
        "=" * 60, "  v4 리포트", "=" * 60, "",
        f"BERT: {BERT_MODEL_NAME}",
        f"임계값: {SIMILARITY_THRESHOLD}, 가중치: 텍스트 {TEXT_WEIGHT} / 가격 {PRICE_WEIGHT}", "",
        f"전체: {total}건, 코드매칭: {code_matched}건, AI: {ai_matched}건",
        f"클러스터: {total_clusters}개, 2개+병원: {multi_clusters}개",
        f"코드 무결성 위반: {violations}개",
    ]
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))

    print(f"\n  ✅ 파일 저장 완료:")
    print(f"  {result_path}")
    print(f"  {summary_path}")
    print(f"  {cat_path}")
    print(f"  {report_path}")


# ──────────────────────────────────────────────
# 메인
# ──────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  비급여 항목 클러스터링 v4")
    print("  리셋 & 재설계")
    print("=" * 60)

    df = load_data()
    df, next_id = code_matching(df)
    df = fix_categories(df)
    df, cat_stats = run_ai_clustering(df, next_id)
    analyze_and_save(df, cat_stats)


if __name__ == "__main__":
    main()