# HippoRAG 코드 원리 분석

## 개요

HippoRAG는 **신경생물학적으로 영감받은 LLM용 장기 기억 프레임워크**입니다. 인간의 해마(Hippocampus)에서 영감을 받아 설계되었으며, 기존 RAG 시스템의 한계를 극복하고자 합니다.

## 핵심 설계 원리

### 1. 신경생물학적 영감 (Neurobiologically Inspired Architecture)

HippoRAG는 인간의 해마가 장기 기억을 형성하는 방식을 모방합니다:

- **연관 기억 (Associative Memory)**: 정보를 관계 그래프로 저장하여 연관성을 유지
- **패턴 분리 (Pattern Separation)**: 유사한 정보를 구분하여 저장
- **패턴 완성 (Pattern Completion)**: 부분적인 단서로 전체 정보를 검색

### 2. Knowledge Graph 기반 RAG

전통적인 벡터 검색 RAG와 달리, HippoRAG는 지식 그래프를 핵심으로 사용합니다:

```python
# HippoRAG.py:134
self.graph = self.initialize_graph()  # iGraph 라이브러리 사용
```

**그래프 구조**:
- **노드**: Entity 노드 + Passage 노드
- **엣지**: Fact 엣지 + Passage 엣지 + Synonymy 엣지

### 3. OpenIE (Open Information Extraction)

문서에서 구조화된 지식을 추출하는 2단계 프로세스:

#### 3.1 NER (Named Entity Recognition)
```python
# openie_openai.py:45-79
def ner(self, chunk_key: str, passage: str) -> NerRawOutput:
    # LLM을 사용하여 passage에서 named entities 추출
    # 예: ["Radio City", "India", "3 July 2001", "Hindi"]
```

**프롬프트**: 단순히 "extract named entities from the given paragraph"

#### 3.2 Triple Extraction (관계 추출)
```python
# openie_openai.py:81-128
def triple_extraction(self, chunk_key: str, passage: str, named_entities: List[str]) -> TripleRawOutput:
    # NER 결과를 기반으로 RDF triple 추출
    # 예: ["Radio City", "located in", "India"]
```

**프롬프트**: RDF graph 형식으로 관계 트리플 생성
- 각 트리플은 [subject, predicate, object] 형태
- NER에서 추출된 엔티티를 최소 1개 이상 포함해야 함
- 대명사를 명확한 이름으로 해소

### 4. 3계층 임베딩 저장소 (Three-Tier Embedding Store)

HippoRAG는 다른 목적으로 3가지 임베딩을 별도로 관리합니다:

```python
# HippoRAG.py:142-150
self.chunk_embedding_store = EmbeddingStore(...)    # 문서 청크 임베딩
self.entity_embedding_store = EmbeddingStore(...)   # 엔티티 임베딩
self.fact_embedding_store = EmbeddingStore(...)     # 트리플 임베딩
```

**저장소 구조** (`embedding_store.py`):
- Parquet 파일 기반 저장 (효율적인 디스크 I/O)
- MD5 해시 기반 ID 생성으로 중복 방지
- 증분 업데이트 지원

```python
# embedding_store.py:63-90
def insert_strings(self, texts: List[str]):
    # 1. 해시 ID 생성
    # 2. 기존 ID와 비교하여 중복 제거
    # 3. 새로운 텍스트만 임베딩 생성
    # 4. Parquet 파일에 저장
```

### 5. 그래프 구축 (Graph Construction)

#### 5.1 Fact Edges (사실 엣지)
```python
# HippoRAG.py:729-776
def add_fact_edges(self, chunk_ids, chunk_triples):
    # 트리플의 subject-object 간 엣지 생성
    # 예: triple = ["Radio City", "located in", "India"]
    #     -> "Radio City" 노드와 "India" 노드 사이에 엣지 생성
    #     -> 양방향 연결 (무방향 그래프)
```

**특징**:
- 트리플의 subject와 object를 노드로 추가
- 동일 엔티티 쌍이 여러 트리플에 등장하면 가중치 증가
- 청크-엔티티 매핑 유지 (`ent_node_to_chunk_ids`)

#### 5.2 Passage Edges (문서 엣지)
```python
# HippoRAG.py:777-819
def add_passage_edges(self, chunk_ids, chunk_triple_entities):
    # 청크(문서)와 그 안의 엔티티들을 연결
    # 예: chunk "Radio City article" -> ["Radio City", "India", "PlanetRadiocity.com"]
```

#### 5.3 Synonymy Edges (동의어 엣지)
```python
# HippoRAG.py:821-883
def add_synonymy_edges(self):
    # KNN 검색으로 유사한 엔티티 찾기
    # 임계값(synonymy_edge_sim_threshold) 이상인 엔티티 쌍을 연결
```

**특징**:
- 코사인 유사도 기반 (임베딩 유사도)
- 동의어/유사 개념을 자동으로 연결
- 예: "NYC", "New York City", "New York" 자동 연결

### 6. 검색 파이프라인 (Retrieval Pipeline)

HippoRAG의 검색은 4단계로 구성됩니다:

#### 6.1 Fact Retrieval (사실 검색)
```python
# HippoRAG.py:1290-1328
def get_fact_scores(self, query: str) -> np.ndarray:
    # 쿼리 임베딩과 모든 fact 임베딩의 유사도 계산
    query_fact_scores = np.dot(self.fact_embeddings, query_embedding.T)
    # Min-max 정규화
    return min_max_normalize(query_fact_scores)
```

#### 6.2 Recognition Memory (인식 메모리)
```python
# HippoRAG.py:1522-1570
def rerank_facts(self, query, query_fact_scores):
    # 1. Top-k facts 선택
    # 2. DSPy 필터로 재순위화
    # 3. 쿼리와 실제로 관련 있는 facts만 반환
```

**DSPy 필터** (`rerank.py`):
- LLM 기반 필터링
- Few-shot 프롬프팅 사용
- 관련 없는 facts 제거

```python
# rerank.py:108-131
def rerank(self, query, candidate_items, candidate_indices, len_after_rerank):
    # LLM에게 질문과 후보 facts를 제시
    # LLM이 관련 있는 facts만 선택
    # 결과를 difflib으로 매칭하여 인덱스 반환
```

#### 6.3 Graph Search with PPR (Personalized PageRank)
```python
# HippoRAG.py:1407-1519
def graph_search_with_fact_entities(self, query, link_top_k, query_fact_scores, top_k_facts, ...):
    # 1. 선택된 facts의 엔티티에 가중치 부여
    # 2. Dense passage retrieval로 문서 점수 계산
    # 3. 엔티티 + 문서 가중치로 PPR 실행
    # 4. PPR 점수로 최종 문서 순위 결정
```

**PPR 알고리즘** (`run_ppr`):
```python
# HippoRAG.py:1572-1612
def run_ppr(self, reset_prob, damping=0.5):
    pagerank_scores = self.graph.personalized_pagerank(
        vertices=range(len(self.node_name_to_vertex_idx)),
        damping=damping,
        directed=False,
        weights='weight',
        reset=reset_prob,
        implementation='prpack'
    )
    # 문서 노드의 PageRank 점수만 추출하여 반환
```

**작동 원리**:
1. 관련 엔티티 노드에 높은 가중치 할당
2. 그래프를 따라 가중치 전파 (random walk)
3. 연결된 문서 노드에 점수 누적
4. Multi-hop reasoning 가능

#### 6.4 Dense Passage Retrieval (밀집 문서 검색)
```python
# HippoRAG.py:1330-1365
def dense_passage_retrieval(self, query):
    # 전통적인 DPR 방식
    query_doc_scores = np.dot(self.passage_embeddings, query_embedding.T)
    sorted_doc_ids = np.argsort(query_doc_scores)[::-1]
    return sorted_doc_ids, sorted_doc_scores
```

**사용 시점**:
- Facts가 없거나 재순위화 후 결과가 없을 때 fallback
- PPR과 결합하여 최종 점수 계산

### 7. 증분 업데이트 (Incremental Updates)

HippoRAG는 효율적인 증분 업데이트를 지원합니다:

#### 7.1 문서 추가
```python
# HippoRAG.py:218-279
def index(self, docs: List[str]):
    # 1. 기존 OpenIE 결과 로드
    # 2. 새 문서만 OpenIE 수행
    # 3. 임베딩 저장소에 삽입 (자동 중복 제거)
    # 4. 그래프 업데이트 (새 노드/엣지만 추가)
```

**핵심**:
- OpenIE 결과 캐싱 (JSON 파일)
- 해시 기반 중복 검사
- 그래프 증분 업데이트

#### 7.2 문서 삭제
```python
# HippoRAG.py:280-361
def delete(self, docs_to_delete: List[str]):
    # 1. 삭제할 청크 ID 찾기
    # 2. 해당 청크의 트리플 찾기
    # 3. 다른 청크에서 사용되지 않는 트리플/엔티티만 삭제
    # 4. OpenIE 결과, 임베딩, 그래프에서 모두 제거
```

**안전성**:
- 공유되는 엔티티/트리플은 보존
- 참조 무결성 유지

### 8. Embedding 전략

#### 8.1 Instruction-based Embedding
```python
# HippoRAG.py:1276-1288
query_embeddings_for_triple = self.embedding_model.batch_encode(
    all_query_strings,
    instruction=get_query_instruction('query_to_fact'),
    norm=True
)

query_embeddings_for_passage = self.embedding_model.batch_encode(
    all_query_strings,
    instruction=get_query_instruction('query_to_passage'),
    norm=True
)
```

**특징**:
- 동일 쿼리를 다른 instruction으로 2번 임베딩
- `query_to_fact`: 트리플 검색용
- `query_to_passage`: 문서 검색용
- NV-Embed-v2, GritLM 등 instruction-aware 모델 활용

#### 8.2 캐싱
```python
# HippoRAG.py:1159
self.query_to_embedding: Dict = {'triple': {}, 'passage': {}}
```

쿼리 임베딩을 메모리에 캐싱하여 반복 계산 방지

### 9. 평가 및 QA

#### 9.1 검색 평가
```python
# HippoRAG.py:442-446
if gold_docs is not None:
    k_list = [1, 2, 5, 10, 20, 30, 50, 100, 150, 200]
    overall_retrieval_result = retrieval_recall_evaluator.calculate_metric_scores(
        gold_docs=gold_docs, retrieved_docs=..., k_list=k_list
    )
```

Recall@k 메트릭 사용

#### 9.2 QA (Question Answering)
```python
# HippoRAG.py:670-727
def qa(self, queries: List[QuerySolution]):
    # 1. 검색된 문서를 컨텍스트로 프롬프트 생성
    # 2. LLM inference
    # 3. "Answer:" 이후 텍스트 파싱
```

**프롬프트 형식**:
```
Wikipedia Title: {passage1}
Wikipedia Title: {passage2}
Question: {question}
Thought: [LLM generates reasoning and answer]
Answer: [final answer]
```

## 주요 설계 장점

### 1. 효율성
- **오프라인 비용 낮음**: GraphRAG, RAPTOR 등보다 훨씬 적은 리소스로 인덱싱
- **온라인 속도 빠름**: PPR 알고리즘은 매우 효율적
- **증분 업데이트**: 전체 재구축 불필요

### 2. Multi-hop Reasoning
- 그래프 구조로 여러 단계 추론 가능
- PPR이 자연스럽게 연관 정보 탐색
- 예: "Erik Hort's birthplace가 속한 county는?" → Erik Hort → Montebello → Rockland County

### 3. 연관성 (Associativity)
- Synonymy edges로 유사 개념 연결
- 동일 엔티티의 다양한 표현 처리
- 컨텍스트 기반 검색

### 4. Sense-making
- 복잡한 narrative 이해
- 여러 문서에 걸친 정보 통합
- 장문 컨텍스트 처리

## 아키텍처 패턴

### 1. 계층적 추상화
```
HippoRAG (최상위)
  ├── LLM (BaseLLM 추상화)
  │   ├── OpenAI GPT
  │   ├── vLLM (online/offline)
  │   └── Transformers
  ├── Embedding Model (BaseEmbeddingModel 추상화)
  │   ├── NV-Embed-v2
  │   ├── GritLM
  │   └── Contriever
  ├── Information Extraction (OpenIE)
  ├── Embedding Stores (3개)
  └── Graph (iGraph)
```

### 2. 설정 기반 동작
```python
# config_utils.py
class BaseConfig:
    llm_name: str
    embedding_model_name: str
    openie_mode: Literal['online', 'offline', 'Transformers-offline']
    damping: float = 0.5
    linking_top_k: int = 20
    ...
```

모든 하이퍼파라미터를 단일 config 객체로 관리

### 3. Lazy Initialization
```python
# HippoRAG.py:1150-1252
def prepare_retrieval_objects(self):
    # 검색 직전에만 필요한 객체들 준비
    # - 임베딩 로드
    # - 인덱스 매핑 생성
    # - 그래프 노드 검증
```

메모리 효율성과 초기화 속도 향상

## 코드 품질 특징

### 1. 타입 힌팅
```python
def retrieve(self,
             queries: List[str],
             num_to_retrieve: int = None,
             gold_docs: List[List[str]] = None) -> List[QuerySolution] | Tuple[List[QuerySolution], Dict]:
```

모든 주요 함수에 타입 힌팅 적용

### 2. 에러 처리
```python
try:
    extracted_entities = _extract_ner_from_response(real_response)
except Exception as e:
    logger.warning(e)
    metadata.update({'error': str(e)})
    return NerRawOutput(..., unique_entities=[])
```

견고한 예외 처리로 부분 실패 허용

### 3. 로깅
```python
logger.info(f"Loaded {len(self.hash_ids)} records from {self.filename}")
logger.warning(f"Graph node count mismatch: expected {expected_node_count}")
```

상세한 로깅으로 디버깅 용이

### 4. 데이터 무결성 검증
```python
# HippoRAG.py:250
assert len(chunk_to_rows) == len(ner_results_dict) == len(triple_results_dict)

# HippoRAG.py:1517
assert len(ppr_sorted_doc_ids) == len(self.passage_node_idxs)
```

## 확장성 고려사항

### 1. 모델 플러그인 아키텍처
- LLM, Embedding 모델을 쉽게 교체 가능
- `_get_llm_class()`, `_get_embedding_model_class()` 팩토리 패턴

### 2. 프롬프트 템플릿 관리
```python
# PromptTemplateManager
self.prompt_template_manager.render(
    name='rag_qa_{dataset}',
    prompt_user=prompt_user
)
```

데이터셋별 커스텀 프롬프트 지원

### 3. 벡터 DB 통합 (TODO)
README에 "Add support for vector database integration" 명시
현재는 Parquet 파일 기반이지만, 향후 확장 가능한 구조

## 성능 최적화 기법

### 1. 배치 처리
```python
# openie_openai.py:135-210
def batch_openie(self, chunks):
    with ThreadPoolExecutor() as executor:
        # 병렬 NER 수행
        ner_futures = {executor.submit(self.ner, ...): chunk_key for ...}
```

ThreadPoolExecutor로 I/O bound 작업 병렬화

### 2. 벡터 연산 최적화
```python
# HippoRAG.py:1322
query_fact_scores = np.dot(self.fact_embeddings, query_embedding.T)
```

NumPy의 최적화된 행렬 연산 활용

### 3. 캐싱 전략
- LLM 응답 캐싱 (CacheOpenAI)
- OpenIE 결과 캐싱 (JSON 파일)
- 쿼리 임베딩 캐싱 (메모리)

## 결론

HippoRAG의 코드는 다음과 같은 원리들을 구현합니다:

1. **생물학적 영감**: 해마의 연관 기억 메커니즘 모방
2. **지식 그래프**: 구조화된 지식 표현과 그래프 탐색
3. **계층적 임베딩**: 문서, 엔티티, 사실을 별도로 임베딩
4. **하이브리드 검색**: 밀집 검색 + 그래프 검색 결합
5. **효율적 업데이트**: 증분 인덱싱과 삭제 지원
6. **확장 가능한 아키텍처**: 플러그인 방식의 모듈 설계

이러한 원리들이 결합되어 기존 RAG 시스템보다 우수한 multi-hop reasoning과 sense-making 능력을 제공합니다.
