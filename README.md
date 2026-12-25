# 멀티홉 질의응답을 위한 커버리지 기반 증거 선택과 선택적 증거 보완

*Coverage-Based Evidence Selection with Selective Evidence Refinement for
Multi-Hop Question Answering*

본 연구는 KCC 2026에 제출되었으며, 이 저장소에는 해당 연구의 코드와 실험
결과를 정리했습니다.

하위 질문과 검색 계획 생성에는
[DeepRAG](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bdff657cb9351656c025da8e1dc538a4-Abstract-Conference.html)
기반 데이터로 미세조정한 SFT 질의 분해기(decomposer)를 사용했습니다. 이
분해기가 생성한 활성 하위 질문별로 문서를 검색해 후보군을 구성하고,
커버리지를 고려해 최종 증거 집합을 탐욕적으로 선택합니다. 이후에도 포함되지
않은 하위 질문이 있으면 해당 질문에 필요한 증거를 선택적으로 추가
검색합니다. 질의 분해기와 답변 모델은 모든 비교 조건에서 동일하게
고정했습니다. 본 연구의 기여 범위는 질의 분해기 자체가 아니라, 생성된 계획
이후의 커버리지 기반 증거 선택과 선택적 증거 보완입니다.

## 전체 개발 세트 주요 결과

모든 답변 생성 조건에서 최종 답변 컨텍스트에 사용하는 문서는 최대
5개입니다. 이는 최종 컨텍스트 크기를 통제한 것이며, 검색 호출 횟수가
동일하다는 의미는 아닙니다.

| 데이터셋 | 방법 | EM | F1 |
|---|---|---:|---:|
| HotpotQA | 원 질의 BM25 | 0.2697 | 0.3706 |
| HotpotQA | 탐욕 선택 기준선 | 0.2832 | 0.3832 |
| HotpotQA | 탐욕 선택 + 국소 보완 | **0.2867** | **0.3872** |
| 2WikiMultiHopQA | 원 질의 BM25 | 0.2269 | 0.2761 |
| 2WikiMultiHopQA | 탐욕 선택 기준선 | 0.2785 | 0.3247 |
| 2WikiMultiHopQA | 탐욕 선택 + 국소 보완 | **0.2836** | **0.3305** |

탐욕 선택 조건과 비교했을 때 국소 보완에 따른 EM/F1 변화는 HotpotQA에서
`+0.0035/+0.0040`, 2WikiMultiHopQA에서 `+0.0052/+0.0058`입니다.

## 증거 품질 분석

국소 보완을 적용하면 포함되지 않은 하위 질문의 비율
(uncovered-subquestion ratio)이 HotpotQA에서 `0.1279`에서 `0.0944`로,
2WikiMultiHopQA에서 `0.1887`에서 `0.1333`으로 감소합니다. 정답 근거 문서
제목 재현율(supporting-title recall)은 두 데이터셋 모두에서 소폭 상승합니다.
정답 근거 문장 재현율(supporting-fact recall)은 HotpotQA에서는 소폭
상승하지만 2WikiMultiHopQA에서는 소폭 하락합니다. 따라서 증거 개선 효과는
정답 근거 문장 수준보다 문서·제목 수준에서 더 뚜렷합니다.

## 빠른 확인

```bash
python -m pip install -r requirements.txt
python scripts/build_tables.py
python -m unittest discover -s tests -v
```

전체 평가를 실행하려면 라이선스 조건을 충족하는 벤치마크 및 모델 자산,
고정된 질의 분해 결과 캐시, OpenAI API 호환 로컬 모델 엔드포인트, 실험과
일치하는 Elasticsearch Wikipedia 인덱스가 필요합니다. 원시 데이터, 모델
가중치, 체크포인트, 문항별 상세 추적 결과, 실행 로그 및 이 논문과 무관하거나
현재 진행 중인 작업 자료는 이 저장소에 포함하지 않았습니다.

## 라이선스와 외부 자산

이 저장소에서 자체 작성한 코드와 문서는 Apache License 2.0으로
공개합니다. 답변 평가 코드의 제3자 출처와 수정 범위는
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)에 정리했습니다. 벤치마크
데이터, 모델 가중치, DeepRAG 자산 및 제출 논문 원고는 이 라이선스의 적용
대상이 아니며 저장소에도 포함하지 않았습니다.
