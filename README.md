# VLM Token Efficiency

**제한된 시각 토큰 예산에서 어떤 정보를 보존해야 하는가?**

시각언어모델(VLM)의 추론 효율을 높이기 위해 S²Prune과 CoverPruner의 아이디어를 결합하고, 공간적 구조와 표현 커버리지, 질문 관련성이 시각 토큰 선택에 미치는 영향을 연구한 개인 연구 프로젝트다.

- **가지치기(Pruning) 방법 제안(Study4)** — 공간별로 질문 관련 Attention이 높은 토큰을 먼저 확보하고 나머지를 Coverage 기준으로 선택하는 방법을 제안했다. CoverPruner 기반 기준선 대비 Accuracy 3.33%p, F1-score 7.32%p의 향상을 확인했다.
- **제안 방법의 검증(Study5)** — 성능 향상이 실제로 제안한 결합 방식에서 비롯된 것인지 확인하기 위해 공간적 제약, Coverage, 질문 Attention의 효과를 분리했다. 제안 방법의 기준선 대비 성능 향상은 다른 평가 집합에서도 관찰됐으나, Attention만을 이용한 더 단순한 방법이 높은 성능을 기록했다.
- **새로운 연구 질문** — CoverPruner 원논문에서는 Coverage 기반 선택이 Attention-only보다 높은 성능을 보였지만, 본 연구에서는 반대의 결과가 나타났다. 모델 구조, 압축률, 평가 조건 및 구현 방식의 차이가 이러한 결과에 미치는 영향을 후속 연구에서 검증하고자 한다.

위 결과는 SmolVLM-256M-Instruct의 K64 조건과 POPE Random 탐색적 평가에 한정된다.

| 실험 | 연구 내용 |
|---|---|
| [Study1](research/first_study/README.md) | 공간별 최소 토큰 보장이 정보 손실을 줄이고 정확도를 높일 수 있는가? |
| [Study2](research/second_study/README.md) | Laplacian보다 Coverage를 이용한 지역별 토큰 배분이 효과적인가? |
| [Study4](study4/README.md) | 공간별 대표 토큰 선택과 Coverage를 결합하면 기존 가지치기 성능을 개선할 수 있는가? |
| [Study5](study5/README.md) | Study4에서 관찰된 성능 향상은 어떤 구성 요소에서 비롯되었는가? |

> ※ 연구 이력과의 일관성을 위해 기존 실험 번호를 유지했으며, 중단된 Study3은 공개 대상에서 제외했다.

## 1. 연구 배경

시각언어모델은 이미지에서 추출한 시각 토큰을 언어모델에 전달한다. 입력 이미지가 크거나 여러 부분 이미지로 나뉘면 시각 토큰이 늘어나 추론에 필요한 연산량과 메모리 사용량도 증가한다.

시각 토큰 가지치기(Visual Token Pruning)는 일부 토큰을 제거하면서 질문에 답하는 데 필요한 정보를 보존하는 방법이다. K64는 가지치기 후 시각 토큰을 64개 남기는 조건이다. POPE는 이미지에 특정 객체가 있는지 Yes/No 질문으로 평가하는 벤치마크다.

Study4·5의 K64 본 평가에서는 원본 시각 토큰이 832개인 입력에서 768개(92.31%), 1,088개인 입력에서 1,024개(94.12%)를 제거했다. 이 비율은 입력 시각 토큰의 감소율이다.

관련 논문을 조사하면서 두 가지 접근에 관심을 갖게 됐다.

- **S²Prune:** 공간별 최소 토큰 수를 보장하고 영역의 구조적 특성에 따라 토큰을 배분한다.
- **CoverPruner:** 남겨진 토큰이 원본 시각 토큰 전체의 특징을 얼마나 잘 대표하는지를 커버리지(Coverage)로 평가한다.

이미지 전체의 특징을 잘 대표하는 것이 각 영역의 정보나 질문에 필요한 정보까지 충분히 보존한다는 의미인지는 의문이 들었다. 이를 확인하기 위해 두 논문의 핵심 아이디어를 결합하고 각 요소가 실제 질문 응답 성능에 미치는 영향을 비교했다.

## 2. 전체 연구 방향

1차 실험에서 두 논문의 아이디어를 처음 결합했지만 공간별 최소 보장이 정확도 향상으로 이어진다는 근거를 얻지 못했다. 초기 실험 설계를 재검토하고 두 논문을 각각 기준선으로 삼는 두 가지 연구 방향을 계획했다.

```mermaid
flowchart TD
    S1["Study 1<br/>공간 보장과 표현 커버리지의 초기 결합"] --> R["실험 설계 재검토"]
    R --> T1["S²Prune 중심<br/>지역별 예산 배분 변경"]
    R --> T2["CoverPruner 중심<br/>공간별 최소 토큰 보장 추가"]
    T1 --> S2["Study 2<br/>Coverage 기반 지역별 토큰 배분"]
    T2 --> S4["Study 4<br/>공간별 대표 토큰 선택 기준 비교"]
    S4 --> S5["Study 5<br/>공간 제약과 토큰 선택 기준의 효과 분리"]
```

[두 연구 방향의 초기 계획과 실제 구현](docs/RESEARCH_FLOW.md)

## 3. 실험별 핵심 내용

### [Study 1 — 공간별 토큰을 보장하면 정보 손실을 줄일 수 있을까?](research/first_study/README.md)

공간별 대표 토큰을 먼저 하나씩 확보하고 남은 토큰을 전역 커버리지 기준으로 선택했다. 80장·160문항의 K64 평가에서 공간적 누락은 방지했지만 정확도 차이는 +1.25%p (95% CI [-1.875, +4.375]%p)였다. 동일 Local 후보를 사용하는 추가 비교에서도 공간 보장에 따른 정확도 이점을 확인하지 못했다.

이 결과를 바탕으로 두 논문의 아이디어를 각각의 기준선에 적용하는 두 가지 방향으로 연구를 나누었다.

### [Study 2 — 지역별 토큰 수는 어떤 기준으로 배분해야 할까?](research/second_study/README.md)

S²Prune의 공간 분할과 ERC 기반 대표 선택을 유지하고, 지역별 토큰 수를 Laplacian, 균등 배분, Coverage로 결정하는 방법을 비교했다. 200장·1,200문항 평가에서 Coverage 기반 배분은 Laplacian 기준선보다 높은 F1을 얻지 못했다.

커버리지로 임시 선택한 32개 중 평균 2.625개만 최종 Local Token 집합에 남았다. 예산 배분 기준과 실제 토큰 선택 기준의 관계를 후속 질문으로 삼았다.

### [Study 4 — 공간별 대표 토큰은 어떤 기준으로 선택해야 할까?](study4/README.md)

CoverPruner의 질문 가중 커버리지를 SmolVLM에 적용하고, 5×5 영역에서 대표 토큰 하나씩을 먼저 확보하는 다섯 가지 방법을 비교했다. Dev100의 600문항에서 질문 Attention 기반 대표 선택(D)은 전역 커버리지(A)보다 정확도가 3.33%p 높았다. 반면 커버리지에 공간 제약만 추가한 F는 정확도가 2.17%p 낮았다.

D의 개선이 공간 제약 때문인지 질문 Attention 때문인지 구분하기 위해 후속 실험을 설계했다.

### [Study 5 — 공간적 제약과 Coverage는 실제로 필요한가?](study5/README.md)

초기 25개를 선택할 때의 공간 제약과 나머지 39개를 선택할 때의 기준을 분리했다. Candidate79의 474문항에서 공간 제약의 추가 정확도 이점을 확인하지 못했다. 동일 초기 토큰 집합에서 나머지를 질문 Attention으로 선택한 방법은 커버리지 추가 선택보다 높은 정확도를 기록했다.

공간 제약과 커버리지를 모두 제거하고 전역 질문 Attention 상위 64개를 직접 선택한 H는 가장 단순한 공동 최고 정확도 방법이었다.

## 4. 대표 연구 결과

아래는 서로 다른 실험의 정확도를 직접 비교한 표가 아니라, 각 실험 내부의 통제된 주요 비교를 요약한 것이다.

| 실험 | 주요 비교 | 성능 차이 | 95% 신뢰구간 (%p) |
|---|---|---:|---:|
| Study1 | Spatial Floor + Coverage − Pure Coverage (의미 기반 Accuracy) | +1.25%p | [-1.875, +4.375] |
| Study2 | Coverage 배분 − Laplacian 배분 (의미 기반 F1) | -0.566%p | [-1.575, +0.432] |
| Study4 | Grid Query + Coverage − Global Coverage (Strict Accuracy) | +3.33%p | [+0.67, +6.17] |
| Study5 | Grid Query + Coverage − Global Query + Coverage (Strict Accuracy, 사전 등록 주 비교) | -1.48%p | [-4.01, +1.27] |

### Study4 — 제안 방법의 성능 비교

Study4에서는 CoverPruner의 질문 가중 Coverage를 유지하면서 공간별 대표 토큰을 먼저 확보하는 방법을 비교했다. 그중 각 영역에서 질문 Attention이 가장 높은 토큰을 선택한 뒤 Coverage로 나머지 토큰을 추가하는 D가 가지치기 방법 중 가장 높은 성능을 기록했다.

| 방법 | 토큰 선택 방식 | Accuracy | F1-score |
|---|---|---:|---:|
| Full | 전체 시각 토큰 사용 | 86.33% | 84.47% |
| A | 전역 Coverage | 65.83% | 48.10% |
| B | Grid-Center + Coverage | 61.50% | 37.40% |
| C | Grid-Medoid + Coverage | 60.33% | 34.25% |
| D (제안 방법) | Grid Query Attention + Coverage | **69.17%** | **55.42%** |
| E | Grid-Vision Attention + Coverage | 58.67% | 29.94% |
| F | Grid-Constrained Coverage | 63.67% | 42.93% |

![Study4 Dev100의 방법별 성능과 A 대비 신뢰구간](study4/docs/figures/STUDY4_DEV100_RESULTS.svg)

굵은 글씨는 가지치기 방법 중 최고 성능을 표시한다. D는 기준선 A보다 Accuracy **+3.33%p**(95% CI **[+0.67, +6.17]%p**), F1-score **+7.32%p**(95% CI **[+1.46, +13.60]%p**) 높았다.

SmolVLM-256M-Instruct, Dev100 100장·600문항, K64 조건의 탐색적 평가다. 신뢰구간에 다중 비교 보정을 적용하지 않았다.

### Study5의 구성 요소별 비교

| 방법 | 토큰 선택 | Accuracy | F1-score |
|---|---|---:|---:|
| A | 전역 Coverage 64개 | 62.24% | 39.32% |
| D | 영역별 Query 25개 + Coverage 39개 | 65.61% | 47.59% |
| G | 전역 Query 25개 + Coverage 39개 | 67.09% | 51.25% |
| H | 전역 Query 상위 64개 | **75.32%** | 67.77% |
| I | 영역별 Query 25개 + 전역 Query 39개 | **75.32%** | **67.95%** |

![Study5 성능 및 신뢰구간](study5/docs/figures/STUDY5_CANDIDATE79_RESULTS.png)

위 표는 K64 다섯 방법의 본 평가다. 이후 같은 Candidate79 79장·474문항에서 별도로 실행한 Full의 Accuracy는 **83.76%**였다. 전역 Coverage(A)는 **62.24%**, 전역 Query 상위 64개(H)와 영역별 Query 25개에 전역 Query 39개를 더한 I는 각각 **75.32%**였다. H와 I는 각각 A보다 **13.08%p** 높고 Full보다 **8.44%p** 낮았다. [Study5 후속 Full 비교](study5/README.md#같은-candidate79에서의-후속-full-비교)

Study4에서 제안한 D는 Study5의 다른 평가 표본에서도 기준선 A보다 정확도가 **3.38%p** 높았다. 그러나 공간 제약과 Coverage의 효과를 분리한 Study5에서는 질문 Attention만으로 선택하는 H가 D보다 정확도가 **9.70%p** 높았다. D의 기준선 대비 개선은 다시 관찰됐으며, 그 개선에 제안한 결합 방식이 얼마나 기여했는지는 추가 검증이 필요하다. 각 차이는 해당 실험 안에서 동일한 평가 표본으로 계산했다.

이 결과는 단일 SmolVLM 모델과 K64, POPE Random의 탐색적 Candidate79 평가에 한정된다. Candidate79의 완전한 독립성은 미확정이다. 종단간 추론 효율은 검증하지 않았다. 주 비교 외 신뢰구간은 다중 비교 보정 없이 해석했다.

## 5. 연구를 통해 확인한 점

공간별 최소 토큰 보장으로 빈 영역을 줄일 수 있었지만, 그것만으로 정확도 개선이 보장되지는 않았다.

표현 커버리지의 증가 역시 실제 질문 응답 정확도의 증가와 반드시 일치하지 않았다. 질문 관련성을 가중치로 반영한 이후에도 이와 같은 차이가 관찰됐다.

이번 모델과 평가 조건에서는 질문 관련 Attention을 직접 이용하는 방법이 높은 정확도를 보였다. 다만 선택된 토큰이 실제 정답 객체의 정보를 얼마나 보존했는지는 직접 측정하지 않았고, 공간 제약이나 커버리지가 다른 질문 유형에서도 불필요하다고 일반화할 수 없다.

연구의 핵심은 특정 가지치기 알고리즘의 우위를 주장하는 것이 아니라, 제한된 토큰 예산에서 어떤 정보를 남겨야 하는지 알아보기 위해 기존 선택 기준의 역할을 분리하고 검증하는 데 있다.

## 6. 연구 환경 및 재현

| 항목 | 환경 |
|---|---|
| 모델 | [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) |
| GPU | NVIDIA GTX 1660 SUPER 6GB |
| 주요 평가 데이터 | [COCO](https://cocodataset.org/#download), [POPE Random](https://github.com/RUCAIBox/POPE) |
| 주요 토큰 예산 | 64개 |
| Study4·5 기록 환경 | Python 3.11.15, PyTorch 2.13.0+cu126, Transformers 5.15.1 |

실험별 실행 조건과 재현 명령은 아래 안내에 모았다. 공개 집계 자료로 일부 지표와 신뢰구간을 검산할 수 있다. 전체 GPU 평가에는 원본 이미지, 고정 평가 입력, 모델과 일부 비공개 코드가 필요하다. [실험별 재현과 공개 범위](docs/PORTFOLIO_REPRODUCIBILITY.md)

## 7. 후속 연구 방향

**왜 CoverPruner 원논문과 본 연구에서 상반된 결과가 나타났는가?**

- 원논문과 본 연구의 구현 차이를 점검한다.
- 질문 Attention 가중치의 영향을 분석한다.
- 토큰 예산을 128개, 256개 등으로 변경해 압축률에 따른 성능 변화를 비교한다.
- 선택된 토큰과 실제 질문 대상 객체 위치를 비교해 정보 보존 가설을 직접 검증한다.
- 독립 평가 집합에서 다시 검증하고, 객체 존재 여부 외에도 공간 관계, 개수, OCR 등 다양한 질문 유형을 비교한다.
- 다른 VLM 구조와 모델 규모에서 선택 방식의 상대 성능을 비교한다.
- 방법별 독립 실행을 통해 선택 비용과 전체 추론 속도, GPU 메모리를 측정한다.

위 내용은 후속 연구 계획이며 완료된 실험 결과가 아니다.

## 8. 저장소 구조

```text
vlm-token-efficiency/
├── README.md
├── research/
│   ├── first_study/     # Study1 설명, 평가 집계 및 보고서
│   └── second_study/    # Study2 설명, 평가 집계 및 보고서
├── study4/              # Study4 설명, 코드, 결과 및 검증 기록
├── study5/              # Study5 설명, 코드, 결과 및 검증 기록
├── src/                 # 공통 또는 기존 연구 코드
├── results/             # 기존 공개 실험 결과
├── environment/         # 실행 환경 자료
├── tests/               # 검증 코드
├── tools/               # 집계 검산 및 보조 도구
├── docs/                # 상세 문서 및 공개 범위
├── LICENSE
└── NOTICE
```

## 참고 논문 및 자료

- [S²Prune — Spatially Structured Visual Token Pruning for Multimodal Large Language Models](https://arxiv.org/abs/2609.01224v1) — 공간 분할, 지역별 토큰 배분 및 ERC 기반 선택
- [CoverPruner — Who Speaks for the Pruned? Visual Token Pruning as Coverage Optimization](https://arxiv.org/abs/2609.03158v1)
- [FastV](https://arxiv.org/abs/2403.06764)
- [LLaVA-PruMerge](https://arxiv.org/abs/2403.15388)
- [POPE](https://aclanthology.org/2023.emnlp-main.20/)

공개 자료와 코드는 기존 [LICENSE](LICENSE) 및 [NOTICE](NOTICE), 실험별 공개 범위에 따른다.
