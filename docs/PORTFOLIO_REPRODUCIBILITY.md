
# 실험별 재현과 공개 범위

각 실험의 실행 환경, 공개 자료로 검산할 수 있는 범위, 원래 실험을 재실행하는 데 필요한 입력을 정리했다. 명령은 저장소 루트에서 실행하는 기준이다. 실험별 채점 방식과 평가 표본이 달라 정확도를 실험 간 직접 비교하지 않는다.

| 연구 | 공개 자료로 검증할 수 있는 범위 | 전체 평가 재실행에 필요한 자료 |
|---|---|---|
| Study1 | 예비 실험, 800개 본 평가와 320개 추가 비교의 보고서·집계, 일부 합성 검증 | 원래 이미지·평가 입력·응답, 공개 보류된 참조 및 의존 코드 |
| Study2 | 200장 이미지 단위 집계의 의미 기반·엄격 채점 지표와 부트스트랩 | 비공개 배분·대표 선택·Decoder 실행 경로 및 고정 평가 입력 |
| Study4 | Dev100 비식별 집계의 지표·신뢰구간 검산과 합성 CPU 검증 | 고정 Dev100 평가 목록, 원본 입력, 로컬 모델, 연구용 실행기 |
| Study5 | Candidate79 비식별 집계의 지표·신뢰구간 검산과 합성 CPU 검증 | 고정 후보 목록·노출 감사 자료, 원본 입력 및 로컬 모델 |

## Study1

실행 당시 SmolVLM-256M-Instruct, GTX 1660 SUPER, FP16·Eager Attention, Batch 1을 사용했다. 80장 본 평가와 같은 80장의 Floor 비교는 [Study1 README](../research/first_study/README.md), 30장 예비 실험은 [예비 결과](RESULTS.md)와 [공간 분포 분석](HETEROGENEITY.md)에 있다. 예비 분석의 그림과 집계는 본 평가와 표본이 다르다.

루트의 공개 검증에는 합성·Mock 입력을 사용하는 테스트가 포함된다. 비공개 자료가 필요한 테스트는 입력이 없으면 건너뛸 수 있다.

~~~console
python -B -m unittest discover -s tests -p "test_*.py" -v
~~~

관측 환경과 배포된 예제의 입출력·다운로드 조건은 [기존 재현 문서](REPRODUCIBILITY.md)와 [환경 기록](../environment/observed_versions.json)에 있다. 800개와 320개 비교의 원시 응답 재채점과 전체 GPU 재실행에는 별도 연구 자료가 필요하다.

## Study2

[Study2 README](../research/second_study/README.md)의 본 평가 지표는 200개 이미지의 저장된 판정 건수에서 다시 계산할 수 있다. 부트스트랩은 이미지별 6문항을 함께 추출해 기존 분석과 같은 10,000회·시드 42로 지표를 계산한다. [CPU 의존성](../research/requirements-summary.txt)

~~~console
python -B tools/reproduce_summary_cpu.py
python -B tools/reproduce_summary_cpu.py --bootstrap
~~~

집계 검산기는 모델 가중치와 비공개 참조 헬퍼를 불러오지 않는다. 원시 응답의 파서 재실행, 비공개 배분·Cell/ERC·GPU 경로는 [Study2 공개 범위](SECOND_STUDY_RELEASE_SCOPE.md)와 [코드 공개 범위](CODE_AVAILABILITY.md)를 따른다.

## Study4

[Study4 README](../study4/README.md)의 Dev100 지표와 이미지 단위 신뢰구간은 표준 라이브러리로 검산할 수 있다. 원문 응답이 필요한 재채점과 정답 전환 건수의 독립 재구성에는 별도 입력이 필요하다. [집계 출처](../study4/results/README.md)

~~~console
python -I -B study4/scripts/reproduce_dev100.py --bootstrap
python -I -B study4/scripts/run_cpu_tests.py
~~~

합성·소형 모델 테스트의 기준은 Python 3.11과 [CPU 의존성](../study4/requirements-cpu.txt)이다. 전체 GPU 평가에는 SmolVLM의 모델과 Processor, 공식 POPE Random·COCO 원본, 연구에서 고정한 Dev100 입력 목록과 실행기가 필요하다. [실행 정책](../study4/configs/evaluation.json) · [기능 검증 범위](../study4/docs/VALIDATION.md)

## Study5

[Study5 README](../study5/README.md)의 A·D·G·H·I 본 평가는 Candidate79 응답 2,370개를 집계했다. 공개된 비식별 이미지별 혼동행렬로 지표와 7개 비교의 부트스트랩 구간을 검산한다. 정답 전환 수는 공개 산출물 간 일치를 확인할 수 있으며, 개별 응답과 식별자가 필요한 원점 재구성에는 별도 입력이 필요하다. [비식별 집계](../study5/results/image_cluster_counts.csv) · [집계 출처](../study5/results/PROVENANCE.json)

~~~console
python -I -B -X utf8 study5/scripts/run_cpu_tests.py
python -I -B -X utf8 study5/scripts/reproduce_candidate79.py
~~~

[CPU 의존성](../study5/requirements-cpu.txt)에 버전 정보를 기록했다. 합성 테스트에는 Study4 선택기의 공개 사본과 작은 Mock 평가가 포함되며 모델·이미지 없이 실행할 수 있다.

[GPU 기능 검증 스크립트](../study5/scripts/smoke_gpu.py)는 검증용 이미지와 로컬 모델 스냅샷이 필요하다. 기본 경로는 입력 확인이며 실제 생성은 별도 실행 옵션을 사용한다. [후보 평가 실행기](../study5/scripts/run_p3b_candidates.py)는 고정 후보·개발 목록과 노출 감사 및 실행 준비 기록, 원래 POPE·COCO 입력과 모델 스냅샷이 필요하다. 두 실행기는 원래 절차의 진입점을 제공한다.

### 후속 Full 평가 집계

같은 Candidate79의 별도 Full 474개 응답은 [후속 집계](../study5/results/full_followup_summary.json)로 제공한다. 기존 후보 평가 검산 명령은 A·D·G·H·I의 2,370개 응답 집계를 대상으로 한다. 후속 집계의 혼동행렬에서 정확도·정밀도·재현율·F1을, 방법별 점수에서 Full 대비 차이를 검산할 수 있다. 후속 95% 신뢰구간은 기존 분석에 저장된 값이다. 후속의 이미지별 집계는 공개 범위 밖이므로 공개본에서 구간을 다시 계산하려면 추가 자료가 필요하다. [검산 정의와 비교 조건](../study5/docs/STUDY5_FULL_FOLLOWUP_VALIDATION.md)

## 기록과 이용 조건

Study4·5의 기록 환경은 Python 3.11.15, PyTorch 2.13.0+cu126, Transformers 5.15.1, GTX 1660 SUPER 6GB다. 본 평가는 Batch 1·No Padding, FP16·SDPA, Greedy 최대 10토큰으로 실행했다. 좌측 패딩의 FP16 수치 일치 문제는 남아 있다. Python 패키지의 기록 버전과 설치 조건은 각 실험의 의존성 파일과 기존 문서를 따른다. [PyTorch CPU 배포 안내](https://pytorch.org/get-started/locally/)

기존 상세 안내는 [개편 전 루트 README](https://github.com/dongeunk/vlm-token-efficiency/blob/5e5af236e8601e1ccd2495fbf9628fad4f82a728/README.md)와 각 보고서에 보존한다. 모델·데이터의 이용 조건은 각 배포처에서 확인한다. [SmolVLM-256M-Instruct의 기록 리비전](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/7e3e67edbbed1bf9888184d9df282b700a323964) · [POPE](https://github.com/RUCAIBox/POPE) · [COCO](https://cocodataset.org/#download)

연구 코드와 집계 자료의 공개 범위는 [LICENSE](../LICENSE), [NOTICE](../NOTICE), [라이선스 범위](LICENSING.md), [공개 정책](ETHICS_AND_RELEASE_SCOPE.md), [공개 제외 목록](../EXCLUSIONS.md)을 따른다. 논문은 원 출처로 연결한다.

<!-- SPDX-License-Identifier: Apache-2.0 -->
