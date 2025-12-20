# Report - Sentiment Analysis

- Language & AI융합전공 202402050 최재원
- repository: [github:jaeeewon/lai-nlp](https://github.com/jaeeewon/lai-nlp)

---

## 전처리 방식

- 데이터셋은 **mshenoda/spam-messages**를 사용하였는데, 이는 제시된 데이터셋들 모두를 포함하였기 때문임
- **Qwen/Qwen3-Embedding-8B** 모델의 입력이 import 등으로 시작하는 경우 NaN 임베딩([NaN, ..., NaN])을 반환하여 loss를 0으로 만드는 문제가 있어 이를 필터링 함
  - importance of percentage boy: teri 12 me kitni age thi? girl: 97 boy: baap re! itne me to kisi gareeb k 2no bacche pass ho jate !!
  - importance of percentage boy tere 12th me kitne percentage the? girl 97 b baap re itne me to kisi gareeb k 2 bache pass ho jate
- 이외에 특별한 전처리는 없으며, 주어진 텍스트 전부를 임베딩 모델에 입력으로 줌
- 8:1:1의 비율로 train/validation/test 분리
  - 각각 40k, 5k, 5k

---

## 사용한 모델

- **model:** [Qwen/Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) (frozen)
  - prompt: "Instruct: Classify the intent of the following message as 'spam' or 'ham'. 'spam' includes phishing, scams, and suspicious social engineering. 'ham' includes personal plans and official service alerts.\nQuery: {x}"
- **classifier:** 4096 -> 2

```python
nn.Linear(4096, 2)
```

---

## 하이퍼파라미터

- **batch_size_emb**: 32
  - 임베딩 모델에 입력으로 주는 문장의 배치 사이즈
- **batch_size_train**: 128
  - classifier 모델 학습의 배치 사이즈
- **batch_size_eval**: 128
  - classifier 모델 평가의 배치 사이즈
- **epochs**: 10
  - 임베딩 모델의 좋은 표현을 학습 데이터셋에 살짝 맞추기 위해 적은 에포크를 적용
- **lr**: 1e-5
  - AdamW optimizer 사용

---

## 실험 결과 및 분석

- 임베딩 모델에게 지시를 주어 얻은 더 강력한 표현에 아주 작은 양의 학습을 진행함으로써 학습 데이터셋에만 의존하지 않는 모델을 얻을 수 있었음
- 원본 데이터셋에 대한 수치만을 높이면 일반화 성능이 떨어짐을 확인하여 적절한 에포크 수를 고려해 학습을 종료하는 게 중요함

---

## 오류 사례 예시

| True | Pred | Text |
|------|------|------|
| spam | ham  | join group plzz |
| ham  | spam | I always chat with you. In fact i need money can you raise me? |
| ham  | spam | you have received this email because the requester specified you as their manager . please click http : / / itcapps . corp . enron . com / srrs / auth / emaillink . asp ? id = 000000000079989 & page = approval to review and act upon this request . request id : 000000000079989 request create date : 12 / 26 / 01 9 : 53 : 43 am requested for : brian . redmond @ enron . com resource name : econnect - vpn tier 2 - full access resource type : applications |
