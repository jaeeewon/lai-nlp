# Report - Sentiment Analysis

- Language & AI융합전공 202402050 최재원
- repository: [github:jaeeewon/lai-nlp](https://github.com/jaeeewon/lai-nlp)

---

## 전처리 방식

- 데이터셋은 제시된 권장 데이터셋인 **IMDB Movie Reviews Dataset**을 이용함
- 특별한 전처리는 없으며, 주어진 텍스트 전부를 임베딩 모델에 입력으로 줌
- 8:1:1의 비율로 train/validation/test 분리
  - 각각 40k, 5k, 5k

---

## 사용한 모델

- **model:** [Qwen/Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) (frozen)
- **classifier:** 4096 -> 256 -> 2

```python
class Classifier(nn.Module):
    def __init__(self, input_dim=4096, hidden_dim=256, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.net(x)
```

---

## 하이퍼파라미터

- **batch_size_emb**: 16
  - 임베딩 모델에 입력으로 주는 문장의 배치 사이즈
- **batch_size_train**: 128
  - classifier 모델 학습의 배치 사이즈
- **batch_size_eval**: 128
  - classifier 모델 평가의 배치 사이즈
- **epochs**: 50000
  - 충분히 큰 값으로 설정하고 early stopping 적용
  - 종료 조건: train_loss < 1e-5 or val_acc >= 0.999
- **lr**: 1e-5
  - AdamW optimizer 사용

---

## 실험 결과 및 분석

- 임베딩 모델이 충분히 강력하여 데이터만 충분하다면(여기서는 5만 개) 쉬운 downstream task에서는 간단한 classifier로도 좋은 성능을 낼 수 있음을 확인함
- 원본 데이터셋의 일부로 평가시에도 높은 점수를 기록했는데, 다른 데이터셋으로 평가했을 때도 좋은 성능을 냄을 확인함 (일반화 성능도 우수함)

---

## 오류 사례 예시

| True | Pred | Text |
|------|------|------|
| pos  | neg  | It's not Citizen Kane, but it does deliver. Cleavage, and lots of it.<br /><br />Badly acted and directed, poorly scripted. Who cares? I didn't watch it for the dialog. |
| pos  | neg  | This Wrestlemania just didn't do it for me. While some things, such as the battle royal and involvement of celebrities were a throwback to the good old days, so to speak, it seemed to be more of a highbrow "In Your House" than anything else. Above average...worth it for several matches such as the tag team title match, although worthy of note is that the title change meant nothing, as it was reversed the next night. |
| neg  | pos  | Great movie - especially the music - Etta James - "At Last". This speaks volumes when you have finally found that special someone. |
| neg  | pos  | im sure he doesnt need the money for a life saving operation or transplant. in all honesty i think this review qualifies as a better movie than 'bulletproof'. thanks for listening. |
