
# DisasterWatch benchmark

Binary classification of disaster-related tweets for CCS3356. Every number in the tables below was computed from a model that was trained in this run. Cells say **not measured** or **failed** when that step did not finish. Nothing here is a simulated prediction.

## Data

Source URL: `https://raw.githubusercontent.com/Krishnarohith10/nlp-getting-started/master/train.csv`. Kaggle credentials were not available, so the labelled `train.csv` was taken from this public mirror of the NLP Getting Started training file. The Kaggle unlabelled `test.csv` was not downloaded and was not scored.

Verified raw file: 7613 rows, columns `['id', 'keyword', 'location', 'text', 'target']`, class counts `{'0': 4342, '1': 3271}`, id range 1–10873, 987712 bytes. Known Kaggle train counts (7613 rows, 4342 not-disaster, 3271 disaster) matched.

Cleaning, before the split:

- Drop rows with missing or blank text.
- Replace http(s) and www URLs with the token 'httpurl'.
- Collapse whitespace. Do not lowercase, stem, lemmatize, or delete hashtags, mentions, emoji, or slang.
- Do not use keyword or location as model inputs.
- Build a dedupe key from the casefolded cleaned text so capitalization variants cannot cross the split.
- If one dedupe key has both labels, drop every row with that key.
- If one dedupe key remains more than once with the same label, keep the lowest id.

Row counts: start 7613; dropped missing/blank text 0; dropped empty after URL cleanup 0; conflicting-label texts 64 (228 rows removed); duplicate rows removed 476; rows after cleaning 6909 with class counts {'0': 4089, '1': 2820}.

Split protocol: Stratified practical subset of 2350 cleaned rows (1800 train / 300 validation / 250 held-out test), seed 42.

| Split | Rows | Class counts (0 / 1) | Disaster rate |
| --- | --- | --- | --- |
| train | 1800 | {'0': 1065, '1': 735} | 0.4083 |
| validation | 300 | {'0': 178, '1': 122} | 0.4067 |
| test | 250 | {'0': 148, '1': 102} | 0.4080 |

The same ids are in `results/split.json` (original id plus SHA-256 of the cleaned text). Held-out text overlap with train and validation was checked and rejected by the splitter if present. Cleaned population before the subset: {'n': 6909, 'class_counts': {'0': 4089, '1': 2820}, 'positive_rate': 0.40816326530612246}.

## Setup

Machine: Python 3.12.3, Linux-6.12.115+-x86_64-with-glibc2.39, 4 CPUs, RAM 16780607488 bytes. This is the cloud VM that produced the numbers, not the students' Intel i7.

CUDA available: False. GPU VRAM: not measured (no CUDA device; nvidia-smi is not available and torch.cuda.is_available() is false).

Hyperparameters (identical across the transformer runs that were launched):

- `seed`: `42`
- `practical_subset`: `True`
- `train_n`: `1800`
- `val_n`: `300`
- `test_n`: `250`
- `tfidf`: `{'lowercase': True, 'ngram_range': (1, 2), 'min_df': 2, 'max_features': 20000, 'sublinear_tf': True, 'strip_accents': None, 'token_pattern': '[@#]?[A-Za-z0-9_]+', 'dtype': 'float64'}`
- `nb_alpha`: `1.0`
- `logistic_regression`: `{'alpha': 1.0, 'solver': 'lbfgs', 'max_iter': 1000, 'random_state': 42}`
- `linear_svc`: `{'C': 1.0, 'dual': 'auto', 'max_iter': 5000, 'random_state': 42}`
- `svm_calibration`: `{'method': 'sigmoid', 'cv': 3, 'ensemble': False}`
- `transformer_models`: `{'distilbert': 'distilbert-base-uncased', 'bert_base': 'bert-base-uncased', 'bert_base_retrain': 'bert-base-uncased', 'bertweet': 'vinai/bertweet-base'}`
- `epochs`: `2`
- `max_length`: `128`
- `batch_size`: `8`
- `learning_rate`: `2e-05`
- `weight_decay`: `0.01`
- `warmup_ratio`: `0.1`
- `max_grad_norm`: `1.0`
- `mixed_precision`: `fp16 autocast only when CUDA is available; otherwise fp32`
- `ensemble_grid_step`: `0.1`
- `decision_threshold`: `0.5`

Metric definitions used in the tables:

- Positive class is disaster (`target = 1`). Precision, recall, and disaster F1 use that class. Macro F1 is the unweighted mean of the two classes.
- Classical training loss is log-loss of `predict_proba` on the training split. Classical training accuracy is `predict` on that split.
- Transformer training loss and training accuracy are from the last epoch with dropout left on. A separate eval-mode training accuracy (dropout off) is listed when the run finished.
- Linear SVM probabilities are Platt scaling via `CalibratedClassifierCV` (sigmoid, `cv=3`, `ensemble=False`) fit on the training split only. ROC-AUC uses those probabilities. The test split was not used to calibrate.
- Ensemble weights were chosen on validation macro-F1 with a step of 0.1, then frozen. Test metrics use that frozen weight.
- CPU inference is one tweet at a time, tokenization or vectorizing included, 5 warmup runs excluded, median of 20 timed runs.
- Peak RAM is `ru_maxrss` of that model's process. GPU VRAM was not measured because this machine has no CUDA device.

## Results

These tables are the earlier run: the stratified 1,800 / 300 / 250 subset, seed 42. The full cleaned labelled file is scored separately in **Full labelled set**.

| Model | Status | Train acc | Train loss | Val acc | Test acc | Test P | Test R | Test F1 | Macro F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multinomial NB | measured | 0.8822 | 0.3495 | 0.7733 | 0.7280 | 0.8036 | 0.4412 | 0.5696 | 0.6854 | 0.8016 |
| Logistic regression | measured | 0.8950 | 0.4267 | 0.7733 | 0.7480 | 0.7600 | 0.5588 | 0.6441 | 0.7245 | 0.7991 |
| Linear SVM | measured | 0.9928 | 0.1681 | 0.7767 | 0.7560 | 0.7303 | 0.6373 | 0.6806 | 0.7416 | 0.7840 |
| DistilBERT | measured | 0.8794 | 0.3292 | 0.8700 | 0.8120 | 0.7778 | 0.7549 | 0.7662 | 0.8045 | 0.8584 |
| BERT-base | measured | 0.8794 | 0.3380 | 0.8600 | 0.8080 | 0.7647 | 0.7647 | 0.7647 | 0.8013 | 0.8623 |
| BERT-base retrain | measured | 0.8794 | 0.3380 | 0.8600 | 0.8080 | 0.7647 | 0.7647 | 0.7647 | 0.8013 | 0.8623 |
| BERTweet | measured | 0.8717 | 0.3610 | 0.8767 | 0.7920 | 0.7551 | 0.7255 | 0.7400 | 0.7833 | 0.8355 |
| Ensemble (DistilBERT+BERTweet) | measured | 0.8978 | 0.2931 | 0.8767 | 0.7920 | 0.7551 | 0.7255 | 0.7400 | 0.7833 | 0.8355 |
| Ensemble (DistilBERT+BERT-base retrain) | measured | 0.9167 | 0.2448 | 0.8700 | 0.8080 | 0.7700 | 0.7549 | 0.7624 | 0.8007 | 0.8654 |
| Ensemble (BERT-base retrain+BERTweet) | measured | 0.9106 | 0.2409 | 0.8767 | 0.8120 | 0.7778 | 0.7549 | 0.7662 | 0.8045 | 0.8686 |

| Model | Status | Train seconds | CPU infer median | Disk size | Peak RSS | FP | FN | Errors | Test n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Multinomial NB | measured | 0.09 | 0.72 ms | 0.31 MB | 382.12 MB | 11 | 57 | 68 | 250 |
| Logistic regression | measured | 0.10 | 0.42 ms | 0.20 MB | 383.42 MB | 18 | 45 | 63 | 250 |
| Linear SVM | measured | 0.10 | 1.12 ms | 0.20 MB | 383.23 MB | 24 | 37 | 61 | 250 |
| DistilBERT | measured | 355.53 | 7.06 ms | 256.33 MB | 2187.63 MB | 22 | 25 | 47 | 250 |
| BERT-base | measured | 744.95 | 19.29 ms | 418.57 MB | 3436.61 MB | 24 | 24 | 48 | 250 |
| BERT-base retrain | measured | 699.10 | 19.91 ms | 418.57 MB | 3278.73 MB | 24 | 24 | 48 | 250 |
| BERTweet | measured | 720.66 | 15.70 ms | 516.47 MB | 3966.98 MB | 24 | 28 | 52 | 250 |
| Ensemble (DistilBERT+BERTweet) | measured | 0.03 | 27.72 ms | 772.79 MB | 1016.47 MB | 24 | 28 | 52 | 250 |
| Ensemble (DistilBERT+BERT-base retrain) | measured | 0.04 | 30.74 ms | 674.90 MB | 992.31 MB | 23 | 25 | 48 | 250 |
| Ensemble (BERT-base retrain+BERTweet) | measured | 0.03 | 46.22 ms | 935.04 MB | 1179.64 MB | 22 | 25 | 47 | 250 |

Confusion matrices are `[[TN, FP], [FN, TP]]` with labels `[0, 1]`.

| Model | Confusion matrix | False positives | False negatives |
| --- | --- | --- | --- |
| Multinomial NB | [[137, 11], [57, 45]] | 11 | 57 |
| Logistic regression | [[130, 18], [45, 57]] | 18 | 45 |
| Linear SVM | [[124, 24], [37, 65]] | 24 | 37 |
| DistilBERT | [[126, 22], [25, 77]] | 22 | 25 |
| BERT-base | [[124, 24], [24, 78]] | 24 | 24 |
| BERT-base retrain | [[124, 24], [24, 78]] | 24 | 24 |
| BERTweet | [[124, 24], [28, 74]] | 24 | 28 |
| Ensemble (DistilBERT+BERTweet) | [[124, 24], [28, 74]] | 24 | 28 |
| Ensemble (DistilBERT+BERT-base retrain) | [[125, 23], [25, 77]] | 23 | 25 |
| Ensemble (BERT-base retrain+BERTweet) | [[126, 22], [25, 77]] | 22 | 25 |

Transformer training detail (dropout-on last epoch vs a full eval-mode pass on the training split):

| Model | Last-epoch train acc (dropout on) | Train acc (dropout off) | Last-epoch train loss | Precision | Batch | Device |
| --- | --- | --- | --- | --- | --- | --- |
| DistilBERT | 0.8794 | 0.9139 | 0.3292 | fp32 | 8 | cpu |
| BERT-base | 0.8794 | 0.9139 | 0.3380 | fp32 | 8 | cpu |
| BERT-base retrain | 0.8794 | 0.9139 | 0.3380 | fp32 | 8 | cpu |
| BERTweet | 0.8717 | 0.8978 | 0.3610 | fp32 | 8 | cpu |

BERT-base retrain is a separate fine-tune of `bert-base-uncased` on this CPU, kept in its own row. This completion measured held-out accuracy 0.8080 and disaster F1 0.7647. Those classification metrics match the recorded BERT-base row, including the confusion matrix and epoch losses. The recorded row is unchanged. This row keeps its own training time and CPU inference. An earlier fine-tune on this machine scored accuracy 0.816 and disaster F1 0.7767; those weights are not this member.

## Ensemble

Each weight was chosen on validation macro-F1 with a step of 0.1, then frozen. The held-out test was scored once with that frozen weight. Training time for an ensemble row is only the weight search. Member fine-tuning time stays on the member rows and is not added again.

### Ensemble (DistilBERT+BERTweet)

Frozen weights: DistilBERT 0.0, BERTweet 1.0. Selection metric on validation: macro-F1 0.8710, validation accuracy 0.8767.
Held-out accuracy Wilson 95% interval: 0.7375–0.8377.

- Beats both members on validation macro-F1 (the selection metric): no (0.8710 vs DistilBERT 0.8644, BERTweet 0.8710).
- Beats both members on validation accuracy: no (0.8767 vs DistilBERT 0.8700, BERTweet 0.8767).
- Beats both members on test macro-F1: no (0.7833 vs DistilBERT 0.8045, BERTweet 0.7833).
- Beats both members on test accuracy: no (0.7920 vs DistilBERT 0.8120, BERTweet 0.7920).
- Beats both members on test disaster F1: no (0.7400 vs DistilBERT 0.7662, BERTweet 0.7400).

### Ensemble (DistilBERT+BERT-base retrain)

Frozen weights: DistilBERT 0.7, BERT-base retrain 0.3. Selection metric on validation: macro-F1 0.8648, validation accuracy 0.8700.
Held-out accuracy Wilson 95% interval: 0.7547–0.8520.

- Beats both members on validation macro-F1 (the selection metric): yes (0.8648 vs DistilBERT 0.8644, BERT-base retrain 0.8553).
- Beats both members on validation accuracy: no (0.8700 vs DistilBERT 0.8700, BERT-base retrain 0.8600).
- Beats both members on test macro-F1: no (0.8007 vs DistilBERT 0.8045, BERT-base retrain 0.8013).
- Beats both members on test accuracy: no (0.8080 vs DistilBERT 0.8120, BERT-base retrain 0.8080).
- Beats both members on test disaster F1: no (0.7624 vs DistilBERT 0.7662, BERT-base retrain 0.7647).

### Ensemble (BERT-base retrain+BERTweet)

Frozen weights: BERT-base retrain 0.6, BERTweet 0.4. Selection metric on validation: macro-F1 0.8713, validation accuracy 0.8767.
Held-out accuracy Wilson 95% interval: 0.7590–0.8556.

- Beats both members on validation macro-F1 (the selection metric): yes (0.8713 vs BERT-base retrain 0.8553, BERTweet 0.8710).
- Beats both members on validation accuracy: no (0.8767 vs BERT-base retrain 0.8600, BERTweet 0.8767).
- Beats both members on test macro-F1: yes (0.8045 vs BERT-base retrain 0.8013, BERTweet 0.7833).
- Beats both members on test accuracy: yes (0.8120 vs BERT-base retrain 0.8080, BERTweet 0.7920).
- Beats both members on test disaster F1: yes (0.7662 vs BERT-base retrain 0.7647, BERTweet 0.7400).


## Uncertainty

Intervals are 95% Wilson score intervals for accuracy on the held-out test split. They describe sampling uncertainty for a binomial accuracy. They are not a guarantee, and they ignore the dependence between models that share the same test rows.

| Model | Test n | Errors | 95% Wilson interval for accuracy |
| --- | --- | --- | --- |
| Multinomial NB | 250 | 68 | [0.670, 0.779] |
| Logistic regression | 250 | 63 | [0.691, 0.798] |
| Linear SVM | 250 | 61 | [0.699, 0.805] |
| DistilBERT | 250 | 47 | [0.759, 0.856] |
| BERT-base | 250 | 48 | [0.755, 0.852] |
| BERT-base retrain | 250 | 48 | [0.755, 0.852] |
| BERTweet | 250 | 52 | [0.737, 0.838] |
| Ensemble (DistilBERT+BERTweet) | 250 | 52 | [0.737, 0.838] |
| Ensemble (DistilBERT+BERT-base retrain) | 250 | 48 | [0.755, 0.852] |
| Ensemble (BERT-base retrain+BERTweet) | 250 | 47 | [0.759, 0.856] |

Fewest test errors among measured models: DistilBERT with 47 errors out of 250.
- Ensemble (BERT-base retrain+BERTweet) has 0 more test errors than DistilBERT.
- BERT-base has 1 more test errors than DistilBERT.
- BERT-base retrain has 1 more test errors than DistilBERT.
- Ensemble (DistilBERT+BERT-base retrain) has 1 more test errors than DistilBERT.
- BERTweet has 5 more test errors than DistilBERT.
- Ensemble (DistilBERT+BERTweet) has 5 more test errors than DistilBERT.
- Linear SVM has 14 more test errors than DistilBERT.
- Logistic regression has 16 more test errors than DistilBERT.
- Multinomial NB has 21 more test errors than DistilBERT.

## Charts

![accuracy_f1.png](results/figures/accuracy_f1.png)

![training_time.png](results/figures/training_time.png)

![inference_time.png](results/figures/inference_time.png)

![model_size.png](results/figures/model_size.png)

![accuracy_vs_cost.png](results/figures/accuracy_vs_cost.png)

## Failures

Every configured model finished and has measured test metrics.

## Explainable AI

Examples were taken from the held-out test split only.
- Selection note: No held-out test tweet matched the rule for: non-disaster use of earthquake

| Id | Label | Why it was picked | Cleaned text |
| --- | --- | --- | --- |
| 4768 | 1 | actual disaster description | Red Cross re-opens shelter at Bickleton School after 25 homes evacuated in &amp; around Roosevelt WA due to wildfire. #LiveOnK2 |
| 5524 | 1 | actual disaster description | Today (August 6th) is the 70th anniversary of A-Bomb 'Little Boy' been dropped on Hiroshima.70000 killed outright as the city was flattened |
| 82 | 0 | figurative or non-disaster ablaze | They sky was ablaze tonight in Los Angeles. I'm expecting IG and FB to be filled with sunset shots if I know my peeps!! |
| 2386 | 0 | slang | My portable closet has collapsed 3x and it finally broke and my mom said 'maybe u should get rid of some clothes' lol how about no |
| 7952 | 1 | hashtags | Yay I can feel the wind gearing up for a rainstorm in #Vancouver!! Bring it on #drought #deadgrassandflowers #wildfires |
| 62 | 0 | misleading or ambiguous disaster wording | Had an awesome time visiting the CFC head office the ancop site and ablaze. Thanks to Tita Vida for taking care of us ?? |
| 4356 | 1 | earthquake wording (no not-disaster earthquake tweet is in this test split) | Some of the aftershocks can be just as big as the initial earthquake.~ httpurl |

### lime_logreg

Status: **measured**.

Total wall clock: 1.01 s. Samples per explanation: 800.

| Test id | LIME seconds | P(disaster) | Predicted label |
| --- | --- | --- | --- |
| 4768 | 0.03 s | 0.7178 | 1 |
| 5524 | 0.03 s | 0.5894 | 1 |
| 82 | 0.03 s | 0.1343 | 0 |
| 2386 | 0.03 s | 0.2520 | 0 |
| 7952 | 0.02 s | 0.2861 | 0 |
| 62 | 0.03 s | 0.2998 | 0 |
| 4356 | 0.02 s | 0.4184 | 0 |

- id 4768 (actual disaster description): in (+0.065), after (+0.061), evacuated (+0.048), homes (+0.047), wildfire (+0.040), WA (-0.040), due (+0.034), re (-0.034)
- id 5524 (actual disaster description): flattened (-0.058), Hiroshima (+0.058), killed (+0.055), the (-0.048), of (+0.042), city (+0.039), Bomb (+0.023), on (+0.022)
- id 82 (figurative or non-disaster ablaze): I (-0.114), my (-0.065), in (+0.058), m (-0.033), They (-0.028), and (-0.021), was (+0.019), sunset (+0.019)
- id 2386 (slang): My (-0.058), collapsed (+0.057), my (-0.052), about (-0.033), should (-0.029), of (+0.024), how (-0.022), u (+0.021)
- id 7952 (hashtags): I (-0.116), up (-0.071), in (+0.069), wind (+0.061), can (-0.048), feel (-0.034), on (+0.033), it (-0.032)
- id 62 (misleading or ambiguous disaster wording): head (-0.037), time (-0.033), and (-0.024), awesome (-0.023), of (+0.023), to (-0.022), taking (+0.019), an (+0.019)
- id 4356 (earthquake wording (no not-disaster earthquake tweet is in this test split)): can (-0.066), earthquake (+0.062), just (-0.061), of (+0.051), the (-0.050), Some (+0.047), as (-0.041), httpurl (+0.039)

### lime_distilbert

Status: **measured**.

Total wall clock: 4.93 s. Samples per explanation: 100.

| Test id | LIME seconds | P(disaster) | Predicted label |
| --- | --- | --- | --- |
| 4768 | 0.64 s | 0.9792 | 1 |
| 5524 | 0.54 s | 0.9767 | 1 |
| 82 | 0.65 s | 0.0838 | 0 |
| 2386 | 0.55 s | 0.0480 | 0 |
| 7952 | 0.56 s | 0.9672 | 1 |
| 62 | 0.53 s | 0.0686 | 0 |
| 4356 | 0.36 s | 0.9655 | 1 |

- id 4768 (actual disaster description): wildfire (+0.240), evacuated (+0.170), homes (+0.143), Roosevelt (-0.105), shelter (+0.100), due (-0.081), after (+0.077), around (-0.072)
- id 5524 (actual disaster description): killed (+0.217), Hiroshima (+0.147), Bomb (+0.138), flattened (+0.112), 70000 (+0.089), anniversary (-0.087), been (-0.081), A (-0.066)
- id 82 (figurative or non-disaster ablaze): They (-0.044), ablaze (+0.040), sunset (+0.025), sky (+0.024), shots (-0.023), was (+0.021), with (-0.015), Angeles (+0.015)
- id 2386 (slang): and (+0.014), collapsed (+0.010), clothes (-0.009), should (-0.008), closet (+0.008), 3x (-0.008), finally (-0.006), mom (+0.006)
- id 7952 (hashtags): wildfires (+0.277), rainstorm (+0.235), feel (+0.097), it (+0.082), the (+0.080), Vancouver (+0.075), drought (+0.073), on (-0.065)
- id 62 (misleading or ambiguous disaster wording): CFC (+0.058), ablaze (+0.054), awesome (-0.053), site (+0.051), an (-0.047), and (-0.040), ancop (-0.034), visiting (+0.032)
- id 4356 (earthquake wording (no not-disaster earthquake tweet is in this test split)): earthquake (+0.798), httpurl (+0.030), as (+0.027), of (+0.022), the (+0.021), Some (+0.019), be (-0.012), can (-0.011)

### lime_ensemble

Status: **not_run**.

Error: `Ensemble LIME needs both fine-tuned members and a frozen validation weight.`

### shap_logreg

Status: **measured**.

Total wall clock: 0.03 s. Samples per explanation: n/a.

| Test id | SHAP seconds |
| --- | --- |
| 4768 | 0.004 s |
| 5524 | 0.005 s |
| 82 | 0.004 s |
| 2386 | 0.003 s |
| 7952 | 0.003 s |
| 62 | 0.003 s |
| 4356 | 0.003 s |

- id 4768 (actual disaster description): after (+0.207), evacuated (+0.204), homes (+0.194), in (+0.191), wildfire (+0.181), due to (+0.116), due (+0.116), re (-0.092)
- id 5524 (actual disaster description): hiroshima (+0.175), killed (+0.174), flattened (-0.151), city (+0.125), httpurl (-0.085), anniversary of (+0.078), i (+0.073), bomb (+0.066)
- id 82 (figurative or non-disaster ablaze): i (-0.475), my (-0.293), in (+0.197), i m (-0.135), they (-0.127), m (-0.119), sky (-0.110), know (-0.091)
- id 2386 (slang): my (-0.438), collapsed (+0.214), about (-0.124), should (-0.117), and (-0.117), broke (-0.090), httpurl (-0.085), how (-0.083)
- id 7952 (hashtags): i (-0.260), in (+0.203), up (-0.199), can (-0.157), feel (-0.120), up for (-0.113), wind (+0.109), i can (-0.097)
- id 62 (misleading or ambiguous disaster wording): head (-0.142), time (-0.126), awesome (-0.106), of us (-0.096), of (+0.089), thanks (-0.086), httpurl (-0.085), and (-0.075)
- id 4356 (earthquake wording (no not-disaster earthquake tweet is in this test split)): earthquake (+0.201), can (-0.150), just (-0.131), some of (+0.121), initial (+0.112), of (+0.086), i (+0.073), as the (-0.069)

### coefficients

Status: **measured**.

Coefficient sort time: 0.0004 s.

Top positive n-grams (toward disaster):

| n-gram | coefficient |
| --- | --- |
| in | 2.1214 |
| fire | 1.4893 |
| fires | 1.3751 |
| california | 1.3623 |
| httpurl | 1.3447 |
| after | 1.1863 |
| in the | 1.0986 |
| explosion | 1.0502 |
| train | 1.0222 |
| heat | 0.9830 |
| nuclear | 0.9777 |
| of | 0.9725 |
| killed | 0.9615 |
| over | 0.9446 |
| storm | 0.9396 |

Top negative n-grams (toward not-disaster):

| n-gram | coefficient |
| --- | --- |
| i | -2.7389 |
| you | -2.5005 |
| my | -1.9609 |
| me | -1.2361 |
| good | -1.0369 |
| up | -1.0155 |
| song | -1.0031 |
| his | -0.9784 |
| destruction | -0.9492 |
| so | -0.9388 |
| what | -0.8831 |
| new | -0.8827 |
| your | -0.8645 |
| let | -0.8541 |
| want | -0.8496 |

### What the explanations showed

Seven held-out tweets were explained. There is no not-disaster earthquake tweet in this 250-row test split, so the earthquake example is a real aftershock tweet labelled disaster (id 4356). LIME used 800 samples for logistic regression and 100 samples for DistilBERT, both with seed 42. SHAP used `LinearExplainer` on the logistic regression in TF-IDF space (40-row background). Ensemble LIME was not rerun after BERTweet finished. The logistic regression and DistilBERT explanations below are the earlier measurements.

On the wildfire evacuation (id 4768, label 1) both models predict disaster. Logistic regression LIME's largest weights are the function words "in" and "after", then "evacuated", "homes", and "wildfire". DistilBERT LIME puts "wildfire" (+0.240), "evacuated" (+0.170), and "homes" (+0.143) at the top. SHAP on the linear model agrees that those content n-grams push toward disaster, and it does so in 0.004 s versus 0.64 s for DistilBERT LIME.

The Hiroshima tweet (id 5524) shows a real disagreement inside the linear explanation: LIME and SHAP give "killed" and "Hiroshima" positive weight, but "flattened" is negative in both. DistilBERT LIME gives positive weight to "killed", "Hiroshima", "Bomb", and "flattened", and its probability is 0.977 against 0.589 for logistic regression.

Two label-1 tweets that logistic regression misses are clearer under DistilBERT. The hashtag rainstorm (id 7952, "bring it on #wildfires") is predicted not-disaster by logistic regression (0.286), with LIME dominated by "I" and "up". DistilBERT predicts disaster (0.967) and assigns +0.277 to "wildfires" and +0.235 to "rainstorm". The aftershock tweet (id 4356) is 0.418 for logistic regression, with "earthquake" positive but "can" and "just" larger and negative. DistilBERT predicts disaster (0.965) and gives "earthquake" +0.798.

The sunset "ablaze" tweet (id 82, label 0) is correctly not-disaster for both. Logistic regression's top LIME tokens are "I" and "my"; "ablaze" is not in the top six. DistilBERT gives "ablaze" a small positive weight (+0.040) while the probability stays 0.084. The place-name "ablaze" visit (id 62, label 0) is the same pattern: both predict not-disaster, and only DistilBERT surfaces "ablaze" as a small positive cue. The slang closet tweet (id 2386, label 0) is correct for both. Logistic regression gives "collapsed" a positive disaster weight that is offset by "My"/"my". DistilBERT's LIME weights on that tweet are all under 0.02, so the local explanation is flat even though the probability is 0.048. With only 100 samples, those small weights should be read as a rough sketch.

Global logistic coefficients (4,665 TF-IDF terms; the 20,000 cap was not reached) put "fire", "fires", "california", "explosion", "nuclear", and the URL token on the disaster side, and first-person pronouns ("i", "you", "my", "me") plus "song" on the other side. "destruction" has a negative coefficient (−0.949) on this training split. That is a useful warning: the linear explanation is faithful to the model, and the model is using pronouns and a few content words, not a clean disaster lexicon. Coefficient sorting took 0.0004 s. SHAP for all seven tweets took 0.031 s. Logistic regression LIME took 1.01 s total. DistilBERT LIME took 4.93 s total.

For a marker, the linear tools are fast enough to run on every keystroke and they show why the linear model is wrong when it is wrong. DistilBERT LIME, on these seven tweets, pointed at the disaster content more often, including the two misses above. It is still a local approximation, and it was about five times slower than logistic regression LIME on CPU.

Explanation figures written during the run:

![logreg_coefficients](results/xai/logreg_coefficients.png)

![shap_logreg_example](results/xai/shap_logreg_example.png)

![lime_distilbert_2386](results/xai/lime_distilbert_2386.png)

![lime_distilbert_4356](results/xai/lime_distilbert_4356.png)

![lime_distilbert_4768](results/xai/lime_distilbert_4768.png)

![lime_distilbert_5524](results/xai/lime_distilbert_5524.png)

## Feasibility for the student group

The group has an Intel i7 with 16 GB RAM, free Colab or Kaggle GPUs, possibly an RTX 2050 or 3050, three people, and no budget. Timings below were measured on this VM (4 vCPU, about 15 GB RAM, no GPU). They were not re-timed on an i7 or a T4.

| Approach | Training evidence | Offline CPU inference | Free GPU |
| --- | --- | --- | --- |
| Multinomial NB | trained on this CPU in 0.1 s; peak RSS 382.12 MB | yes, local `predict` / forward, no paid API | notebook has the same training code |
| Logistic regression | trained on this CPU in 0.1 s; peak RSS 383.42 MB | yes, local `predict` / forward, no paid API | notebook has the same training code |
| Linear SVM | trained on this CPU in 0.1 s; peak RSS 383.23 MB | yes, local `predict` / forward, no paid API | notebook has the same training code |
| DistilBERT | trained on this CPU in 355.5 s; peak RSS 2187.63 MB. Free-GPU fit was not measured here; the notebook turns on fp16 when CUDA exists. | yes, local `predict` / forward, no paid API | notebook has the same training code |
| BERT-base | trained on this CPU in 744.9 s; peak RSS 3436.61 MB. Free-GPU fit was not measured here; the notebook turns on fp16 when CUDA exists. | yes, local `predict` / forward, no paid API | notebook has the same training code |
| BERT-base retrain | trained on this CPU in 699.1 s; peak RSS 3278.73 MB. Free-GPU fit was not measured here; the notebook turns on fp16 when CUDA exists. | yes, local `predict` / forward, no paid API | notebook has the same training code |
| BERTweet | trained on this CPU in 720.7 s; peak RSS 3966.98 MB. Free-GPU fit was not measured here; the notebook turns on fp16 when CUDA exists. | yes, local `predict` / forward, no paid API | notebook has the same training code |
| Ensemble (DistilBERT+BERTweet) | trained on this CPU in 0.0 s; peak RSS 1016.47 MB. Weight search is cheap; cost is the two fine-tunes. | yes, local `predict` / forward, no paid API | notebook has the same training code |
| Ensemble (DistilBERT+BERT-base retrain) | trained on this CPU in 0.0 s; peak RSS 992.31 MB. Weight search is cheap; cost is the two fine-tunes. | yes, local `predict` / forward, no paid API | notebook has the same training code |
| Ensemble (BERT-base retrain+BERTweet) | trained on this CPU in 0.0 s; peak RSS 1179.64 MB. Weight search is cheap; cost is the two fine-tunes. | yes, local `predict` / forward, no paid API | notebook has the same training code |

Streamlit prototype: Exercised with Streamlit's AppTest on 15 Dec 2026 (UTC), not a manual browser session. A wildfire sentence was entered and Classify was clicked. Multinomial NB, logistic regression, and linear SVM all loaded from models/ and returned the disaster label, with P(disaster) 0.726, 0.713, and 0.954. The on-demand LIME checkbox rendered and was not clicked in this check. No paid API was called.

## Recommendation

Use fine-tuned DistilBERT as the classifier. On the shared 250-tweet test split its accuracy is 0.812 and its disaster F1 is 0.766 (47 errors). The BERT-base retrain + BERTweet soft vote ties those two point estimates and does not reduce the error count. BERT-base and the separate BERT-base retrain each have 48 errors, the DistilBERT + BERT-base retrain soft vote has 48, BERTweet and the DistilBERT+BERTweet soft vote have 52, the calibrated linear SVM has 61, logistic regression has 63, and Naive Bayes has 68. The DistilBERT weights were retrained on the same seed-42 split because the saved transformer files are gitignored. Classification metrics matched the earlier measured DistilBERT run. This retrain's fine-tuning loop took 356 s in fp32, the saved model is 256 MB, CPU inference was 7.06 ms per tweet, and peak process RSS was 2,188 MB. BERT-base was within one test error of DistilBERT but took 745 s, 419 MB on disk, and 19.3 ms per tweet. The 95% Wilson intervals for accuracy overlap (DistilBERT about 0.76–0.86, BERTweet and the ensemble about 0.74–0.84, SVM about 0.70–0.81, logistic regression about 0.69–0.80), so this test set does not separate them cleanly. The recommendation follows the measured point estimates plus the cost gap, not a claim of a significant difference.

Logistic regression stays in the project as the explanation baseline, not as the final classifier. Its coefficients and SHAP values are immediate and show the real linear cues (disaster content words mixed with pronouns and function words). The linear SVM had a training accuracy of 0.993 against a test accuracy of 0.756, so it is a weak choice for a demo even though its test F1 is the best of the three TF-IDF models. Naive Bayes' disaster recall was 0.44 (57 false negatives).

`vinai/bertweet-base` was fine-tuned with the same settings as DistilBERT: 2 epochs, max length 128, batch 8, learning rate 2e-5, seed 42, fp32 on CPU. The fine-tuning loop took 721 s. The saved model is 516 MB, CPU inference was 15.70 ms per tweet, and peak process RSS was 3,967 MB. Held-out test accuracy is 0.792 and disaster F1 is 0.740 (52 errors, Wilson interval about 0.74–0.84). Validation macro-F1 was 0.871, above DistilBERT's 0.864.

The soft-vote weight was chosen on validation macro-F1 with a step of 0.1, then frozen. The grid's best weight is 0.0 on DistilBERT and 1.0 on BERTweet (validation macro-F1 0.871). The frozen ensemble therefore copies BERTweet on every split. It does not beat both members on validation macro-F1, validation accuracy, test accuracy, test macro-F1, or test disaster F1: it ties BERTweet and is behind DistilBERT on the held-out test (accuracy 0.792 vs 0.812, disaster F1 0.740 vs 0.766). Weight search took 0.03 s. CPU inference of the sequential soft vote was 27.72 ms per tweet. Disk size is the sum of the two member directories, 773 MB. Peak RSS of the ensemble process, measured while both members were loaded for that timed vote, was 1,016 MB.

BERT-base was fine-tuned again on this CPU with the same hyperparameters and stored as its own row, BERT-base retrain. The recorded BERT-base row is unchanged (accuracy 0.808, disaster F1 0.7647, 48 errors, 745 s, 19.29 ms, 418.57 MB). This completion reproduced those classification metrics, including the confusion matrix, log loss, and epoch losses. Its fine-tuning loop took 699.10 s, CPU inference was 19.91 ms per tweet, disk size is 418.57 MB, and peak process RSS was 3,278.73 MB. An earlier fine-tune on this machine scored accuracy 0.816 and disaster F1 0.7767. Those weights are not this row and are not an ensemble member.

Two more soft votes were fit on validation macro-F1 only (0.1 grid), then the held-out test was scored once. DistilBERT + BERT-base retrain froze at DistilBERT 0.7 and BERT-base retrain 0.3 (validation macro-F1 0.8648, validation accuracy 0.8700). It beats both members on validation macro-F1. It does not beat both on validation accuracy: it ties DistilBERT at 0.8700. On the held-out test it does not beat both members. Test accuracy is 0.808, disaster F1 is 0.7624, macro F1 is 0.8007, ROC-AUC is 0.8654, with 23 false positives and 25 false negatives. The Wilson 95% interval for accuracy is 0.7547–0.8520. Weight search took 0.04 s. CPU inference was 30.74 ms per tweet. Disk size is the sum of the member directories, 674.90 MB.

BERT-base retrain + BERTweet froze at BERT-base retrain 0.6 and BERTweet 0.4 (validation macro-F1 0.8713, validation accuracy 0.8767). It beats both members on validation macro-F1. It does not beat both on validation accuracy: it ties BERTweet at 0.8767. On the held-out test it does beat both members: accuracy 0.812, disaster F1 0.7662, macro F1 0.8045, ROC-AUC 0.8686, 22 false positives and 25 false negatives. The Wilson 95% interval for accuracy is 0.7590–0.8556. Those accuracy and disaster-F1 point estimates tie DistilBERT, so the ensemble does not improve on the recommended classifier. Weight search took 0.03 s. CPU inference was 46.22 ms per tweet. Disk size is 935.04 MB.

A free T4 was not used here, so T4 minutes are not measured. The same 2-epoch, length-128, batch-8 loop is in the notebook and turns on fp16 when CUDA is present. CPU inference for DistilBERT, BERTweet, and the ensemble ran offline with no API. The Streamlit file loads the three classical pipelines and was exercised with Streamlit's AppTest, not in a browser; it does not load DistilBERT yet. Adding that load is a small local change once `models/distilbert/` exists, and the measured 7.06 ms forward pass is in range for an on-demand button on a 16 GB laptop.

## Reproduce

Local: `python scripts/run_benchmark.py` from the repository root after installing `requirements.txt`.
Colab: open `notebooks/disasterwatch_benchmark.ipynb`, select a T4 GPU, and run all cells.
Saved weights under `models/` are gitignored. `results/metrics.json` and `results/split.json` are the measured record.

## Full labelled set

This section is separate from the 1,800 / 300 / 250 tables above. Every cleaned labelled row from the same public train file was split stratified 65/15/20 with seed 42. Duplicate cleaned text cannot sit in more than one split. Kaggle's unlabelled test.csv was not read. The saved models were loaded and scored. Their weights were not updated.

Split sizes: train 4490, validation 1037, test 1382. Class counts on the test split: {'0': 818, '1': 564}. Ids and text hashes are in `results/full_labelled/split.json`.

Ensemble weights were chosen on the earlier 300-row validation split and were kept frozen. They were not searched again on this validation split. The accuracy below is this new test split only.

BERT-base in this section is the on-disk fine-tune at `models/bert_base_retrain` (`bert-base-uncased`). `models/bert_base` is not on disk, so the recorded original checkpoint could not be loaded. These weights were not fine-tuned again.

| Model | Status | Test accuracy | Disaster F1 | FP | FN | Frozen weight |
| --- | --- | --- | --- | --- | --- | --- |
| Multinomial NB | measured | 76.6% | 0.6259 | 31 | 293 | models/multinomial_nb/pipeline.joblib from the 1,800-row fit. Not refit. |
| Logistic regression | measured | 75.8% | 0.6550 | 87 | 247 | models/logreg_tfidf/pipeline.joblib from the 1,800-row fit. Not refit. |
| Linear SVM | measured | 76.1% | 0.6927 | 138 | 192 | models/linear_svc/pipeline.joblib from the 1,800-row fit. Not refit. |
| DistilBERT | measured | 82.3% | 0.7757 | 102 | 142 | models/distilbert, the saved distilbert-base-uncased fine-tune. Not updated. |
| BERT-base (on-disk fine-tune) | measured | 83.0% | 0.7892 | 111 | 124 | models/bert_base is not on disk. Scored the saved bert-base-uncased fine-tune in models/bert_base_retrain. Not updated. |
| BERTweet | measured | 83.2% | 0.7917 | 109 | 123 | models/bertweet, the saved vinai/bertweet-base fine-tune. Not updated. |
| Ensemble (DistilBERT+BERTweet) | measured | 83.2% | 0.7917 | 109 | 123 | Frozen from the earlier validation search: DistilBERT 0.0, BERTweet 1.0. Not refit. |
| Ensemble (DistilBERT+BERT-base retrain) | measured | 82.7% | 0.7813 | 102 | 137 | Frozen from the earlier validation search: DistilBERT 0.7, BERT-base retrain 0.3. Not refit. |
| Ensemble (BERT-base retrain+BERTweet) | measured | 83.2% | 0.7929 | 112 | 120 | Frozen from the earlier validation search: BERT-base retrain 0.6, BERTweet 0.4. Not refit. |

Train seconds are not listed. This pass did not fit or fine-tune. A model that could not be loaded is marked not measured.
