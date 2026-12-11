# Multi-teacher distillation example

Train a Luxical student from two teachers on FineWeb data and compare distillation strategies on downstream FineWeb-Edu classification performance.

The teachers are [Luxical One](https://huggingface.co/datologyai/luxical-one) and [MongoDB/mdbr-leaf-mt](https://huggingface.co/MongoDB/mdbr-leaf-mt). Training texts are the first 200,000 documents of FineWeb `sample-10BT`. The student reuses Luxical One's tokenizer and ngram vocabulary. Only the sparse-to-dense projector is trained, for 5 epochs at batch size 512 and learning rate `1e-3`.

Strategies, all with equal teacher weights:

- `similarity` ensembles the teachers with `ensemble_teacher_embeddings`, then uses `contrastive_distillation_loss`. The joint gram equals the weighted sum of teacher grams, so this matches similarity fusion.
- `probability` and `confidence` are relational fusion modes in `multi_teacher_loss`.
- `gram` matches the teachers' pairwise similarities with `multi_teacher_gram_loss`.
- `pointwise` widens the student's last layer to the ensembled teacher width, then matches that vector with `pointwise_teacher_loss`.
- `pointwise_pca` keeps Luxical One's width, fits a PCA of the ensembled teachers into that width, and matches those directions with the same loss.

FineWeb-Edu scores of 3 and above are the positive class, matching `projects/luxical_one/eval_on_fineweb_edu.ipynb`. Evaluation uses embeval's binary classifier and reports Gini on 420,681 train and 46,743 test documents.

| Strategy | Train Gini | Test Gini |
| --- | ---: | ---: |
| similarity | 0.8799 | 0.8754 |
| probability | 0.8771 | 0.8727 |
| confidence | 0.8774 | 0.8724 |
| gram | 0.8851 | 0.8769 |
| pointwise | 0.8909 | 0.8845 |
| pointwise_pca | 0.9050 | 0.8889 |

From the repository root:

```bash
uv run --group misc python projects/multi_teacher_distillation_example/step_1_prepare_data.py
uv run --group misc python projects/multi_teacher_distillation_example/step_2_compare_strategies.py --strategy similarity
uv run --group misc python projects/multi_teacher_distillation_example/step_2_compare_strategies.py --strategy probability --strategy gram
```

`step_1_prepare_data.py` caches texts, both teacher embedding matrices, and the FineWeb-Edu split under `data/multi_teacher_distillation_example/`. `step_2_compare_strategies.py` reads that cache, so later strategy changes do not repeat the teacher embedding. It writes `results/fineweb_edu.csv`.

The fusion, gram, PCA, and neighbor-mining helpers in this directory are checked separately from `just test`:

```bash
uv run pytest projects/multi_teacher_distillation_example/test_experimental.py -q
```
