# Movie Recommendation System Using Association Rule Mining

An interpretable movie recommender that discovers movies users tend to like together and recommends unseen titles from a user's rating history. Built with Python and a custom Apriori implementation using vertical bit masks and NumPy.

I built this project while learning data analytics and recommendation systems to explore how association rules can generate explainable movie recommendations. It covers data preprocessing, frequent itemset mining, threshold selection, recommendation ranking, and offline evaluation.

## Highlights

- Processes **100,836 ratings from 610 users** in MovieLens latest-small.
- Implements Apriori with bit-mask support counting, candidate joining, and subset pruning.
- Mines **1,228,867 frequent itemsets** and retains **57,613 association rules** at the final thresholds.
- Evaluates thresholds with **five-fold cross-validation on training users only**.
- Achieves **24.92% mean Precision@10** and **6.32% mean Recall@10** across **122 held-out users**, based on saved notebook outputs.
- Verifies the optimized recommender against a full rule scan on 25 test users.

## Tech Stack

**Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter Notebook**

The mining algorithm is implemented directly in Python. scikit-learn supplies the train/test split and cross-validation utilities.

## Dataset

The project uses **MovieLens latest-small**, provided by [GroupLens Research](https://grouplens.org/datasets/movielens/). This is distinct from the classic MovieLens 100K dataset.

| File | Purpose |
| --- | --- |
| `dataset/ratings.csv` | User IDs, movie IDs, ratings, and timestamps |
| `dataset/movies.csv` | Movie titles and genres |
| `dataset/README.txt` | Dataset documentation, attribution, and usage terms |

The supplied dataset also includes `links.csv` and `tags.csv`; the recommendation pipeline uses ratings and movie metadata.

Keep the `dataset/` folder beside `Movie_Recommender.ipynb`. Run the notebook with its containing folder as the working directory; it reads `dataset/ratings.csv` and `dataset/movies.csv` directly.

## How It Works

### 1. Prepare user histories

- Treat ratings of **3.0 or higher** as positive interactions.
- Remove duplicate user–movie pairs and users with fewer than five liked movies.
- Build one basket of unique liked movies per user, ordered by rating timestamp, with movie ID breaking ties.
- Split the retained **608 users** into **486 training users** and **122 test users**, using seed `42`.

### 2. Mine association rules

Apriori finds frequent itemsets from training baskets and generates rules of the form:

```text
{movie A} → {movie B, ...}
```

Each movie is represented by a Python integer bit mask indicating which training users liked it. Candidate support is computed with bitwise intersection and `bit_count()`, avoiding repeated scans of the baskets.

Rules are measured using:

```text
support(A → Y)    = users who liked A and every movie in Y / training users
confidence(A → Y) = users who liked A and every movie in Y / users who liked A
```

### 3. Select thresholds

The notebook explores rule counts at minimum support values from **0.06 to 0.10** and minimum confidence values from **0.1 to 0.5**. Recommendation quality is evaluated separately with five-fold cross-validation at support values `0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10`.

The final configuration uses **minimum support = 0.06** and **minimum confidence = 0.5**. Lower support values performed slightly better in cross-validation, but full itemset enumeration became impractical in the project experiments. The selected configuration balances recommendation quality and mining cost.

### 4. Rank recommendations

For each test user, the first half of their history is the input and the second half is the ground truth. Candidate movies are scored by the strongest applicable rule, ranked by confidence, then support, then movie ID. Movies already in the input are excluded.

For this scoring method, single-movie consequent rules produce the same ranking as the complete rule set: adding movies to a consequent cannot increase its support or confidence. The optimized recommender uses pairwise co-occurrence matrices to exploit this property.

## Results

The following results come from the saved notebook outputs using the final configuration, averaged over all **122 test users**.

| Recommendations per user | Mean Precision@k | Mean Recall@k |
| --- | ---: | ---: |
| 1 | 37.70% | 1.00% |
| 5 | 27.05% | 3.56% |
| 10 | 24.92% | 6.32% |

**93.4%** of test users received all 10 recommendations. **Seven users** received none because their input histories did not trigger any retained rules; these users remain included in the metric averages.

Precision@k is the number of relevant recommendations divided by `k`, even when fewer than `k` movies are returned. Recall@k divides the same hit count by the number of movies in the user's ground truth. These are averages of per-user Precision@k and Recall@k, not the information retrieval metric Mean Average Precision (MAP).

For example, the rules linking *The Lord of the Rings: The Return of the King* to *The Fellowship of the Ring* and *The Two Towers* each have approximately **23.25% support** and **89.68% confidence**.

The notebook includes threshold plots, Precision@k and Recall@k curves for `k = 1–10`, and analyses of users with different recommendation outcomes. 


