# Superhero Alignment Classification

Can a character's backstory reveal whether they are a hero or a villain?

This text-mining project uses superhero biographies to predict moral alignment
(`Good` or `Bad`). It combines natural language preprocessing, TF-IDF features,
and logistic regression, then examines the model coefficients to identify which
words have the strongest influence on each prediction.

## Project Highlights

- Cleaned and explored a dataset of 1,450 fictional characters.
- Tokenized and lemmatized character biographies with NLTK.
- Converted text into numerical features using TF-IDF.
- Tuned a logistic regression classifier with stratified 5-fold
  cross-validation.
- Interpreted influential words, verbs, and adjectives associated with both
  moral alignments.

## Results

| Metric | Result |
| --- | ---: |
| Best cross-validation accuracy | 75.03% |
| Test accuracy | 74.46% |
| Best logistic regression parameter | `C = 20` |

The model associated prosocial actions such as helping, saving, and protecting
with the `Good` class, while words related to violence and conflict were more
strongly associated with the `Bad` class. It also learned character and
franchise names, showing that predictive features are not always meaningful
moral signals.

## Repository Structure

```text
.
├── data/
│   └── superheroes_nlp_dataset.csv
├── notebooks/
│   └── superhero_alignment_classification.ipynb
├── presentation/
│   └── superhero_alignment_classification.pdf
├── .gitignore
├── README.md
└── requirements.txt
```

## How to Run

1. Clone the repository and enter its directory.
2. Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Start JupyterLab from the notebook directory:

   ```bash
   cd notebooks
   jupyter lab
   ```

5. Open `superhero_alignment_classification.ipynb` and run the cells in order.

The notebook downloads the required NLTK resources (`punkt_tab`, `wordnet`, and
`stopwords`) when it starts.

## Dataset

The included Superheroes NLP Dataset contains biography text, power
descriptions, character attributes, and alignment labels. The analysis uses:

- `history_text` as the text input
- `alignment` as the prediction target

The original three alignment categories are reduced to a binary classification
task by excluding `Neutral` entries.

## Methods

1. Data inspection and cleaning
2. Text normalization, tokenization, lemmatization, and stopword removal
3. Exploratory token and document-frequency analysis
4. TF-IDF feature extraction
5. Logistic regression with hyperparameter tuning
6. Coefficient-based interpretation of words, verbs, and adjectives

## Notes

This project was originally completed as coursework in sentiment analysis and
text mining. The repository preserves the executed notebook outputs so the
analysis and results can be reviewed directly on GitHub.
