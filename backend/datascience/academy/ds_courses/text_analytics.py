"""Course 32: Text Analytics.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 32,
    "id": "text-analytics",
    "title": "Text Analytics",
    "level": "Advanced",
    "track": "Domain analytics",
    "description": (
        "Text analytics turns unstructured language into evidence through acquisition, tokenisation, "
        "representation and modelling. The course covers classical and embedding-based methods, with a "
        "consistent focus on validation, annotation quality and the biases language data carry."
    ),
    "prerequisites": [
        "Python for Data Science or equivalent.",
        "Basic supervised learning concepts such as training and held-out evaluation.",
    ],
    "prerequisite_courses": ["python-for-data-science", "advanced-statistical-modeling"],
    "outcomes": [
        "Build a documented text corpus and a defensible preprocessing pipeline",
        "Represent text with counts, TF-IDF and embeddings and choose among them",
        "Validate topic models, sentiment models and classifiers on annotated data",
        "Audit and report bias in language data and model errors",
    ],
    "lesson_topics": [
        (
            "Text acquisition",
            "Text acquisition defines the corpus, its source, sampling frame and collection window, and those choices bound what the analysis can claim about a population.",
            "It determines whether a study describes an archive, a sample of posts or a live API feed with its own rate limits.",
            "Treating a convenience scrape of public posts as representative of all users or all opinions.",
        ),
        (
            "Tokenisation",
            "Tokenisation splits text into analysis units, and the tokeniser's handling of punctuation, contractions, hashtags and subwords determines the vocabulary and every downstream count.",
            "Word tokens suit topic models and readability measures, while subword tokens suit transformer models and morphologically rich languages.",
            "Splitting on whitespace for languages without spaces or for text where hashtags and URLs are glued to words.",
        ),
        (
            "Normalisation",
            "Normalisation standardises case, Unicode, punctuation, spelling and stemming, and every step removes distinctions that may carry meaning.",
            "Case folding and lemmatisation reduce vocabulary for bag-of-words models when the task does not depend on surface form.",
            "Lowercasing and removing negation before sentiment analysis, which turns a negative statement into its opposite.",
        ),
        (
            "Bag of words",
            "A bag-of-words representation records term counts per document and discards word order and syntax.",
            "It gives fast, interpretable baselines for classification, retrieval and keyword monitoring.",
            "Comparing raw counts across documents of very different lengths instead of using rates or normalising by length.",
        ),
        (
            "TF-IDF",
            "TF-IDF weights a term by its within-document frequency and its inverse document frequency across the corpus, so terms that are rare corpus-wide carry more weight.",
            "It improves retrieval and keyword ranking when common words would otherwise dominate.",
            "Computing document frequencies on the evaluation or production corpus, which leaks information and changes the weights.",
        ),
        (
            "Embeddings",
            "Word and document embeddings represent text as dense vectors learned from co-occurrence patterns, so geometric similarity reflects the training corpus rather than meaning in general.",
            "They support semantic search, clustering and transfer when labelled data are scarce.",
            "Treating embedding similarity as factual equivalence, including for antonyms and for terms the training corpus used differently.",
        ),
        (
            "Topic modelling",
            "Topic models such as latent Dirichlet allocation represent each document as a mixture of latent topics, with the number of topics and priors chosen by the analyst.",
            "They help explore and organise large corpora before coding categories or designing a classifier.",
            "Treating topics as clean, mutually exclusive categories and labelling them from their top words without reading representative documents.",
        ),
        (
            "Sentiment analysis",
            "Sentiment analysis assigns polarity or emotion to text using lexicons or supervised models whose validity depends on domain, language, sarcasm and context.",
            "It supports review monitoring and customer feedback triage when validated on the target domain.",
            "Reporting an off-the-shelf sentiment score on a new domain or language without a labelled validation sample.",
        ),
        (
            "Evaluation",
            "Text models are evaluated with precision, recall and F1 on held-out annotated data, with class imbalance, annotation quality and decision thresholds made explicit.",
            "It shows whether a classifier is useful for the intended error costs before deployment.",
            "Reporting accuracy on a corpus where one class dominates and a trivial majority-class predictor would score highly.",
        ),
        (
            "Annotation",
            "Annotation produces labels from human judgement, and its reliability is measured with agreement statistics and adjudication rather than assumed.",
            "A pilot annotation round reveals ambiguous guidelines before the full labelling budget is spent.",
            "Treating one annotator's labels as ground truth without measuring agreement or documenting the guidelines.",
        ),
        (
            "Bias in language data",
            "Language data carry the perspectives, dialects and participation patterns of their sources, so models learn and can amplify those patterns.",
            "Auditing error rates across dialects, genders and topics reveals harms that aggregate accuracy hides.",
            "Assuming a large corpus is neutral because it is large, when size does not correct who is over-represented.",
        ),
        (
            "Reporting text analyses",
            "A text analysis report states the corpus, sampling, preprocessing, model, validation and the uncertainty of its claims.",
            "It gives an auditor enough information to reproduce the pipeline and judge whether the conclusions generalise.",
            "Quoting a topic or sentiment shift without reporting corpus drift, collection changes or preprocessing revisions.",
        ),
    ],
    "references": [
        {"title": "Text Mining with R (free online book)", "url": "https://www.tidytextmining.com/"},
        {"title": "Natural Language Processing with Python (free online book)", "url": "https://www.nltk.org/book/"},
        {"title": "scikit-learn text feature extraction documentation", "url": "https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction"},
        {"title": "Speech and Language Processing, 3rd edition draft (free)", "url": "https://web.stanford.edu/~jurafsky/slp3/"},
    ],
    "capstone": {
        "title": "A validated text analysis pipeline",
        "brief": (
            "Build a corpus from a documented source, annotate a sample with a codebook, compare a TF-IDF "
            "baseline with an embedding or topic-based approach, and audit error rates across meaningful "
            "subgroups."
        ),
        "deliverables": [
            "A corpus manifest with source, window and sampling method",
            "A codebook and an agreement report from double annotation",
            "Model comparison on held-out annotated data",
            "A bias and limitations audit with group-level error rates",
        ],
        "rubric": [
            "Acquisition and preprocessing choices are documented",
            "Labels are validated with agreement statistics",
            "Evaluation respects class imbalance and error costs",
            "Bias is measured, not asserted or ignored",
        ],
    },
    "ethical_note": (
        "Language data record what people said, often in contexts they did not expect to be analysed at "
        "scale, and corpora over-represent some dialects and communities. Text models can amplify those "
        "imbalances and can expose individuals through quotations or unique phrasing, so report corpus limits, "
        "audit group-level error rates and avoid re-publishing identifiable text."
    ),
    "notebook_title": "From text to evidence",
}
