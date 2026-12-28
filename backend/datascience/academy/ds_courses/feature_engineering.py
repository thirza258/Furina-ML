"""Course 20: Feature Engineering.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 20,
    "id": "feature-engineering",
    "title": "Feature Engineering",
    "level": "Intermediate",
    "track": "Machine learning",
    "description": (
        "Features decide much of what a model can learn, so this course treats their construction as a design "
        "problem with correctness requirements. You will encode categorical data, scale and transform inputs, "
        "build interaction, temporal and text features, and guard against the leakage that inflates validation "
        "scores. The final lesson turns the work into a documented, versioned feature contract that training and "
        "serving can share."
    ),
    "prerequisites": [
        "pandas Fundamentals or equivalent.",
        "Data Cleaning or equivalent.",
        "Statistics Fundamentals or equivalent.",
    ],
    "prerequisite_courses": ["pandas-fundamentals", "data-cleaning", "statistics-fundamentals"],
    "outcomes": [
        "Choose encodings and scalings that match each feature's type and the model's assumptions",
        "Build interaction, temporal and text features from raw event and document data",
        "Detect and prevent target and temporal leakage in a feature pipeline",
        "Document a versioned feature set that training and serving can share",
    ],
    "lesson_topics": [
        (
            "Feature types and model assumptions",
            "A feature is a measurable input to a model, and its type, whether numeric, categorical, ordinal, temporal, text or derived, determines which transformations and models are valid.",
            "Separating a customer's tenure in months, plan tier and signup weekday highlights that only the first is continuous and the other two need encoding.",
            "Treating an ordinal rating or a postal code as a continuous number imposes an order or distance the values do not have.",
        ),
        (
            "Encoding categorical variables",
            "Categorical encoding converts labels into numeric representations, such as one-hot columns for unordered categories or ordinal codes for a defined order.",
            "One-hot encoding a payment method with four levels lets a linear model estimate a separate effect per method, while target encoding suits a high-cardinality merchant identifier.",
            "One-hot encoding thousands of unique values creates a sparse matrix that overfits, and target encoding computed on the training rows without out-of-fold statistics leaks the target.",
        ),
        (
            "Scaling and normalisation",
            "Scaling puts numeric features on comparable ranges, using standardisation to zero mean and unit variance or min-max scaling to a fixed interval.",
            "Distance-based models such as k-nearest neighbours and regularised linear models need standardisation so a revenue column in thousands does not dominate a ratio bounded by one.",
            "Fitting the scaler on the full dataset before splitting leaks test-set information into training, and tree-based models usually do not need scaling at all.",
        ),
        (
            "Transformations for shape",
            "A transformation reshapes a feature's distribution or its relationship with the target, such as a logarithm for skew, a square for curvature or a binning rule for non-linearity.",
            "Applying log1p to a heavily right-skewed claim amount reduces the influence of a few large claims and makes a linear model's errors closer to symmetric.",
            "Taking a log of a variable that contains zeros or negatives produces invalid values, and adding an arbitrary constant changes the interpretation of the coefficient.",
        ),
        (
            "Interaction features",
            "An interaction feature encodes the combined effect of two or more variables when their joint influence differs from the sum of their separate effects.",
            "Multiplying price by a promotion flag lets a model capture that discounts lift demand far more in the premium segment than in the budget segment.",
            "Adding many pairwise interactions without regularisation inflates dimensionality and fits noise, and a ratio whose denominator can be zero produces undefined values.",
        ),
        (
            "Temporal features",
            "Temporal features convert timestamps into model inputs such as elapsed time, calendar components, lags, rolling aggregates and time since a prior event.",
            "For churn prediction, days since last login, login count in the past 28 days and whether the account was created on a weekend carry more signal than the raw timestamp.",
            "A random train-test split on time-ordered events leaks future information, so the split must respect time and every lag must be built only from data available at the prediction moment.",
        ),
        (
            "Text features",
            "Text features turn documents into numeric representations, from bag-of-words and TF-IDF counts to embeddings and task-specific token statistics.",
            "TF-IDF weighted unigrams and bigrams on support tickets separate billing complaints from technical faults before a classifier is trained.",
            "Fitting a vectorizer before the train-test split leaks vocabulary and document frequencies, and stripping negation during preprocessing can reverse the meaning of a review.",
        ),
        (
            "Preventing leakage",
            "Leakage occurs when a feature or preprocessing step uses information that will not be available at prediction time or that comes from the evaluation period.",
            "Recalculating a customer's average order value only from orders placed before the prediction date prevents future purchases from inflating the feature's apparent power.",
            "High cross-validated accuracy that collapses in production is a classic leakage symptom, often caused by target-derived aggregates or by fitting imputers on the full dataset.",
        ),
        (
            "Feature selection",
            "Feature selection keeps a subset of inputs chosen for predictive value, stability, cost or interpretability, using filter, wrapper or embedded methods.",
            "Recursive feature elimination or L1 regularisation can trim hundreds of engineered columns to a manageable set before a model is deployed to a latency-sensitive service.",
            "Selecting features on the full dataset and then reporting cross-validated performance overstates accuracy, because selection must sit inside the resampling loop.",
        ),
        (
            "Documenting a feature set",
            "A feature set is a versioned contract describing each feature's definition, source, transformation, freshness and ownership.",
            "A feature dictionary records that days_since_last_login is computed nightly from the authentication log, excludes admin accounts and is owned by the growth team.",
            "Leaving feature definitions in notebook cells lets a retrained model silently use a different calculation, so training and serving pipelines must share one definition.",
        ),
    ],
    "references": [
        {"title": "scikit-learn preprocessing documentation", "url": "https://scikit-learn.org/stable/modules/preprocessing.html"},
        {"title": "scikit-learn feature extraction documentation", "url": "https://scikit-learn.org/stable/modules/feature_extraction.html"},
        {"title": "Feature Engineering and Selection (free online book)", "url": "https://www.feat.engineering/"},
        {"title": "pandas window operations user guide", "url": "https://pandas.pydata.org/docs/user_guide/window.html"},
    ],
    "capstone": {
        "title": "A leakage-safe feature pipeline",
        "brief": "Build a feature pipeline for a public tabular dataset with mixed numeric, categorical, temporal and text columns, fit every transformation inside cross-validation, and compare the engineered model against a raw-feature baseline with a written account of what each feature group contributes.",
        "deliverables": [
            "A pipeline that fits all transformations only on training folds",
            "A feature dictionary with source, definition and freshness for every column",
            "A leakage audit listing each risky feature and the test applied to it",
            "A short report comparing the baseline and engineered models",
        ],
        "rubric": [
            "Every transformation is fitted inside the training fold",
            "Encodings and scalings suit the feature type and model family",
            "Temporal and text features use only information available at prediction time",
            "The feature dictionary lets another analyst rebuild the set",
        ],
    },
    "notebook_title": "From raw columns to a feature contract",
}
