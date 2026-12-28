"""Course 1: Introduction to Data Science.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 1,
    "id": "introduction-to-data-science",
    "title": "Introduction to Data Science",
    "level": "Fundamental",
    "track": "Foundations",
    "description": (
        "Data science is the discipline of turning data into defensible answers: choosing a question, "
        "collecting and cleaning evidence, describing what happened, quantifying uncertainty, and "
        "communicating what the evidence does and does not support. This course maps the whole workflow "
        "before you touch a dataset, so later methods have a purpose."
    ),
    "prerequisites": ["None. Curiosity and basic computer literacy are enough."],
    "prerequisite_courses": [],
    "outcomes": [
        "Describe the stages of a data science investigation and what each stage produces",
        "Distinguish a question that data can answer from one that it cannot",
        "Recognise different data types and the analyses each one permits",
        "Explain why reproducibility, ethics and uncertainty belong in every analysis",
    ],
    "lesson_topics": [
        (
            "What data science is",
            "Data science is the practice of answering a question with data using transparent, reproducible methods and explicit uncertainty.",
            "It combines statistical reasoning, programming, domain knowledge and communication, and the question decides which of these dominates.",
            "Treating data science as only model fitting ignores the question, the measurement process and the audience.",
        ),
        (
            "The data science lifecycle",
            "The lifecycle is a loop of question framing, data acquisition, cleaning, exploration, analysis, communication and review.",
            "Naming the current stage keeps an investigation honest: exploratory charts are not confirmatory tests, and a cleaned file is not the original evidence.",
            "Skipping straight to modelling hides data-quality problems and makes results impossible to reproduce.",
        ),
        (
            "Types of data and measurement scales",
            "Data can be numeric, categorical, ordinal, text, temporal or spatial, and each type supports different summaries.",
            "Averaging an identifier or treating an unordered category as a number produces meaningless results.",
            "Assuming every numeric column is a measurement ignores encoded labels, zip codes and identifiers.",
        ),
        (
            "Asking an answerable question",
            "An answerable question names the population, the outcome, the comparison or estimand, and the decision it informs.",
            "Turning a vague request such as “improve retention” into “is churn lower among customers who used feature X?” makes the data requirements concrete.",
            "A question written after seeing the results is exploratory, not confirmatory, and must be labelled that way.",
        ),
        (
            "Roles and collaboration",
            "Data work is collaborative: domain experts, engineers, analysts, modellers and decision-makers each hold part of the context.",
            "Recording who defined a metric and who approved a transformation prevents later disagreements about what a number means.",
            "Treating the analyst as the only source of truth lets technical choices override domain knowledge.",
        ),
        (
            "Ethics, privacy and consent",
            "Ethical data work minimises harm, respects consent, protects identities and considers who bears the consequences of a conclusion.",
            "Before sharing a table, ask whether small groups could be re-identified and whether the data were collected for this purpose.",
            "Removing a name column is not anonymisation; combinations of quasi-identifiers can still identify people.",
        ),
        (
            "Reproducibility and versioning",
            "Reproducibility means another person can rerun the analysis on the same data and obtain the same result.",
            "Save the dataset version, the transformation recipe, the software versions and the random seeds with every result.",
            "A screenshot of a chart is not evidence of an analysis; without the code and data version it cannot be checked.",
        ),
        (
            "The analyst's toolkit",
            "The core toolkit is a language for data manipulation, a notebook or IDE, a version control system and a way to share results.",
            "Python with pandas and NumPy covers most tabular work, while SQL handles data that lives in a database; choose the tool that fits the data's location.",
            "Collecting tools without understanding the workflow adds complexity without improving the answer.",
        ),
    ],
    "references": [
        {"title": "OpenIntro Statistics (free textbook)", "url": "https://www.openintro.org/book/os/"},
        {"title": "R for Data Science (free online book; workflow concepts transfer to Python)", "url": "https://r4ds.hadley.nz/"},
        {"title": "Python documentation", "url": "https://docs.python.org/3/"},
        {"title": "pandas user guide", "url": "https://pandas.pydata.org/docs/user_guide/"},
    ],
    "capstone": {
        "title": "Your first data investigation",
        "brief": "Choose a public dataset, state one answerable question, profile and clean the data reproducibly, describe the relevant variables, and write a short report that separates observations from hypotheses.",
        "deliverables": [
            "A saved dataset version with its source and checksum",
            "A transformation pipeline that reproduces the cleaned data",
            "One exploratory chart with a stated question",
            "A two-page report with limitations and next steps",
        ],
        "rubric": [
            "Question is specific and answerable with the chosen data",
            "Cleaning steps are justified and reproducible",
            "Summary statistics match the measurement scales",
            "The report distinguishes evidence from interpretation",
        ],
    },
    "notebook_title": "Your first investigation",
}
