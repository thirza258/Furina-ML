"""Course 11: Data Visualization Fundamentals.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 11,
    "id": "data-visualization-fundamentals",
    "title": "Data Visualization Fundamentals",
    "level": "Fundamental",
    "track": "Visualization",
    "description": (
        "A chart is an argument made of marks, colours and scales, and its design decides "
        "which comparisons a reader can make. This course covers chart choice, visual "
        "perception, colour, annotation and the boundary between emphasis and distortion."
    ),
    "prerequisites": [
        "pandas Fundamentals or equivalent.",
        "Statistics Fundamentals or equivalent.",
        "Basic familiarity with reading common charts.",
    ],
    "prerequisite_courses": ["pandas-fundamentals", "statistics-fundamentals"],
    "outcomes": [
        "Choose a chart form that matches the comparison a question asks for",
        "Set scales, axes and baselines that preserve proportional reading",
        "Design colour and annotation that stay legible and accessible",
        "Recognise visual choices that distort or overstate evidence",
    ],
    "lesson_topics": [
        (
            "Chart selection",
            "Chart selection matches the visual form to the question: comparison, distribution, relationship, composition or change over time.",
            "A bar chart answers which category is largest, while a scatter plot answers whether two measurements move together.",
            "Using a pie chart for many small categories makes differences unreadable and angles hard to compare.",
        ),
        (
            "Scales and axes",
            "A scale maps data values to visual positions, and its type, limits and baseline determine what differences look like.",
            "Starting a bar chart's value axis at zero keeps bar length proportional to the value it encodes.",
            "Truncating the y-axis of a bar chart exaggerates small differences into apparent large ones.",
        ),
        (
            "Bars and comparisons",
            "Bar charts encode a categorical value by length along a common baseline, ordered by value or by a meaningful category order.",
            "Sorting bars by their value makes the ranking legible, while an arbitrary alphabetical order hides the pattern.",
            "Cramming too many categories into one chart produces unreadable labels, and a table or filtered subset is clearer.",
        ),
        (
            "Histograms",
            "A histogram counts observations in contiguous bins, and bin width controls the apparent shape of the distribution.",
            "Trying several bin widths before describing a distribution avoids reporting a pattern created by one arbitrary choice.",
            "Comparing histograms with different bin widths or sample sizes as if their bar heights were directly comparable is misleading.",
        ),
        (
            "Box plots",
            "A box plot shows the median, quartiles, whiskers and flagged points for a distribution or across groups.",
            "Side-by-side box plots compare the centre and spread of a measurement across categories compactly.",
            "Reading a box plot as a density plot hides multimodality, which can matter more than the median.",
        ),
        (
            "Scatter plots",
            "A scatter plot places each observation at coordinates given by two variables, revealing association, clusters and outliers.",
            "Adding a fitted trend or a group colour to a scatter plot separates a real relationship from a mixture of populations.",
            "Overplotting thousands of identical points hides density, which transparency, jitter or hexbin binning can fix.",
        ),
        (
            "Line charts over time",
            "A line chart connects ordered observations to show change over time and suits a continuous time axis.",
            "Plotting a monthly series with a clear time axis exposes trend, seasonality and level shifts.",
            "Connecting points across missing periods draws a straight line through a gap and invents continuity the data do not have.",
        ),
        (
            "Colour and accessibility",
            "Colour encodes categories or magnitude, and an accessible palette remains distinguishable for colour-blind viewers and in greyscale.",
            "Sequential palettes suit ordered values, diverging palettes suit values around a meaningful midpoint, and qualitative palettes suit unordered categories.",
            "Using a red-green scale for categories excludes viewers with colour-vision deficiency and becomes unreadable in greyscale.",
        ),
        (
            "Labelling and annotation",
            "Labels, titles, units and annotations give a chart the context needed to read values without returning to the source table.",
            "Annotating the date of a policy change on a time series explains a level shift that the line alone cannot.",
            "A title that names the variables but not the finding leaves the reader to guess the point of the chart.",
        ),
        (
            "Misleading charts and honest reporting",
            "A chart is misleading when its design implies a comparison the data do not support, through truncated axes, area scaling or selective periods.",
            "Reviewing axis limits, scales, sample sizes and omitted categories before publishing prevents accidental misrepresentation.",
            "Scaling a bubble's radius with the value while readers judge its area overstates large values by the square of the ratio.",
        ),
    ],
    "references": [
        {"title": "Matplotlib documentation", "url": "https://matplotlib.org/stable/users/index.html"},
        {"title": "seaborn user guide and tutorial", "url": "https://seaborn.pydata.org/tutorial.html"},
        {"title": "Fundamentals of Data Visualization (free book)", "url": "https://clauswilke.com/dataviz/"},
        {"title": "Data Visualization: A Practical Introduction (free book)", "url": "https://socviz.co/"},
    ],
    "capstone": None,
    "notebook_title": "Visualizing data honestly",
}
