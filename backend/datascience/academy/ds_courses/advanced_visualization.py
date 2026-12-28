"""Course 34: Advanced Visualization.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 34,
    "id": "advanced-visualization",
    "title": "Advanced Visualization",
    "level": "Advanced",
    "track": "Visualization",
    "description": (
        "Advanced visualization is about building charts and interactive graphics that answer a question "
        "rather than decorate a slide. The course covers grammars of graphics, linked views, scale choices, "
        "accessibility and reproducible specifications."
    ),
    "prerequisites": [
        "Python for Data Science or equivalent.",
        "Experience producing charts for a report or dashboard.",
    ],
    "prerequisite_courses": ["python-for-data-science"],
    "outcomes": [
        "Build charts from a grammar of graphics with explicit mappings and scales",
        "Design linked and interactive views that degrade gracefully without a mouse",
        "Choose transformations, encodings and rendering strategies for large data",
        "Produce accessible, reproducible chart specifications",
    ],
    "lesson_topics": [
        (
            "Grammar of graphics",
            "A grammar of graphics decomposes a chart into data, aesthetic mappings, geometric objects, statistical transformations, scales, facets and a coordinate system.",
            "It makes each chart choice explicit and revisable, and it transfers across ggplot2, Vega-Lite and similar systems.",
            "Hard-coding colours, sizes and annotations per chart instead of mapping them to data, which breaks consistency and updates.",
        ),
        (
            "Interactive charts",
            "Interactive charts add hover, zoom, filter and selection behaviours whose meaning must remain available without a mouse and without precise pointing.",
            "They let readers explore subsets in dashboards while the default view still answers the main question.",
            "Hiding essential values behind hover-only tooltips so touch users and keyboard users never see them.",
        ),
        (
            "Linked views",
            "Linked views coordinate selection or filtering across several charts so that an action in one view updates the others through a shared data key.",
            "A scatterplot, histogram and table can be explored together to connect an outlier with its record.",
            "Linking views by row position after one view is filtered or sorted, so selections silently point to different records.",
        ),
        (
            "Brushing",
            "Brushing selects a region of a chart and propagates a predicate defined on data values to linked views.",
            "It supports cohort exploration and outlier inspection without writing queries.",
            "Brushing in screen space after a log or reversed scale, so the selected data range differs from what the rectangle appears to cover.",
        ),
        (
            "Scales and transformations",
            "Scales map data values to visual values, and transformations such as log or square root change both the mapping and the interpretation of position and distance.",
            "Log scales make ratios readable across orders of magnitude and require ticks labelled in the original units.",
            "Using a log scale that cannot show zeros, or letting the transformation make a small difference look large without saying so.",
        ),
        (
            "Animation",
            "Animation encodes change over time or transitions between states, and its effectiveness depends on a stable frame of reference and controllable pacing.",
            "It shows a time series evolve or a distribution shift without drawing many overlapping lines.",
            "Looping an animation that prevents comparison, or ignoring reduced-motion preferences and accessibility settings.",
        ),
        (
            "Three dimensions and their risks",
            "Three-dimensional charts add a perspective projection that introduces occlusion, depth ambiguity and area distortion absent from two-dimensional displays.",
            "They are defensible only when the third dimension is intrinsic to the data and the reader can rotate the view.",
            "Using 3D bars or pies where perspective changes the apparent size of comparable values.",
        ),
        (
            "Large-data rendering",
            "Large-data rendering uses aggregation, binning, sampling or GPU methods to keep interaction responsive while preserving the density information in the data.",
            "Millions of points require hexbinning, datashading or progressive rendering rather than one marker per row.",
            "Plotting every point at low opacity and mistaking overplotting for evidence that the data are sparse or that a trend is absent.",
        ),
        (
            "Accessibility",
            "Accessible visualization provides sufficient contrast, non-colour encodings, keyboard navigation and text alternatives for readers with different perceptual and motor abilities.",
            "It ensures a chart remains interpretable when printed, viewed in greyscale or read by assistive technology.",
            "Encoding categories only by hue, especially red-green pairs, without shape, labels or direct annotation.",
        ),
        (
            "Reproducible chart specifications",
            "A reproducible chart is generated from code and versioned data with explicit mappings and parameters rather than manual post-processing.",
            "It allows a report figure to be regenerated after a data update and audited against its source.",
            "Editing the exported image in a graphics editor so that the chart no longer matches the underlying data.",
        ),
    ],
    "references": [
        {"title": "Fundamentals of Data Visualization (free online book)", "url": "https://clauswilke.com/dataviz/"},
        {"title": "ggplot2: Elegant Graphics for Data Analysis (free online book)", "url": "https://ggplot2-book.org/"},
        {"title": "Vega-Lite documentation", "url": "https://vega.github.io/vega-lite/docs/"},
        {"title": "D3.js documentation", "url": "https://d3js.org/"},
    ],
    "capstone": {
        "title": "A reproducible, accessible interactive figure",
        "brief": (
            "Build an interactive figure with at least two linked views, a justified scale transformation and "
            "an accessible fallback. Generate it from versioned code and data, and test it with keyboard-only "
            "navigation."
        ),
        "deliverables": [
            "A chart specification in code with explicit mappings",
            "Linked interaction with a keyboard path and reduced-motion support",
            "A static accessible fallback and text summary",
            "A reproducibility note with data version and rendering parameters",
        ],
        "rubric": [
            "The grammar separates data, mapping and geometry",
            "Colour is not the only encoding",
            "Interaction retains essential information without hover",
            "The figure regenerates from the archived specification",
        ],
    },
    "notebook_title": "Charts that survive scrutiny",
}
