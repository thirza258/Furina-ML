"""Course 19: Data Visualization Storytelling.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 19,
    "id": "data-visualization-storytelling",
    "title": "Data Visualization Storytelling",
    "level": "Intermediate",
    "track": "Visualization",
    "description": (
        "Charts do not speak for themselves, so this course treats visualization as the craft of arranging "
        "evidence into an argument a specific audience can follow. You will choose encodings under real "
        "constraints, design small multiples and annotations, represent uncertainty and colour honestly, and "
        "revise a visual story after observing how readers interpret it. The measure of success is the decision "
        "a viewer can make, not the polish of the figure."
    ),
    "prerequisites": [
        "Data Visualization Fundamentals or equivalent.",
        "Introduction to Exploratory Data Analysis or equivalent.",
    ],
    "prerequisite_courses": ["data-visualization-fundamentals", "introduction-to-eda"],
    "outcomes": [
        "Structure a chart sequence that moves from context to evidence to a recommended decision",
        "Select an encoding that fits the comparison, the medium and the available space",
        "Design small multiples, annotations and colour scales that remain honest under review",
        "Critique and revise a chart after observing how a real audience interprets it",
    ],
    "lesson_topics": [
        (
            "Narrative structure for analytical charts",
            "A visualization narrative sequences context, evidence and implication so a viewer can follow the argument without the author in the room.",
            "An incident review opens with the baseline error rate, shows the change that followed deployment and ends with the decision the team must make.",
            "Presenting a polished conclusion chart without the baseline or comparison that makes it interpretable leaves the audience unable to judge the claim.",
        ),
        (
            "Chart choice under constraints",
            "Chart choice under constraints selects an encoding from the job the chart must do, whether comparison, distribution, relationship, composition or change, within the space and medium available.",
            "A phone-width slide that needs one comparison is better served by a horizontal bar chart than by a twelve-category line chart.",
            "Choosing a pie chart for many categories, or a dual axis that forces two unrelated units onto one plot, obscures the comparison the chart exists to support.",
        ),
        (
            "Small multiples",
            "Small multiples repeat one chart design across panels that share scales so viewers compare patterns across groups instead of relearning the encoding.",
            "Plotting daily orders for each region in a grid with common axes reveals that the coastal regions follow a different weekly rhythm.",
            "Letting each panel choose its own axis range makes every group look equally volatile and hides the differences the grid is meant to show.",
        ),
        (
            "Annotation",
            "Annotation adds short text and visual marks that name the event, threshold or reading the audience should take from the data.",
            "A revenue timeline marks the pricing change and the release date directly on the line so the reader does not have to infer timing from a separate legend.",
            "Labelling every point turns annotation into clutter, and an annotation that asserts a cause the data cannot support overstates the evidence.",
        ),
        (
            "Colour semantics",
            "Colour semantics assign meaning consistently: sequential palettes for ordered magnitude, diverging palettes for deviations around a meaningful midpoint and categorical palettes for unordered groups.",
            "A churn heatmap uses a sequential ramp for rate magnitude, while a variance report uses a diverging ramp centred on zero so gains and losses read in opposite directions.",
            "Using a rainbow palette for ordered values creates false boundaries between adjacent colours and gives the middle of the range more visual weight than the ends.",
        ),
        (
            "Uncertainty visuals",
            "Uncertainty visuals show the range or distribution of plausible values rather than a single estimate, using error bars, bands or intervals whose meaning is stated.",
            "A forecast chart shades an 80 percent prediction interval and labels it, so a reader can see that the recent uptick remains inside normal variation.",
            "Adding error bars without saying whether they represent standard deviation, standard error or a confidence interval invites readers to assume the narrowest interpretation.",
        ),
        (
            "Dashboards as narrative instruments",
            "A dashboard is a maintained display of a small set of monitored measures designed for repeated viewing and operational decisions.",
            "A support dashboard shows ticket backlog, first-response time and reopen rate against a weekly target, all refreshed from the same governed query.",
            "Adding every available metric creates a wall of numbers no one monitors, and a dashboard without an owner or refresh schedule drifts into stale decoration.",
        ),
        (
            "Audience calibration",
            "Audience calibration adjusts the amount of method detail, the vocabulary and the requested decision to the knowledge and authority of the people viewing the chart.",
            "An executive summary leads with the decision and the confidence in it, while an appendix carries the sample definition and exclusion rules for the analysts who will audit the work.",
            "Explaining the modelling method to a sponsor who needs a decision wastes attention, just as omitting a metric definition can let a reader take away the wrong number.",
        ),
        (
            "Accessible visualization",
            "Accessible visualization keeps meaning available without relying on colour alone, supports screen readers through text alternatives and stays legible at large text sizes and high contrast.",
            "A line chart uses direct labels and distinct dash patterns as well as colour, and its caption states the main trend so the information survives a black-and-white print or a screen reader.",
            "Relying on red and green alone to signal good and bad excludes colour-blind readers and fails in greyscale printing.",
        ),
        (
            "Critiquing misleading axes",
            "A misleading-axis critique checks whether truncation, aspect ratio, inconsistent scales or a cherry-picked window exaggerates a difference beyond what the data support.",
            "Reviewing a vendor's growth chart, you notice the y-axis starts at 90 percent and the window begins after a dip, so you request the full series before accepting the trend.",
            "Truncating a bar chart's baseline turns small differences into dramatic ones, and a truncated line axis can imply a change that is within ordinary fluctuation.",
        ),
        (
            "Presentation versus report",
            "A presentation supports a live argument with a few sequential visuals, while a report supports independent reading with self-contained figures, method notes and detail a reader can revisit.",
            "The same churn analysis becomes five slides for a review meeting and a twelve-page report whose charts carry full captions and source notes.",
            "Projecting a dense report page as a slide forces the audience to read instead of listen, and leaving a presentation chart uncaptioned makes it unusable once it is shared by email.",
        ),
        (
            "Revision by critique",
            "Revision by critique treats feedback as evidence about what a viewer understood and iterates the chart until the intended reading survives without the author's narration.",
            "Showing a draft to three colleagues and asking what they concluded reveals that the colour legend was read backwards, prompting a direct-label fix.",
            "Defending the first version or applying cosmetic tweaks without retesting leaves the same misunderstanding in place, and revising only for beauty can remove the comparison the critique was about.",
        ),
    ],
    "references": [
        {"title": "Fundamentals of Data Visualization (free book)", "url": "https://clauswilke.com/dataviz/"},
        {"title": "Data Visualization: A Practical Introduction (free book)", "url": "https://socviz.co/"},
        {"title": "W3C Web Content Accessibility Guidelines 2.2", "url": "https://www.w3.org/TR/WCAG22/"},
        {"title": "ColorBrewer: colour advice for maps and charts", "url": "https://colorbrewer2.org/"},
    ],
    "capstone": {
        "title": "A visual argument from raw data to a recommendation",
        "brief": "Take a public dataset with a real decision attached and build a short sequence of charts that states the question, shows the comparison, quantifies uncertainty and names an action. Test the sequence on three readers, record what they concluded, and revise until the intended reading survives without you present.",
        "deliverables": [
            "A one-page visual narrative of no more than five charts with source notes",
            "A static, accessible version with alt text and colour-safe encodings",
            "A critique log from three test readers with the resulting revisions",
            "A short decision memo tied directly to the charts",
        ],
        "rubric": [
            "Each chart answers one stated question and earns its place",
            "Encodings and axes are appropriate and honestly scaled",
            "Uncertainty and limitations are visible without narration",
            "Revisions respond to observed reader misunderstandings",
        ],
    },
    "notebook_title": "Charts that make an argument",
}
