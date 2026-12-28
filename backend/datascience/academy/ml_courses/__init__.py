"""Courses 51-58: machine learning disciplines beyond the data science core.

One module per course, each exporting ``SPEC``. These courses use the detailed
lesson format that ``builder.build_lesson`` accepts alongside the compact
four-sentence tuple used by courses 1-50.

A detailed lesson is a dict:

``title``, ``definition``, ``application``, ``pitfall``
    The same four sentences as a compact lesson. ``definition`` becomes a quiz
    option, so it stays under 220 characters and does not open with the
    lesson's own name.
``sections``
    Two to five ``{"title", "body"}`` teaching sections between "What it is"
    and "How it is used". A body is plain text, rendered by the frontend's
    ``RichText``: one line per paragraph with a blank line between
    paragraphs; lines starting with "- " form a bulleted list and lines
    starting with "1. " a numbered one; a line indented by four spaces is a
    display line for an equation or pseudo-code. No Markdown, LaTeX or HTML;
    mathematics is written in Unicode.
``example``
    ``{"title", "body"}``: a worked example with concrete numbers.
``code`` (optional)
    ``{"title", "source", "explanation"}``: a short, self-contained Python
    snippet. Tests execute every snippet, so it must run quickly, offline and
    deterministically.
``practice``
    Three or four specific tasks.
``objectives`` (optional)
    Three specific learning objectives; otherwise generic ones are generated.
``build_step`` (optional)
    The 1-based number of the ``from_scratch`` step this lesson prepares for.

A course may also declare ``from_scratch``: a guided build of the course's
core system in a hand-written notebook, rendered on the course page as
"Build it from scratch". See ``builder.build_from_scratch`` for its shape.
"""
