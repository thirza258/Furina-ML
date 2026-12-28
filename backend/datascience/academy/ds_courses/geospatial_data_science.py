"""Course 31: Geospatial Data Science.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 31,
    "id": "geospatial-data-science",
    "title": "Geospatial Data Science",
    "level": "Advanced",
    "track": "Domain analytics",
    "description": (
        "Geospatial data science analyses observations that have location, where proximity, boundaries and "
        "coordinate systems change what a statistic means. The course covers spatial data structures, "
        "autocorrelation, point patterns, areal models and the ethical handling of location data."
    ),
    "prerequisites": [
        "Advanced Statistical Modeling or equivalent.",
        "Familiarity with tabular joins and basic cartography helps.",
    ],
    "prerequisite_courses": ["advanced-statistical-modeling", "statistics-fundamentals"],
    "outcomes": [
        "Choose coordinate reference systems and spatial data structures appropriate to a question",
        "Perform spatial joins, build weights matrices and test spatial autocorrelation",
        "Fit and interpret areal and point-process models with appropriate diagnostics",
        "Communicate spatial results without ecological or privacy overreach",
    ],
    "lesson_topics": [
        (
            "Coordinate systems",
            "A coordinate reference system combines a geographic or projected coordinate basis with a datum, and metric distances require projection to suitable units.",
            "Choosing a projected CRS appropriate to the study region makes buffers, distances and areas meaningful.",
            "Computing Euclidean distance from longitude and latitude in degrees and interpreting it as a real distance.",
        ),
        (
            "Spatial data structures",
            "Vector data represent points, lines and polygons with attributes, while raster data represent a grid of cells with a geotransform, resolution and extent.",
            "Boundaries and events are stored as vector layers, while elevation and temperature surfaces are stored as rasters.",
            "Combining rasters with different resolutions or extents without aligning and resampling them first.",
        ),
        (
            "Spatial joins",
            "A spatial join matches features from two layers using a topological predicate such as intersects or within, and its result depends on the predicate and the shared CRS.",
            "It attaches census or district attributes to points and computes how many events fall inside each polygon.",
            "Joining two layers before confirming they share a datum and have valid geometries, which silently drops or duplicates features.",
        ),
        (
            "Spatial weights",
            "A spatial weights matrix encodes which units are neighbours and with what relative influence under a chosen definition such as contiguity, distance band or k-nearest neighbours.",
            "Row-standardised contiguity weights are the usual input to spatial autocorrelation tests and areal models.",
            "Using raw inverse-distance weights in a region of highly unequal unit sizes without checking that the result is not driven by geometry.",
        ),
        (
            "Spatial autocorrelation",
            "Spatial autocorrelation is the dependence of a variable on itself across locations, measured by statistics such as Moran's I under a specified weights matrix and null hypothesis.",
            "It tests whether residuals or rates cluster spatially beyond what the chosen weights imply.",
            "Interpreting Moran's I for rates from very different population sizes without accounting for variance instability.",
        ),
        (
            "Point patterns",
            "Point pattern analysis tests whether event locations are clustered, random or regular relative to a null process, often using Ripley's K function or nearest-neighbour distances.",
            "It screens disease clusters, crime incidents and facility locations for spatial structure.",
            "Ignoring the study boundary, which makes edge events appear isolated and biases the estimated clustering.",
        ),
        (
            "Spatial interpolation",
            "Spatial interpolation predicts values at unsampled locations, and kriging in particular requires a fitted variogram and assumptions of stationarity or trend.",
            "It produces continuous environmental surfaces from sparse monitoring stations with quantified prediction variance.",
            "Applying ordinary kriging across a strong trend that violates the assumed stationarity and reporting the surface as measured fact.",
        ),
        (
            "Areal data",
            "Areal data are counts or rates attached to polygons, and their models must account for unequal within-area precision and spatial dependence.",
            "Disease mapping and regional indicators require models that shrink unstable small-area rates.",
            "Treating a rate from a tiny population as equally reliable as a rate from a large population.",
        ),
        (
            "Geospatial visualization",
            "A map encodes location with a projection, scale, classification scheme and symbol system, each of which can amplify or suppress apparent pattern.",
            "Choosing a classification and a perceptually ordered colour scale should follow the question and the data type.",
            "Using a sequential ramp for a diverging quantity or a choropleth for raw counts that mainly map population size.",
        ),
        (
            "Spatial regression",
            "Spatial regression models add spatially lagged outcomes, spatially lagged errors or both when dependence violates the independence assumption of ordinary regression.",
            "House prices, regional voting and environmental exposure often require spatial lag or error models.",
            "Reporting ordinary least squares coefficients when residual spatial autocorrelation is strong and the standard errors are invalid.",
        ),
        (
            "Ecological fallacy",
            "The ecological fallacy is the inference of individual-level relationships from associations observed between group-level aggregates.",
            "It constrains what can be concluded from area-level correlations in policy and epidemiology.",
            "Claiming that a region-level association holds for individuals inside the region without individual-level evidence.",
        ),
        (
            "Reproducibility with spatial data",
            "Reproducible spatial analysis records the CRS, geometry versions, source dates and exact processing steps because each can change the result.",
            "Archiving code, layer versions and projection metadata lets another analyst regenerate the same map and statistics.",
            "Depending on a live web map service whose geometry or attribution can change without a recorded version.",
        ),
    ],
    "references": [
        {"title": "Geocomputation with R (free online book)", "url": "https://r.geocomp.com/"},
        {"title": "Spatial Data Science (free online book)", "url": "https://r-spatial.org/book/"},
        {"title": "GeoPandas documentation", "url": "https://geopandas.org/en/stable/docs.html"},
        {"title": "PostGIS documentation", "url": "https://postgis.net/documentation/"},
    ],
    "capstone": {
        "title": "A reproducible spatial analysis",
        "brief": (
            "Choose a question about a region, assemble at least two spatial layers, document their CRS and "
            "provenance, join them, test spatial autocorrelation, and fit a spatial regression or areal model. "
            "Include a privacy and coverage assessment."
        ),
        "deliverables": [
            "A data inventory with CRS, dates and licence for each layer",
            "Reproducible join and analysis code",
            "Autocorrelation diagnostics and a spatial model with interpretation",
            "A map and a note on coverage, aggregation and re-identification risk",
        ],
        "rubric": [
            "CRS and geometry decisions are explicit",
            "Spatial dependence is tested, not assumed away",
            "Maps use appropriate classification and colour",
            "Privacy and coverage limitations are stated",
        ],
    },
    "ethical_note": (
        "Location data can reveal home, workplace, worship and association, and combining a few points often "
        "re-identifies a person even after names are removed. Maps also encode coverage: people and places "
        "missing from a dataset disappear from the analysis, so publish at a safe aggregation, document who is "
        "absent and avoid releasing precise trajectories without consent."
    ),
    "notebook_title": "Maps, distance and dependence",
}
