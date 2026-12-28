"""Course 33: Network Analytics.

Compact lessons are ``(title, definition, application, common_mistake)``
tuples; see ``datascience.academy.ml_courses`` for the detailed lesson
format and ``from_scratch`` builds.
"""

from __future__ import annotations

SPEC = {
    "number": 33,
    "id": "network-analytics",
    "title": "Network Analytics",
    "level": "Advanced",
    "track": "Domain analytics",
    "description": (
        "Network analytics studies relational data as graphs, where units are vertices and their connections "
        "are the object of interest. The course covers representation, centrality, communities, temporal and "
        "bipartite structure, null models and defensible inference."
    ),
    "prerequisites": [
        "Advanced Statistical Modeling or equivalent.",
        "Comfort with graphs, sets and basic probability.",
    ],
    "prerequisite_courses": ["advanced-statistical-modeling"],
    "outcomes": [
        "Represent relational data as directed, weighted, bipartite or temporal graphs",
        "Compute and interpret centrality, path and community measures",
        "Test network structure against degree-preserving null models",
        "Separate exploratory layout from statistical inference on networks",
    ],
    "lesson_topics": [
        (
            "Graph representations",
            "A graph represents units as vertices and relations as edges, and whether edges are directed, weighted or multiplex changes which algorithms and interpretations are valid.",
            "Sparse social graphs are usually stored as adjacency lists, while dense small graphs are convenient as matrices.",
            "Modelling an inherently directed relation such as following as undirected and then interpreting centrality as if direction did not matter.",
        ),
        (
            "Degree and paths",
            "Degree counts the edges incident to a vertex, and shortest paths measure reachability under a chosen edge cost and direction convention.",
            "They describe hubs and how quickly information or infection could traverse a network.",
            "Interpreting a short path in a similarity or correlation graph as a social or causal pathway.",
        ),
        (
            "Centrality",
            "Centrality measures rank vertices by degree, closeness, betweenness or eigenvector influence, each indexing a different notion of importance under different assumptions.",
            "Degree suits popularity, betweenness suits brokerage, and eigenvector centrality suits influence through well-connected neighbours.",
            "Presenting one centrality score as the importance of a vertex without naming the process it is meant to proxy.",
        ),
        (
            "Communities",
            "Community detection partitions a graph into groups with more internal than external edges, and modularity-based methods have a known resolution limit.",
            "It provides exploratory grouping of users, genes or documents for follow-up.",
            "Treating a modularity partition as a statistically validated population structure rather than one resolution-dependent clustering.",
        ),
        (
            "Assortativity",
            "Assortativity measures whether edges connect vertices with similar attributes, often as the correlation between attribute values at edge endpoints.",
            "It tests homophily by age, party or activity level in social and communication networks.",
            "Inferring homophily from the aggregate composition of neighbours without a null model that preserves degree and group sizes.",
        ),
        (
            "Bipartite networks",
            "A bipartite network has two vertex types with edges only between types, and projecting it to one mode induces dependence among the projected edges.",
            "User-item, author-paper and drug-target data are naturally bipartite.",
            "Projecting a bipartite graph and then analysing the projection as if its edges were independent observations.",
        ),
        (
            "Temporal networks",
            "Temporal networks record when each edge occurs, and aggregating over time can create paths and communities whose edges never coexist.",
            "Contact tracing, communication bursts and transaction sequences require time-respecting paths rather than static snapshots.",
            "Aggregating a year of edges and interpreting the static structure as if all relationships were simultaneous.",
        ),
        (
            "Null models",
            "A null model specifies a random graph distribution against which observed structure is tested, such as degree-preserving rewiring or a configuration model.",
            "It separates genuine clustering or assortativity from what the degree sequence alone would produce.",
            "Comparing observed clustering with an Erdős–Rényi null that preserves no degree structure, so the test mainly detects degree heterogeneity.",
        ),
        (
            "Network visualisation",
            "Network visualisation uses layout algorithms that optimise readability, so positions represent an algorithmic compromise rather than measured distances.",
            "It supports exploratory communication of communities and bridges when accompanied by a clear caveat.",
            "Reading spatial proximity in a force-directed layout as network closeness or as evidence of a community.",
        ),
        (
            "Inference on networks",
            "Inference on networks must account for dependence among connected units and for the fact that the network is often sampled, aggregated or measured with error.",
            "Uncertainty in community assignments, edge prediction and vertex-level regression requires resampling or explicit network models.",
            "Fitting ordinary regression to vertex outcomes while ignoring dependence among connected vertices and the sampling of the graph itself.",
        ),
    ],
    "references": [
        {"title": "NetworkX documentation", "url": "https://networkx.org/documentation/stable/"},
        {"title": "Network Science (free online book)", "url": "https://networksciencebook.com/"},
        {"title": "python-igraph documentation", "url": "https://igraph.org/python/"},
        {"title": "Community detection in graphs (free review preprint)", "url": "https://arxiv.org/abs/0906.0612"},
    ],
    "capstone": {
        "title": "A network description tested against a null",
        "brief": (
            "Assemble a relational dataset, describe degree, paths and communities, and test one structural "
            "claim against a degree-preserving null model. Present a visualisation with an explicit warning "
            "about layout."
        ),
        "deliverables": [
            "A provenance and graph-construction note",
            "Centrality and community results with sensitivity to resolution",
            "A null-model test for one structural claim",
            "A visualisation and a short interpretation memo",
        ],
        "rubric": [
            "The graph representation matches the relation's direction and weight",
            "Centrality is tied to a stated process",
            "Null-model comparison is appropriate",
            "Layout is not treated as evidence",
        ],
    },
    "notebook_title": "Graphs under scrutiny",
}
