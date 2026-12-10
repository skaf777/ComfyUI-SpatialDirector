"""SpatialDirector Semantic Compiler V2.0.

Deterministic, fact-preserving compilation of resolved SpatialDirector geometry
into the MiniMax H3 six-field prompt.

The package is intentionally layered:

``facts``      typed fact registry and value objects
``ontology``   predicate families, coordinate frames and source precedence
``extract``    structured facts from the Render analysis (never from prose)
``planner``    required / contextual / redundant fact selection
``validator``  consistency checks before language realization
``realize``    controlled language templates and spatial fragments
``manifest``   fragment -> fact traceability and checksums
``editor``     restricted artistic additions
``assembly``   protected six-field H3 assembly
``contract``   versioned JSON boundary over the existing STRING interfaces
``pipeline``   end-to-end compilation

The legacy V4 text parser in ``spatial_director.h3_compiler`` is kept as an
explicit legacy mode; nothing in this package reads spatial semantics from it.
"""

SCHEMA = 'spatialdirector.semantic_facts/2.0'
COMPILER_VERSION = '2.0.0'
