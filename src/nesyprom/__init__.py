"""NeSyPROM: a neuro-symbolic pipeline for item-level depression screening from
clinical interviews (PHQ-8), with a probabilistic joint-posterior inference stage.

Outputs are screening estimates, never diagnoses. The method has two stages:

1. Interview reading (``nesyprom.pipeline``, command line
   ``python -m nesyprom.cli.read_interviews``). Per PHQ-8 item, a reader LLM
   extracts quoted evidence from the transcript, a deterministic verifier
   checks every quote, an identifiability state tells whether the evidence can
   support a rating, and the reader assigns a level (with answer-token
   log-probabilities) only when it can. The result is one trace per participant.
2. Joint probabilistic inference (JPI: ``nesyprom.fusion.joint``, command lines
   ``python -m nesyprom.cli.fit_jpi`` and ``python -m nesyprom.cli.predict_jpi``).
   A graded-response model over a latent severity grid combines the reads and
   the evidence-absence flags and returns item levels, the PHQ-8 total and the
   probability of a positive screen.

Module map:

- ``nesyprom.spec``                 protocol and source-profile compiler
- ``nesyprom.modules.evidence``     criterion evidence constructor + quote verifier
- ``nesyprom.modules.identifiability``  evidence status and compatible levels
- ``nesyprom.modules.draft``        reader (level and answer-token distribution)
- ``nesyprom.modules.aggregate``    aggregator and safety check
- ``nesyprom.pipeline``             the reader pipeline (``MindPipeline``)
- ``nesyprom.analysis``             trace -> numeric observation, channel join
- ``nesyprom.fusion``               graded-response model and joint model

Some internal identifiers (``MindPipeline``, the ``amber_*`` artifact schema
names, ``v3`` run names) are historical names kept for stability: they appear
in stored traces and artifacts, whose format they define.
"""

__version__ = "0.1.0"
