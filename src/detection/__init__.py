"""Layered safety detection: deterministic rules, ML classifier, optional LLM judge.

Import concrete layers from their modules (``detection.engine``,
``detection.rules``, ``detection.ml_detector``, ``detection.llm_judge``);
this package init stays import-light to avoid cycles with ``src.models``.
"""
