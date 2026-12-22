from src.types.memory import KnowledgeEntry, Source, Verification


def link_sources(
    sources: dict[str, Source], knowledge_id: str, evidence_ids: tuple[str, ...]
) -> None:
    for ref in evidence_ids:
        source = sources.get(ref)
        if source and knowledge_id not in source.related_knowledge_ids:
            sources[ref] = source.model_copy(
                update={"related_knowledge_ids": (*source.related_knowledge_ids, knowledge_id)}
            )


def checked_knowledge(
    knowledge: dict[str, KnowledgeEntry],
    checks: tuple[Verification, ...],
    check: Verification,
) -> dict[str, KnowledgeEntry]:
    entry = knowledge[check.knowledge_id]
    outcomes = {v.outcome for v in (*checks, check) if v.knowledge_id == entry.id}
    status = entry.status
    if "failed" in outcomes:
        status = "disputed" if "passed" in outcomes else "refuted"
    elif "passed" in outcomes:
        status = "supported"

    updated = knowledge.copy()
    updated[entry.id] = entry.model_copy(update={"status": status})

    # Each dependency predates its dependent, so insertion order is topological.
    for key, item in updated.items():
        if item.status != "refuted" and any(
            updated[ref].status in {"refuted", "disputed"} for ref in item.depends_on
        ):
            updated[key] = item.model_copy(update={"status": "disputed"})
    return updated
