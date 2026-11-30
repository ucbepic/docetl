# Split a Transcript by Agenda Item

Store transcripts as JSON records in `transcripts.json`, for example:

```json
[
  {
    "meeting": "Planning",
    "transcript": "Chair: Welcome and opening remarks. Budget review starts here today with revenue forecasts. Staffing plans are our next agenda item for discussion."
  }
]
```

This pipeline splits each transcript at agenda changes, then adds the previous
chunk as context using gather. The model chooses the boundaries; short documents
may remain a single chunk.

```yaml
default_model: gpt-4o-mini

datasets:
  transcripts:
    type: file
    path: transcripts.json

operations:
  - name: split_by_topic
    type: split
    split_key: transcript
    method: llm
    model: gpt-4o-mini
    method_kwargs:
      split_criteria_prompt: |
        Start a new chunk whenever {{ input.meeting }} moves to a new agenda item.
      window_tokens: 4000
      overlap_tokens: 200
      max_chunk_tokens: 6000
      max_calls_per_doc: 50

  - name: agenda_context
    type: gather
    content_key: transcript_chunk
    doc_id_key: split_by_topic_id
    order_key: split_by_topic_chunk_num
    peripheral_chunks:
      previous:
        tail:
          count: 1

pipeline:
  steps:
    - name: meeting_chunks
      input: transcripts
      operations:
        - split_by_topic
        - agenda_context
  output:
    type: file
    path: agenda_chunks.json
```

Split preserves the transcript and meeting fields and adds `transcript_chunk`,
`split_by_topic_id`, and `split_by_topic_chunk_num`. Gather adds
`transcript_chunk_rendered` with neighboring context. See the
[LLM method reference](../operators/split.md#llm-method) for limits, caching, and
fallback behavior.
