- **xAI Grok Voice realtime provider** in `adk-realtime`. With the `xai` feature, `xai::XaiRealtimeModel`
  connects to `wss://api.x.ai/v1/realtime` over the OpenAI protocol handler. It sends xAI's flat
  `session.update`, adds built-in server tools such as `web_search`, normalizes cumulative and
  `in_progress` input transcripts to `InputTranscriptDelta` events, reads and optionally sends
  binary PCM audio frames, and asks its `XaiTokenSource` for a bearer token on every connect, so
  rotating OAuth tokens keep reconnects working.
