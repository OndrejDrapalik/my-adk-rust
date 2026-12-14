//! xAI Grok Voice WebSocket session.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Map, Value, json};
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::http::{Request, Uri};

use super::DEFAULT_TRANSCRIPTION_MODEL;
use crate::audio::AudioChunk;
use crate::config::{RealtimeConfig, VadMode};
use crate::error::{RealtimeError, Result};
use crate::events::ServerEvent;
use crate::openai::{
    CLOSE_GRACE, OUTBOUND_CAPACITY, OpenAITransportLink, generate_ws_key, shutdown_writer,
    writer_loop,
};

type WsStream =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;
struct Receiver {
    source: futures::stream::SplitStream<WsStream>,
    normalizer: Normalizer,
}

const PCM_FORMAT: &str = "audio/pcm";
const SAMPLE_RATE: u32 = 24_000;
const TRANSCRIPTION_COMPLETED: &str = "conversation.item.input_audio_transcription.completed";
const TRANSCRIPTION_UPDATED: &str = "conversation.item.input_audio_transcription.updated";
const TRANSCRIPTION_DELTA: &str = "conversation.item.input_audio_transcription.delta";

/// Provider options the model hands to every session it opens.
#[derive(Debug, Clone, Default)]
pub(crate) struct XaiOptions {
    pub(crate) binary_audio: bool,
    pub(crate) server_tools: Vec<Value>,
}

/// One Grok Voice WebSocket connection.
///
/// Wrapped in [`OpenAIProtocolHandler`](crate::openai::OpenAIProtocolHandler) by
/// [`XaiRealtimeModel`](super::XaiRealtimeModel), so client events use the OpenAI
/// protocol and only the session shape and the incoming frames differ.
pub struct XaiRealtimeSession {
    session_id: String,
    connected: Arc<AtomicBool>,
    outbound: mpsc::Sender<Message>,
    close: Mutex<Option<oneshot::Sender<()>>>,
    writer: Mutex<Option<JoinHandle<()>>>,
    receiver: Mutex<Receiver>,
    options: XaiOptions,
}

impl XaiRealtimeSession {
    /// Opens the socket at `url` with `token` as the bearer and sends the initial
    /// `session.update` built from `config`.
    ///
    /// # Errors
    ///
    /// Returns [`RealtimeError::ConnectionError`] when the socket cannot be opened.
    pub(crate) async fn connect(
        url: &str,
        token: &str,
        config: RealtimeConfig,
        options: XaiOptions,
    ) -> Result<Self> {
        adk_core::ensure_crypto_provider();
        let uri: Uri =
            url.parse().map_err(|e| RealtimeError::connection(format!("Invalid URL: {e}")))?;
        let host = uri.host().ok_or_else(|| RealtimeError::connection("Missing WebSocket host"))?;
        let host = match uri.port() {
            Some(port) => format!("{host}:{port}"),
            None => host.to_owned(),
        };
        let request = Request::builder()
            .uri(uri)
            .header("Host", host)
            .header("Authorization", format!("Bearer {token}"))
            .header("Sec-WebSocket-Key", generate_ws_key())
            .header("Sec-WebSocket-Version", "13")
            .header("Connection", "Upgrade")
            .header("Upgrade", "websocket")
            .body(())
            .map_err(|e| RealtimeError::connection(format!("Request build error: {e}")))?;

        let (ws_stream, _response) = connect_async(request).await.map_err(|e| {
            RealtimeError::connection(format!("xAI realtime WebSocket connect error: {e}"))
        })?;
        let (sink, source) = ws_stream.split();
        let connected = Arc::new(AtomicBool::new(true));
        let (outbound, outbound_rx) = mpsc::channel(OUTBOUND_CAPACITY);
        let (close, close_rx) = oneshot::channel();
        let writer = tokio::spawn(writer_loop(sink, outbound_rx, close_rx, Arc::clone(&connected)));

        let session = Self {
            session_id: uuid::Uuid::new_v4().to_string(),
            connected,
            outbound,
            close: Mutex::new(Some(close)),
            writer: Mutex::new(Some(writer)),
            receiver: Mutex::new(Receiver { source, normalizer: Normalizer::default() }),
            options,
        };
        session.configure_session(config).await?;
        Ok(session)
    }

    async fn send_message(&self, message: Message) -> Result<()> {
        self.outbound
            .send(message)
            .await
            .map_err(|e| RealtimeError::connection(format!("Send error: {e}")))
    }
}

#[async_trait]
impl OpenAITransportLink for XaiRealtimeSession {
    fn session_id(&self) -> &str {
        &self.session_id
    }

    fn is_connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }

    async fn send_raw(&self, payload: &Value) -> Result<()> {
        let text = serde_json::to_string(payload)
            .map_err(|e| RealtimeError::protocol(format!("JSON serialize error: {e}")))?;
        self.send_message(Message::Text(text.into())).await
    }

    async fn send_audio(&self, audio: &AudioChunk) -> Result<()> {
        if self.options.binary_audio {
            return self.send_message(Message::Binary(audio.data.clone().into())).await;
        }
        self.send_audio_base64(&audio.to_base64()).await
    }

    async fn receive_raw(&self) -> Option<Result<ServerEvent>> {
        let mut receiver = self.receiver.lock().await;
        loop {
            let frame = match receiver.source.next().await {
                Some(Ok(frame)) => frame,
                Some(Err(e)) => {
                    self.connected.store(false, Ordering::SeqCst);
                    return Some(Err(RealtimeError::connection(format!("Receive error: {e}"))));
                }
                None => {
                    self.connected.store(false, Ordering::SeqCst);
                    return None;
                }
            };
            let event = match frame {
                Message::Text(text) => {
                    let Ok(value) = serde_json::from_str::<Value>(&text) else {
                        tracing::warn!(
                            payload.bytes = text.len(),
                            "xai realtime frame is not valid json"
                        );
                        continue;
                    };
                    let normalized = receiver.normalizer.text(value);
                    match normalized {
                        Some(value) => parse_event(value),
                        None => continue,
                    }
                }
                Message::Binary(bytes) => receiver.normalizer.binary_audio(bytes.to_vec()),
                Message::Close(_) => {
                    self.connected.store(false, Ordering::SeqCst);
                    return None;
                }
                Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => continue,
            };
            return Some(Ok(event));
        }
    }

    async fn close(&self) -> Result<()> {
        self.connected.store(false, Ordering::SeqCst);
        shutdown_writer(&self.close, &self.writer, CLOSE_GRACE).await
    }

    async fn configure_session(&self, config: RealtimeConfig) -> Result<()> {
        let session = convert_config_to_xai(&config, &self.options);
        self.send_raw(&json!({ "type": "session.update", "session": session })).await
    }
}

impl Drop for XaiRealtimeSession {
    // A writer parked on a stalled peer has nothing else to wake it.
    fn drop(&mut self) {
        if let Some(handle) = self.writer.get_mut().take() {
            handle.abort();
        }
    }
}

impl std::fmt::Debug for XaiRealtimeSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XaiRealtimeSession")
            .field("session_id", &self.session_id)
            .field("connected", &self.connected.load(Ordering::SeqCst))
            .finish_non_exhaustive()
    }
}

fn parse_event(value: Value) -> ServerEvent {
    let event_type = value.get("type").and_then(Value::as_str).unwrap_or("unknown").to_string();
    match serde_json::from_value::<ServerEvent>(value) {
        Ok(event) => event,
        Err(error) => {
            tracing::warn!(
                event.type = %event_type,
                error = %error,
                "recognized xai realtime event failed to parse"
            );
            ServerEvent::Unknown
        }
    }
}

/// Maps xAI frames onto the OpenAI event shapes [`ServerEvent`] models.
#[derive(Debug, Default)]
struct Normalizer {
    /// The cumulative transcript last seen per input item.
    partials: HashMap<String, String>,
    /// The assistant item that binary audio frames belong to.
    audio_item: String,
    output_index: u32,
    response_id: String,
}

impl Normalizer {
    /// The OpenAI-shaped frame for `frame`, or `None` when it carries nothing new.
    fn text(&mut self, mut frame: Value) -> Option<Value> {
        let event_type = frame.get("type").and_then(Value::as_str).unwrap_or_default().to_string();
        match event_type.as_str() {
            TRANSCRIPTION_COMPLETED => {
                let final_transcript = frame
                    .get("status")
                    .and_then(Value::as_str)
                    .is_none_or(|status| status == "completed");
                if !final_transcript {
                    return self.partial(&frame);
                }
                if let Some(item) = frame.get("item_id").and_then(Value::as_str) {
                    self.partials.remove(item);
                }
            }
            TRANSCRIPTION_UPDATED => return self.partial(&frame),
            "response.created" => {
                self.audio_item.clear();
                self.output_index = 0;
                self.response_id = frame
                    .pointer("/response/id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
            }
            "response.output_item.added" => {
                self.audio_item = frame
                    .pointer("/item/id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                self.output_index = frame
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .and_then(|index| u32::try_from(index).ok())
                    .unwrap_or_default();
            }
            _ => {}
        }
        fill_defaults(&mut frame);
        Some(frame)
    }

    /// A cumulative partial transcript as an OpenAI delta: the words added since the
    /// last partial of the same item. A revision of earlier words emits nothing.
    fn partial(&mut self, frame: &Value) -> Option<Value> {
        let item = frame.get("item_id").and_then(Value::as_str).unwrap_or_default().to_string();
        let transcript = frame.get("transcript").and_then(Value::as_str).unwrap_or_default();
        let previous =
            self.partials.insert(item.clone(), transcript.to_string()).unwrap_or_default();
        let added = transcript.strip_prefix(previous.as_str())?;
        if added.is_empty() {
            return None;
        }
        Some(json!({
            "type": TRANSCRIPTION_DELTA,
            "item_id": item,
            "content_index": frame.get("content_index").and_then(Value::as_u64).unwrap_or(0),
            "delta": added,
        }))
    }

    fn binary_audio(&self, delta: Vec<u8>) -> ServerEvent {
        ServerEvent::AudioDelta {
            event_id: String::new(),
            response_id: self.response_id.clone(),
            item_id: self.audio_item.clone(),
            output_index: self.output_index,
            content_index: 0,
            delta,
        }
    }
}

/// Adds the identifiers OpenAI always sends and xAI sometimes omits, so a frame that
/// differs only by a missing id still parses. Keys a variant does not declare are ignored.
fn fill_defaults(frame: &mut Value) {
    let Value::Object(object) = frame else { return };
    for key in ["event_id", "response_id", "item_id"] {
        object.entry(key).or_insert_with(|| json!(""));
    }
    for key in ["output_index", "content_index", "audio_start_ms", "audio_end_ms"] {
        object.entry(key).or_insert_with(|| json!(0));
    }
    if let Some(Value::Object(error)) = object.get_mut("error") {
        error.entry("type").or_insert_with(|| json!("error"));
        error.entry("message").or_insert_with(|| json!(""));
    }
}

/// The xAI `session.update` session object for `config`.
///
/// xAI takes `voice`, `turn_detection` and `reasoning` at the top level and no `type`.
/// `config.extra` is merged in last, recursively, so `{"audio": {"output": {"speed": 1.2}}}`
/// sets one nested field without replacing the rest.
fn convert_config_to_xai(config: &RealtimeConfig, options: &XaiOptions) -> Value {
    let mut session = Map::new();
    if let Some(instruction) = &config.instruction {
        session.insert("instructions".into(), json!(instruction));
    }
    if let Some(voice) = &config.voice {
        session.insert("voice".into(), json!(voice));
    }
    if let Some(vad) = &config.turn_detection {
        let turn_detection = match vad.mode {
            // xAI has no semantic VAD; server VAD is the closest equivalent.
            VadMode::ServerVad | VadMode::SemanticVad => {
                let mut detection = json!({ "type": "server_vad" });
                if let Some(threshold) = vad.threshold {
                    detection["threshold"] = json!(threshold);
                }
                if let Some(prefix) = vad.prefix_padding_ms {
                    detection["prefix_padding_ms"] = json!(prefix);
                }
                if let Some(silence) = vad.silence_duration_ms {
                    detection["silence_duration_ms"] = json!(silence);
                }
                detection
            }
            VadMode::None => json!({ "type": null }),
        };
        session.insert("turn_detection".into(), turn_detection);
    }

    let format = json!({ "type": PCM_FORMAT, "rate": SAMPLE_RATE });
    let mut input = json!({ "format": format });
    let mut output = json!({ "format": format });
    if options.binary_audio {
        input["transport"] = json!("binary");
        output["transport"] = json!("binary");
    }
    if let Some(transcription) = &config.input_audio_transcription {
        // `with_transcription` defaults to an OpenAI model xAI does not serve.
        let model = if transcription.model.starts_with("grok") {
            transcription.model.as_str()
        } else {
            DEFAULT_TRANSCRIPTION_MODEL
        };
        input["transcription"] = json!({ "model": model });
    }
    session.insert("audio".into(), json!({ "input": input, "output": output }));

    let mut tools: Vec<Value> = config
        .tools
        .iter()
        .flatten()
        .map(|tool| {
            let mut definition = json!({ "type": "function", "name": tool.name });
            if let Some(description) = &tool.description {
                definition["description"] = json!(description);
            }
            if let Some(parameters) = &tool.parameters {
                definition["parameters"] = parameters.clone();
            }
            definition
        })
        .collect();
    tools.extend(options.server_tools.iter().cloned());
    if config.tools.is_some() || !tools.is_empty() {
        session.insert("tools".into(), Value::Array(tools));
    }
    if let Some(tool_choice) = &config.tool_choice {
        session.insert("tool_choice".into(), json!(tool_choice));
    }

    let mut session = Value::Object(session);
    if let Some(extra @ Value::Object(_)) = &config.extra {
        merge(&mut session, extra);
    }
    session
}

fn merge(base: &mut Value, overlay: &Value) {
    match (base, overlay) {
        (Value::Object(base), Value::Object(overlay)) => {
            for (key, value) in overlay {
                match base.get_mut(key) {
                    Some(existing) if existing.is_object() && value.is_object() => {
                        merge(existing, value)
                    }
                    _ => {
                        base.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        (base, overlay) => *base = overlay.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::VadConfig;

    #[test]
    fn disabled_turn_detection_sends_a_null_type() {
        let config = RealtimeConfig::default().with_vad(VadConfig::disabled());
        let session = convert_config_to_xai(&config, &XaiOptions::default());
        assert_eq!(session["turn_detection"], json!({ "type": null }));
        assert_eq!(session.get("tools"), None);
    }

    #[test]
    fn cumulative_partials_become_deltas_and_the_final_transcript_passes_through() {
        let mut normalizer = Normalizer::default();
        let partial = |text: &str| {
            json!({
                "type": TRANSCRIPTION_COMPLETED,
                "status": "in_progress",
                "item_id": "item_1",
                "content_index": 0,
                "transcript": text,
            })
        };

        assert_eq!(
            normalizer.text(partial("open the")),
            Some(json!({
                "type": TRANSCRIPTION_DELTA,
                "item_id": "item_1",
                "content_index": 0,
                "delta": "open the",
            }))
        );
        assert_eq!(normalizer.text(partial("open the")), None);
        let next = normalizer.text(partial("open the jarvis tab")).unwrap();
        assert_eq!(next["delta"], " jarvis tab");

        let completed = json!({
            "type": TRANSCRIPTION_COMPLETED,
            "item_id": "item_1",
            "content_index": 0,
            "transcript": "Open the Jarvis tab.",
        });
        let event = parse_event(normalizer.text(completed).unwrap());
        assert!(matches!(
            event,
            ServerEvent::InputTranscriptCompleted { ref transcript, .. } if transcript == "Open the Jarvis tab."
        ));
        assert!(normalizer.partials.is_empty());
    }

    #[test]
    fn a_frame_missing_ids_still_parses() {
        let mut normalizer = Normalizer::default();
        let frame = json!({ "type": "input_audio_buffer.speech_started" });
        let event = parse_event(normalizer.text(frame).unwrap());
        assert!(matches!(event, ServerEvent::SpeechStarted { audio_start_ms: 0, .. }));

        let error = json!({ "type": "error", "error": { "message": "bad session" } });
        let event = parse_event(normalizer.text(error).unwrap());
        assert!(
            matches!(event, ServerEvent::Error { ref error, .. } if error.message == "bad session")
        );
    }

    #[test]
    fn binary_audio_belongs_to_the_current_response_item() {
        let mut normalizer = Normalizer::default();
        normalizer.text(json!({ "type": "response.created", "response": { "id": "resp_1" } }));
        normalizer.text(json!({
            "type": "response.output_item.added",
            "response_id": "resp_1",
            "item": { "id": "item_9", "type": "message" },
        }));
        let event = normalizer.binary_audio(vec![1, 0, 2, 0]);
        assert!(matches!(
            event,
            ServerEvent::AudioDelta { ref response_id, ref item_id, ref delta, .. }
                if response_id == "resp_1" && item_id == "item_9" && delta == &vec![1, 0, 2, 0]
        ));
    }
}
