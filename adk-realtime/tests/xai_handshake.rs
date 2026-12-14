#![cfg(feature = "xai")]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use adk_realtime::audio::AudioChunk;
use adk_realtime::config::ToolDefinition;
use adk_realtime::xai::{DEFAULT_MODEL, XaiRealtimeModel, XaiTokenSource};
use adk_realtime::{
    BoxedSession, RealtimeConfig, RealtimeModel, RealtimeSession, ServerEvent, VadConfig,
};
use async_trait::async_trait;
use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::{TcpListener, TcpStream};
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
use tokio_tungstenite::{WebSocketStream, accept_hdr_async};

const LOCAL_TIMEOUT: Duration = Duration::from_secs(5);
const TEST_MODEL: &str = "test/grok";

struct LocalServer {
    listener: TcpListener,
    url: String,
}

impl LocalServer {
    async fn bind() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        Self { listener, url: format!("ws://{addr}/v1/realtime") }
    }

    async fn connect(
        &self,
        model: &XaiRealtimeModel,
        config: RealtimeConfig,
        expected_token: &str,
    ) -> (BoxedSession, WebSocketStream<TcpStream>) {
        let accept = async {
            let (socket, _) = self.listener.accept().await.unwrap();
            let authority = socket.local_addr().unwrap().to_string();
            #[expect(clippy::result_large_err, reason = "tungstenite sets the callback error type")]
            let check = |request: &Request, response: Response| {
                assert_eq!(request.headers()["Host"], authority);
                assert_eq!(request.headers()["Authorization"], format!("Bearer {expected_token}"));
                assert_eq!(request.uri().path(), "/v1/realtime");
                assert_eq!(request.uri().query(), Some("model=test%2Fgrok"));
                Ok(response)
            };
            accept_hdr_async(socket, check).await.unwrap()
        };
        let (session, socket) =
            timeout(LOCAL_TIMEOUT, async { tokio::join!(model.connect(config), accept) })
                .await
                .expect("loopback handshake timed out");
        (session.unwrap(), socket)
    }
}

async fn frame(socket: &mut WebSocketStream<TcpStream>) -> Message {
    timeout(LOCAL_TIMEOUT, socket.next())
        .await
        .expect("timed out waiting for a client frame")
        .expect("client disconnected")
        .unwrap()
}

async fn json_frame(socket: &mut WebSocketStream<TcpStream>) -> Value {
    let Message::Text(text) = frame(socket).await else { panic!("expected a text frame") };
    serde_json::from_str(&text).unwrap()
}

async fn event(session: &dyn RealtimeSession) -> ServerEvent {
    timeout(LOCAL_TIMEOUT, session.next_event())
        .await
        .expect("timed out waiting for a server event")
        .expect("server disconnected")
        .unwrap()
}

struct RotatingToken(AtomicUsize);

#[async_trait]
impl XaiTokenSource for RotatingToken {
    async fn token(&self) -> adk_realtime::Result<String> {
        let n = self.0.fetch_add(1, Ordering::Relaxed) + 1;
        Ok(format!("token-{n}"))
    }
}

#[tokio::test]
async fn obtains_a_fresh_bearer_for_each_connection() {
    let server = LocalServer::bind().await;
    let model = XaiRealtimeModel::new(Arc::new(RotatingToken(AtomicUsize::new(0))), TEST_MODEL)
        .with_base_url(&server.url);
    for token in ["token-1", "token-2"] {
        let (session, _peer) = server.connect(&model, RealtimeConfig::default(), token).await;
        session.close().await.unwrap();
    }
}

#[tokio::test]
async fn first_frame_configures_the_complete_xai_session() {
    let server = LocalServer::bind().await;
    let model = XaiRealtimeModel::with_api_key("test-key", TEST_MODEL)
        .with_base_url(&server.url)
        .with_binary_audio(true)
        .with_server_tool(json!({ "type": "web_search" }));
    let mut config = RealtimeConfig::default()
        .with_instruction("Be brief.")
        .with_voice("eve")
        .with_vad(VadConfig {
            threshold: Some(0.5),
            prefix_padding_ms: Some(200),
            silence_duration_ms: Some(450),
            ..VadConfig::server_vad()
        })
        .with_transcription()
        .with_tool(
            ToolDefinition::new("weather")
                .with_description("Read the weather.")
                .with_parameters(json!({ "type": "object", "properties": {} })),
        );
    config.extra = Some(json!({
        "audio": { "output": { "speed": 1.3 } },
        "reasoning": { "effort": "none" }
    }));
    let (session, mut peer) = server.connect(&model, config, "test-key").await;
    assert_eq!(
        json_frame(&mut peer).await,
        json!({
            "type": "session.update",
            "session": {
                "instructions": "Be brief.",
                "voice": "eve",
                "turn_detection": {
                    "type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 200,
                    "silence_duration_ms": 450
                },
                "audio": {
                    "input": {
                        "format": { "type": "audio/pcm", "rate": 24000 },
                        "transport": "binary", "transcription": { "model": "grok-transcribe" }
                    },
                    "output": {
                        "format": { "type": "audio/pcm", "rate": 24000 },
                        "transport": "binary", "speed": 1.3
                    }
                },
                "tools": [
                    { "type": "function", "name": "weather", "description": "Read the weather.",
                      "parameters": { "type": "object", "properties": {} } },
                    { "type": "web_search" }
                ],
                "reasoning": { "effort": "none" }
            }
        })
    );
    session.close().await.unwrap();
}

#[tokio::test]
async fn audio_uses_the_negotiated_transport_and_close_reaches_the_peer() {
    let server = LocalServer::bind().await;
    let model = XaiRealtimeModel::with_api_key("test-key", TEST_MODEL).with_base_url(&server.url);
    let pcm = AudioChunk::pcm16_24khz(vec![1, 0, 2, 0]);
    for binary in [false, true] {
        let model = model.clone().with_binary_audio(binary);
        let (session, mut peer) =
            server.connect(&model, RealtimeConfig::default(), "test-key").await;
        assert!(session.is_connected());
        assert_eq!(json_frame(&mut peer).await["type"], "session.update");
        session.send_audio(&pcm).await.unwrap();
        if binary {
            assert_eq!(frame(&mut peer).await, Message::Binary(pcm.data.clone().into()));
            for message in [
                json!({ "type": "response.created", "response": { "id": "r" } }),
                json!({ "type": "response.output_item.added", "response_id": "r", "output_index": 1, "item": { "id": "i", "type": "message" } }),
            ] {
                peer.send(Message::text(message.to_string())).await.unwrap();
            }
            peer.send(Message::binary(vec![3, 0, 4, 0])).await.unwrap();
            assert!(matches!(event(session.as_ref()).await, ServerEvent::ResponseCreated { .. }));
            assert!(matches!(event(session.as_ref()).await, ServerEvent::OutputItemAdded { .. }));
            assert!(matches!(event(session.as_ref()).await,
                ServerEvent::AudioDelta { response_id, item_id, output_index: 1, delta, .. }
                    if response_id == "r" && item_id == "i" && delta == [3, 0, 4, 0]));
        } else {
            assert_eq!(
                json_frame(&mut peer).await,
                json!({ "type": "input_audio_buffer.append", "audio": "AQACAA==" })
            );
        }
        session.close().await.unwrap();
        assert!(!session.is_connected());
        assert!(matches!(frame(&mut peer).await, Message::Close(_)));
    }
}

#[tokio::test]
async fn cumulative_transcripts_emit_only_new_suffixes_then_the_final_text() {
    let server = LocalServer::bind().await;
    let model = XaiRealtimeModel::with_api_key("test-key", TEST_MODEL).with_base_url(&server.url);
    let (session, mut peer) = server.connect(&model, RealtimeConfig::default(), "test-key").await;
    for (kind, status, text) in [
        ("completed", "in_progress", "rain"),
        ("updated", "in_progress", "rain today"),
        ("updated", "in_progress", "rain today"),
        ("updated", "in_progress", "rain tomorrow"),
        ("updated", "in_progress", "rain tomorrow morning"),
        ("completed", "completed", "Rain tomorrow morning."),
    ] {
        let message = json!({
            "type": format!("conversation.item.input_audio_transcription.{kind}"),
            "item_id": "user-1", "content_index": 1, "status": status, "transcript": text
        });
        peer.send(Message::text(message.to_string())).await.unwrap();
    }
    for expected in ["rain", " today", " morning"] {
        assert!(matches!(event(session.as_ref()).await,
            ServerEvent::InputTranscriptDelta { item_id, content_index: 1, delta }
                if item_id == "user-1" && delta == expected));
    }
    assert!(matches!(event(session.as_ref()).await,
        ServerEvent::InputTranscriptCompleted { item_id, content_index: 1, transcript }
            if item_id == "user-1" && transcript == "Rain tomorrow morning."));
    session.close().await.unwrap();
}

#[tokio::test]
#[ignore = "manual live Grok Voice turn using XAI_API_KEY"]
async fn live_grok_voice_responds_to_a_text_turn() {
    let key = std::env::var("XAI_API_KEY").expect("set XAI_API_KEY for the manual smoke test");
    let model = XaiRealtimeModel::with_api_key(key, DEFAULT_MODEL);
    timeout(Duration::from_secs(30), async {
        let session = model.connect(RealtimeConfig::default().with_voice("eve")).await.unwrap();
        session.send_text("Say hello.").await.unwrap();
        session.create_response().await.unwrap();
        loop {
            match session.next_event().await.expect("xAI closed before the response").unwrap() {
                ServerEvent::ResponseCreated { .. } => break,
                ServerEvent::Error { error, .. } => panic!("xAI rejected the turn: {error:?}"),
                _ => {}
            }
        }
        session.close().await.unwrap();
        assert!(!session.is_connected());
    })
    .await
    .expect("xAI did not respond and close within 30 seconds");
}
