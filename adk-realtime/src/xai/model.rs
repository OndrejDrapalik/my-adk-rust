//! xAI Grok Voice model.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use super::session::{XaiOptions, XaiRealtimeSession};
use super::{StaticToken, XAI_REALTIME_URL, XAI_VOICES, XaiTokenSource};
use crate::audio::AudioFormat;
use crate::config::RealtimeConfig;
use crate::error::Result;
use crate::model::RealtimeModel;
use crate::openai::OpenAIProtocolHandler;
use crate::session::BoxedSession;

/// xAI Grok Voice model for creating realtime sessions.
///
/// # Example
///
/// ```rust
/// use adk_realtime::xai::XaiRealtimeModel;
/// use serde_json::json;
///
/// let model = XaiRealtimeModel::with_api_key("xai-...", "grok-voice-latest")
///     .with_binary_audio(true)
///     .with_server_tool(json!({ "type": "web_search" }));
/// assert_eq!(model.websocket_url(), "wss://api.x.ai/v1/realtime?model=grok-voice-latest");
/// ```
#[derive(Clone)]
pub struct XaiRealtimeModel {
    token: Arc<dyn XaiTokenSource>,
    model_id: String,
    base_url: String,
    options: XaiOptions,
}

impl XaiRealtimeModel {
    /// Creates a model that asks `token` for a bearer token on every connect.
    pub fn new(token: Arc<dyn XaiTokenSource>, model_id: impl Into<String>) -> Self {
        Self {
            token,
            model_id: model_id.into(),
            base_url: XAI_REALTIME_URL.to_string(),
            options: XaiOptions::default(),
        }
    }

    /// Creates a model authenticated with a fixed xAI API key.
    pub fn with_api_key(api_key: impl Into<String>, model_id: impl Into<String>) -> Self {
        Self::new(Arc::new(StaticToken::new(api_key)), model_id)
    }

    /// Sets a custom WebSocket base URL, for proxies and tests.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Sends and receives audio as binary WebSocket frames of raw PCM16 instead of
    /// base64 JSON. Base64 frames are still read when the server sends them.
    pub fn with_binary_audio(mut self, enabled: bool) -> Self {
        self.options.binary_audio = enabled;
        self
    }

    /// Adds an xAI built-in server tool, such as `{"type": "web_search"}` or
    /// `{"type": "x_search"}`, to every session update next to the function tools.
    pub fn with_server_tool(mut self, tool: Value) -> Self {
        self.options.server_tools.push(tool);
        self
    }

    /// The WebSocket URL this model connects to.
    pub fn websocket_url(&self) -> String {
        let model: String =
            url::form_urlencoded::byte_serialize(self.model_id.as_bytes()).collect();
        format!("{}?model={model}", self.base_url)
    }
}

impl std::fmt::Debug for XaiRealtimeModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XaiRealtimeModel")
            .field("model_id", &self.model_id)
            .field("base_url", &self.base_url)
            .field("binary_audio", &self.options.binary_audio)
            .field("server_tools", &self.options.server_tools.len())
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl RealtimeModel for XaiRealtimeModel {
    fn provider(&self) -> &str {
        "xai"
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn supported_input_formats(&self) -> Vec<AudioFormat> {
        vec![AudioFormat::pcm16_24khz()]
    }

    fn supported_output_formats(&self) -> Vec<AudioFormat> {
        vec![AudioFormat::pcm16_24khz()]
    }

    fn available_voices(&self) -> Vec<&str> {
        XAI_VOICES.to_vec()
    }

    async fn connect(&self, config: RealtimeConfig) -> Result<BoxedSession> {
        let token = self.token.token().await?;
        let session = XaiRealtimeSession::connect(
            &self.websocket_url(),
            &token,
            config,
            self.options.clone(),
        )
        .await?;
        Ok(Box::new(OpenAIProtocolHandler::new(session)))
    }
}
