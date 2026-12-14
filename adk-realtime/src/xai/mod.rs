//! xAI Grok Voice realtime provider.
//!
//! The Grok Voice API speaks the OpenAI Realtime event protocol with a few differences,
//! which this module absorbs so callers see the same [`ServerEvent`](crate::ServerEvent)
//! stream as with OpenAI.
//!
//! | Difference | Handling |
//! |------------|----------|
//! | Flat `session.update` (top-level `voice`, `turn_detection`, `reasoning`, no `type`) | [`XaiRealtimeSession`] sends the xAI shape |
//! | Built-in server tools (`web_search`, `x_search`) | [`XaiRealtimeModel::with_server_tool`] adds them next to function tools |
//! | Cumulative input transcripts, partials sent as `...completed` with `status: in_progress` | New text yields `InputTranscriptDelta`. The final transcript yields `InputTranscriptCompleted` |
//! | Optional binary audio frames (`audio.*.transport: "binary"`) | [`XaiRealtimeModel::with_binary_audio`] sends raw PCM frames and reads them back as `AudioDelta` |
//! | Short-lived bearer tokens | [`XaiTokenSource`] is asked for a token on every connect |
//!
//! # Example
//!
//! ```rust,no_run
//! use adk_realtime::xai::{XaiRealtimeModel, DEFAULT_MODEL};
//! use adk_realtime::{RealtimeConfig, RealtimeModel};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let model = XaiRealtimeModel::with_api_key(std::env::var("XAI_API_KEY")?, DEFAULT_MODEL);
//! let config = RealtimeConfig::default()
//!     .with_instruction("You are a helpful assistant.")
//!     .with_voice("eve")
//!     .with_server_vad();
//! let session = model.connect(config).await?;
//! session.close().await?;
//! # Ok(())
//! # }
//! ```

mod model;
mod session;

pub use model::XaiRealtimeModel;
pub use session::XaiRealtimeSession;

use crate::error::Result;
use async_trait::async_trait;

/// xAI realtime WebSocket URL.
pub const XAI_REALTIME_URL: &str = "wss://api.x.ai/v1/realtime";

/// Default Grok Voice model, which follows xAI's newest voice release.
pub const DEFAULT_MODEL: &str = "grok-voice-latest";

/// Grok Voice voices.
pub const XAI_VOICES: &[&str] = &["eve", "ara", "rex", "sal", "leo"];

/// Input transcription model xAI uses when transcription is requested.
pub const DEFAULT_TRANSCRIPTION_MODEL: &str = "grok-transcribe";

/// Supplies the bearer token for each connection.
///
/// xAI accepts an API key, and also short-lived OAuth access tokens that rotate. The
/// model asks for a token on every [`connect`](crate::RealtimeModel::connect), so a
/// source that refreshes on demand keeps reconnects working past token expiry.
///
/// # Example
///
/// ```rust
/// use adk_realtime::xai::XaiTokenSource;
///
/// struct FromEnv;
///
/// #[async_trait::async_trait]
/// impl XaiTokenSource for FromEnv {
///     async fn token(&self) -> adk_realtime::Result<String> {
///         std::env::var("XAI_API_KEY")
///             .map_err(|_| adk_realtime::RealtimeError::config("XAI_API_KEY is not set"))
///     }
/// }
/// ```
#[async_trait]
pub trait XaiTokenSource: Send + Sync {
    /// Returns a bearer token valid for at least the connection handshake.
    ///
    /// # Errors
    ///
    /// Returns an error when the source cannot supply a token for the handshake.
    async fn token(&self) -> Result<String>;
}

/// A fixed token, such as an xAI API key.
///
/// # Example
///
/// ```rust
/// use adk_realtime::xai::StaticToken;
///
/// let token = StaticToken::new("xai-...");
/// ```
#[derive(Clone)]
pub struct StaticToken(String);

impl StaticToken {
    /// Wraps a fixed bearer token.
    pub fn new(token: impl Into<String>) -> Self {
        Self(token.into())
    }
}

impl std::fmt::Debug for StaticToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StaticToken(<redacted>)")
    }
}

#[async_trait]
impl XaiTokenSource for StaticToken {
    async fn token(&self) -> Result<String> {
        Ok(self.0.clone())
    }
}
