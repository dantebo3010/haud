//! A minimal client for OpenAI-compatible chat endpoints (llama.cpp
//! `llama-server`, vLLM, Ollama, ...). Plain HTTP only; put a TLS-terminating
//! proxy in front for remote servers.

use super::Chat;

/// `POST {base_url}/chat/completions` with a system and a user message.
#[derive(Debug, Clone)]
pub struct OpenAiChat {
    /// e.g. `http://127.0.0.1:8094/v1`
    pub base_url: String,
    /// Model name sent in the request (llama-server ignores it).
    pub model: String,
    /// Sampling temperature (0 = greedy).
    pub temperature: f64,
    /// Reply length cap.
    pub max_tokens: u32,
    /// Request timeout in seconds.
    pub timeout_s: u64,
}

impl OpenAiChat {
    /// Greedy decoding against `base_url`.
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            model: model.into(),
            temperature: 0.0,
            max_tokens: 256,
            timeout_s: 600,
        }
    }
}

impl Chat for OpenAiChat {
    fn complete(&self, system: &str, user: &str) -> Result<String, String> {
        let body = serde_json::json!({
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        });
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let resp: serde_json::Value = ureq::post(&url)
            .timeout(std::time::Duration::from_secs(self.timeout_s))
            .send_json(body)
            .map_err(|e| e.to_string())?
            .into_json()
            .map_err(|e| e.to_string())?;
        resp["choices"][0]["message"]["content"]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| format!("no message content in reply: {resp}"))
    }
}
