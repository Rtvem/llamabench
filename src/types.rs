//! Types stricts, énumérations, validations numériques et sérialisation JSON de llamabench.

use crate::json::JsonValue;
use std::collections::BTreeMap;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendType {
    LlamaServer,
    LlamaCli,
    Mock,
}

impl BackendType {
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendType::LlamaServer => "llama_server",
            BackendType::LlamaCli => "llama_cli",
            BackendType::Mock => "mock",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "llama_server" => Ok(BackendType::LlamaServer),
            "llama_cli" => Ok(BackendType::LlamaCli),
            "mock" => Ok(BackendType::Mock),
            _ => Err(format!(
                "Backend inconnu {s:?} (valides: llama_server, llama_cli, mock)"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RunStatus {
    Pending,
    Running,
    Completed,
    Interrupted,
    Failed,
}

impl RunStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            RunStatus::Pending => "pending",
            RunStatus::Running => "running",
            RunStatus::Completed => "completed",
            RunStatus::Interrupted => "interrupted",
            RunStatus::Failed => "failed",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "pending" => RunStatus::Pending,
            "running" => RunStatus::Running,
            "completed" => RunStatus::Completed,
            "interrupted" => RunStatus::Interrupted,
            _ => RunStatus::Failed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ItemStatus {
    Completed,
    Error,
    Timeout,
    Truncated,
    Skipped,
}

impl ItemStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            ItemStatus::Completed => "completed",
            ItemStatus::Error => "error",
            ItemStatus::Timeout => "timeout",
            ItemStatus::Truncated => "truncated",
            ItemStatus::Skipped => "skipped",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorCategory {
    None,
    StartupFailed,
    ServerCrash,
    Timeout,
    StreamTruncated,
    MalformedResponse,
    HttpError,
    ConnectionError,
    BadLogprobs,
    Cancelled,
    Internal,
}

impl ErrorCategory {
    pub fn as_str(&self) -> &'static str {
        match self {
            ErrorCategory::None => "none",
            ErrorCategory::StartupFailed => "startup_failed",
            ErrorCategory::ServerCrash => "server_crash",
            ErrorCategory::Timeout => "timeout",
            ErrorCategory::StreamTruncated => "stream_truncated",
            ErrorCategory::MalformedResponse => "malformed_response",
            ErrorCategory::HttpError => "http_error",
            ErrorCategory::ConnectionError => "connection_error",
            ErrorCategory::BadLogprobs => "bad_logprobs",
            ErrorCategory::Cancelled => "cancelled",
            ErrorCategory::Internal => "internal",
        }
    }
}

impl fmt::Display for ErrorCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub fn json_opt_f64(val: Option<f64>) -> JsonValue {
    match val {
        Some(v) if v.is_finite() => JsonValue::Float(v),
        _ => JsonValue::Null,
    }
}

pub fn json_opt_str(val: Option<&str>) -> JsonValue {
    match val {
        Some(s) => JsonValue::Str(s.to_string()),
        None => JsonValue::Null,
    }
}

pub fn json_opt_i64(val: Option<i64>) -> JsonValue {
    match val {
        Some(i) => JsonValue::Int(i),
        None => JsonValue::Null,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: Option<i64>,
    pub seed: u64,
    pub max_tokens: u64,
    pub stop: Vec<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            seed: 42,
            max_tokens: 512,
            stop: Vec::new(),
        }
    }
}

impl SamplingParams {
    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_finite() || self.temperature < 0.0 || self.temperature > 10.0 {
            return Err(format!(
                "temperature doit être dans [0, 10], reçu {}",
                self.temperature
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(format!("top_p doit être dans (0, 1], reçu {}", self.top_p));
        }
        if let Some(k) = self.top_k {
            if !(0..=100_000).contains(&k) {
                return Err(format!("top_k hors bornes: {k}"));
            }
        }
        if self.max_tokens == 0 || self.max_tokens > 1_048_576 {
            return Err(format!("max_tokens hors bornes: {}", self.max_tokens));
        }
        Ok(())
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("temperature".into(), JsonValue::Float(self.temperature));
        m.insert("top_p".into(), JsonValue::Float(self.top_p));
        m.insert("top_k".into(), json_opt_i64(self.top_k));
        m.insert("seed".into(), JsonValue::Int(self.seed as i64));
        m.insert("max_tokens".into(), JsonValue::Int(self.max_tokens as i64));
        m.insert(
            "stop".into(),
            JsonValue::Array(
                self.stop
                    .iter()
                    .map(|s| JsonValue::Str(s.clone()))
                    .collect(),
            ),
        );
        JsonValue::Object(m)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapter {
    pub path: String,
    pub scale: f64,
}

impl LoraAdapter {
    pub fn validate(&self) -> Result<(), String> {
        if self.path.trim().is_empty()
            || self.path.contains('\0')
            || self.path.contains('\n')
            || self.path.contains('\r')
        {
            return Err(format!("Chemin LoRA invalide: {:?}", self.path));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 || self.scale > 10.0 {
            return Err(format!(
                "lora.scale doit être dans (0, 10], reçu {}",
                self.scale
            ));
        }
        Ok(())
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("path".into(), JsonValue::Str(self.path.clone()));
        m.insert("scale".into(), JsonValue::Float(self.scale));
        JsonValue::Object(m)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeConfig {
    pub host: String,
    pub port: Option<u16>,
    pub ctx_size: u32,
    pub n_gpu_layers: i32,
    pub threads: Option<u32>,
    pub startup_timeout_s: f64,
    pub request_timeout_s: f64,
    pub stream_idle_timeout_s: f64,
    pub shutdown_timeout_s: f64,
    pub warmup_requests: u32,
    pub max_retries: u32,
    pub max_server_restarts: u32,
    pub health_poll_interval_s: f64,
    pub max_response_bytes: usize,
    pub perplexity_stride: usize,
    pub perplexity_window: usize,
    pub code_timeout_s: f64,
    pub code_memory_limit_mb: u32,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: None,
            ctx_size: 4096,
            n_gpu_layers: 0,
            threads: None,
            startup_timeout_s: 30.0,
            request_timeout_s: 30.0,
            stream_idle_timeout_s: 10.0,
            shutdown_timeout_s: 5.0,
            warmup_requests: 1,
            max_retries: 2,
            max_server_restarts: 1,
            health_poll_interval_s: 0.05,
            max_response_bytes: 16 * 1024 * 1024,
            perplexity_stride: 128,
            perplexity_window: 512,
            code_timeout_s: 3.0,
            code_memory_limit_mb: 512,
        }
    }
}

impl RuntimeConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.host.is_empty()
            || self.host.contains('\0')
            || self.host.chars().any(char::is_whitespace)
        {
            return Err(format!("host invalide: {:?}", self.host));
        }
        if let Some(p) = self.port {
            if p == 0 {
                return Err("port doit être >= 1".into());
            }
        }
        if !(64..=1_048_576).contains(&self.ctx_size) {
            return Err(format!("ctx_size hors bornes: {}", self.ctx_size));
        }
        if !(-1..=1000).contains(&self.n_gpu_layers) {
            return Err(format!("n_gpu_layers hors bornes: {}", self.n_gpu_layers));
        }
        if let Some(t) = self.threads {
            if !(1..=1024).contains(&t) {
                return Err(format!("threads hors bornes: {t}"));
            }
        }
        for (name, v) in [
            ("startup_timeout_s", self.startup_timeout_s),
            ("request_timeout_s", self.request_timeout_s),
            ("stream_idle_timeout_s", self.stream_idle_timeout_s),
            ("shutdown_timeout_s", self.shutdown_timeout_s),
            ("health_poll_interval_s", self.health_poll_interval_s),
            ("code_timeout_s", self.code_timeout_s),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{name} doit être > 0 et fini, reçu {v}"));
            }
        }
        if self.warmup_requests > 20 || self.max_retries > 20 || self.max_server_restarts > 10 {
            return Err("warmup_requests/max_retries/max_server_restarts hors bornes".into());
        }
        if !(1024..=256 * 1024 * 1024).contains(&self.max_response_bytes) {
            return Err("max_response_bytes hors bornes".into());
        }
        if self.perplexity_stride == 0
            || self.perplexity_window < 2
            || self.perplexity_stride > self.perplexity_window
        {
            return Err("perplexity_stride doit être dans [1, perplexity_window]".into());
        }
        if !(64..=16384).contains(&self.code_memory_limit_mb) {
            return Err("code_memory_limit_mb hors bornes".into());
        }
        Ok(())
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("host".into(), JsonValue::Str(self.host.clone()));
        m.insert("port".into(), json_opt_i64(self.port.map(i64::from)));
        m.insert("ctx_size".into(), JsonValue::Int(self.ctx_size as i64));
        m.insert(
            "n_gpu_layers".into(),
            JsonValue::Int(self.n_gpu_layers as i64),
        );
        m.insert("threads".into(), json_opt_i64(self.threads.map(i64::from)));
        m.insert(
            "startup_timeout_s".into(),
            JsonValue::Float(self.startup_timeout_s),
        );
        m.insert(
            "request_timeout_s".into(),
            JsonValue::Float(self.request_timeout_s),
        );
        m.insert(
            "stream_idle_timeout_s".into(),
            JsonValue::Float(self.stream_idle_timeout_s),
        );
        m.insert(
            "shutdown_timeout_s".into(),
            JsonValue::Float(self.shutdown_timeout_s),
        );
        m.insert(
            "warmup_requests".into(),
            JsonValue::Int(self.warmup_requests as i64),
        );
        m.insert(
            "max_retries".into(),
            JsonValue::Int(self.max_retries as i64),
        );
        m.insert(
            "max_server_restarts".into(),
            JsonValue::Int(self.max_server_restarts as i64),
        );
        m.insert(
            "health_poll_interval_s".into(),
            JsonValue::Float(self.health_poll_interval_s),
        );
        m.insert(
            "max_response_bytes".into(),
            JsonValue::Int(self.max_response_bytes as i64),
        );
        m.insert(
            "perplexity_stride".into(),
            JsonValue::Int(self.perplexity_stride as i64),
        );
        m.insert(
            "perplexity_window".into(),
            JsonValue::Int(self.perplexity_window as i64),
        );
        m.insert(
            "code_timeout_s".into(),
            JsonValue::Float(self.code_timeout_s),
        );
        m.insert(
            "code_memory_limit_mb".into(),
            JsonValue::Int(self.code_memory_limit_mb as i64),
        );
        JsonValue::Object(m)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub id: String,
    pub model_path: String,
    pub backend: BackendType,
    pub binary_path: Option<String>,
    pub quantization: String,
    pub loras: Vec<LoraAdapter>,
    pub llama_flags: Vec<String>,
    pub mock_profile: String,
    pub mock_args: Vec<String>,
    pub sampling: SamplingParams,
    pub runtime: RuntimeConfig,
    pub metadata: BTreeMap<String, String>,
}

impl ModelConfig {
    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("id".into(), JsonValue::Str(self.id.clone()));
        m.insert("model_path".into(), JsonValue::Str(self.model_path.clone()));
        m.insert(
            "backend".into(),
            JsonValue::Str(self.backend.as_str().into()),
        );
        m.insert(
            "binary_path".into(),
            json_opt_str(self.binary_path.as_deref()),
        );
        m.insert(
            "quantization".into(),
            JsonValue::Str(self.quantization.clone()),
        );
        m.insert(
            "loras".into(),
            JsonValue::Array(self.loras.iter().map(LoraAdapter::to_json).collect()),
        );
        m.insert(
            "llama_flags".into(),
            JsonValue::Array(
                self.llama_flags
                    .iter()
                    .map(|s| JsonValue::Str(s.clone()))
                    .collect(),
            ),
        );
        m.insert(
            "mock_profile".into(),
            JsonValue::Str(self.mock_profile.clone()),
        );
        m.insert(
            "mock_args".into(),
            JsonValue::Array(
                self.mock_args
                    .iter()
                    .map(|s| JsonValue::Str(s.clone()))
                    .collect(),
            ),
        );
        m.insert("sampling".into(), self.sampling.to_json());
        m.insert("runtime".into(), self.runtime.to_json());
        let mut meta = BTreeMap::new();
        for (k, v) in &self.metadata {
            meta.insert(k.clone(), JsonValue::Str(v.clone()));
        }
        m.insert("metadata".into(), JsonValue::Object(meta));
        JsonValue::Object(m)
    }

    pub fn mock_default(id: impl Into<String>, profile: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            model_path: "mock://model.gguf".to_string(),
            backend: BackendType::Mock,
            binary_path: None,
            quantization: "MOCK".to_string(),
            loras: Vec::new(),
            llama_flags: Vec::new(),
            mock_profile: profile.into(),
            mock_args: Vec::new(),
            sampling: SamplingParams::default(),
            runtime: RuntimeConfig::default(),
            metadata: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaskSelection {
    pub name: String,
    pub dataset_path: Option<String>,
    pub max_items: Option<usize>,
    pub strict_format: bool,
}

impl TaskSelection {
    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert(
            "dataset_path".into(),
            json_opt_str(self.dataset_path.as_deref()),
        );
        m.insert(
            "max_items".into(),
            json_opt_i64(self.max_items.map(|x| x as i64)),
        );
        m.insert("strict_format".into(), JsonValue::Bool(self.strict_format));
        JsonValue::Object(m)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkManifest {
    pub name: String,
    pub models: Vec<ModelConfig>,
    pub tasks: Vec<TaskSelection>,
    pub db_path: String,
    pub report_path: String,
    pub config_fingerprint: String,
    pub source_path: Option<String>,
}

impl BenchmarkManifest {
    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        m.insert(
            "models".into(),
            JsonValue::Array(self.models.iter().map(ModelConfig::to_json).collect()),
        );
        m.insert(
            "tasks".into(),
            JsonValue::Array(self.tasks.iter().map(TaskSelection::to_json).collect()),
        );
        m.insert("db_path".into(), JsonValue::Str(self.db_path.clone()));
        m.insert(
            "report_path".into(),
            JsonValue::Str(self.report_path.clone()),
        );
        m.insert(
            "config_fingerprint".into(),
            JsonValue::Str(self.config_fingerprint.clone()),
        );
        JsonValue::Object(m)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TimingMetrics {
    pub ttft_ms: Option<f64>,
    pub total_ms: Option<f64>,
    pub prompt_eval_ms: Option<f64>,
    pub generation_ms: Option<f64>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub prompt_tok_s: Option<f64>,
    pub gen_tok_s: Option<f64>,
    pub inter_token_latencies_ms: Vec<f64>,
    pub rdtscp_cycles: Option<u64>,
    pub timing_source: String,
}

impl Default for TimingMetrics {
    fn default() -> Self {
        Self {
            ttft_ms: None,
            total_ms: None,
            prompt_eval_ms: None,
            generation_ms: None,
            prompt_tokens: 0,
            completion_tokens: 0,
            prompt_tok_s: None,
            gen_tok_s: None,
            inter_token_latencies_ms: Vec::new(),
            rdtscp_cycles: None,
            timing_source: "client_monotonic_asm".to_string(),
        }
    }
}

impl TimingMetrics {
    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("ttft_ms".into(), json_opt_f64(self.ttft_ms));
        m.insert("total_ms".into(), json_opt_f64(self.total_ms));
        m.insert("prompt_eval_ms".into(), json_opt_f64(self.prompt_eval_ms));
        m.insert("generation_ms".into(), json_opt_f64(self.generation_ms));
        m.insert(
            "prompt_tokens".into(),
            JsonValue::Int(self.prompt_tokens as i64),
        );
        m.insert(
            "completion_tokens".into(),
            JsonValue::Int(self.completion_tokens as i64),
        );
        m.insert("prompt_tok_s".into(), json_opt_f64(self.prompt_tok_s));
        m.insert("gen_tok_s".into(), json_opt_f64(self.gen_tok_s));
        m.insert(
            "inter_token_latencies_ms".into(),
            JsonValue::Array(
                self.inter_token_latencies_ms
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .map(JsonValue::Float)
                    .collect(),
            ),
        );
        m.insert(
            "rdtscp_cycles".into(),
            json_opt_i64(self.rdtscp_cycles.map(|c| c as i64)),
        );
        m.insert(
            "timing_source".into(),
            JsonValue::Str(self.timing_source.clone()),
        );
        JsonValue::Object(m)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResourceSnapshot {
    pub peak_ram_mb: Option<f64>,
    pub peak_vram_mb: Option<f64>,
    pub ram_source: String,
    pub vram_source: String,
    pub samples: u64,
}

impl Default for ResourceSnapshot {
    fn default() -> Self {
        Self {
            peak_ram_mb: None,
            peak_vram_mb: None,
            ram_source: "unavailable".to_string(),
            vram_source: "unavailable".to_string(),
            samples: 0,
        }
    }
}

impl ResourceSnapshot {
    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("peak_ram_mb".into(), json_opt_f64(self.peak_ram_mb));
        m.insert("peak_vram_mb".into(), json_opt_f64(self.peak_vram_mb));
        m.insert("ram_source".into(), JsonValue::Str(self.ram_source.clone()));
        m.insert(
            "vram_source".into(),
            JsonValue::Str(self.vram_source.clone()),
        );
        m.insert("samples".into(), JsonValue::Int(self.samples as i64));
        JsonValue::Object(m)
    }
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub text: String,
    pub timings: TimingMetrics,
    pub finish_reason: String,
    pub status: ItemStatus,
    pub error_category: ErrorCategory,
    pub error_message: String,
    pub token_logprobs: Vec<Option<f64>>,
    pub tokens: Vec<String>,
    pub truncated: bool,
    pub http_status: u16,
}

#[derive(Debug, Clone)]
pub struct TaskItem {
    pub item_id: String,
    pub task_name: String,
    pub prompt: String,
    pub expected: JsonValue,
    pub metadata: BTreeMap<String, JsonValue>,
}

#[derive(Debug, Clone)]
pub struct EvaluationResult {
    pub item_id: String,
    pub task_name: String,
    pub prompt: String,
    pub expected: String,
    pub output: String,
    pub passed: bool,
    pub score: f64,
    pub status: ItemStatus,
    pub error_category: ErrorCategory,
    pub error_message: String,
    pub timings: TimingMetrics,
    pub diagnostics: BTreeMap<String, JsonValue>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DistributionStats {
    pub count: usize,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub p10: Option<f64>,
    pub p25: Option<f64>,
    pub p50: Option<f64>,
    pub p75: Option<f64>,
    pub p90: Option<f64>,
    pub p95: Option<f64>,
    pub p99: Option<f64>,
}

impl DistributionStats {
    pub fn empty() -> Self {
        Self {
            count: 0,
            mean: None,
            std: None,
            min: None,
            max: None,
            p10: None,
            p25: None,
            p50: None,
            p75: None,
            p90: None,
            p95: None,
            p99: None,
        }
    }

    pub fn to_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("count".into(), JsonValue::Int(self.count as i64));
        m.insert("mean".into(), json_opt_f64(self.mean));
        m.insert("std".into(), json_opt_f64(self.std));
        m.insert("min".into(), json_opt_f64(self.min));
        m.insert("max".into(), json_opt_f64(self.max));
        m.insert("p10".into(), json_opt_f64(self.p10));
        m.insert("p25".into(), json_opt_f64(self.p25));
        m.insert("p50".into(), json_opt_f64(self.p50));
        m.insert("p75".into(), json_opt_f64(self.p75));
        m.insert("p90".into(), json_opt_f64(self.p90));
        m.insert("p95".into(), json_opt_f64(self.p95));
        m.insert("p99".into(), json_opt_f64(self.p99));
        JsonValue::Object(m)
    }
}

pub trait InferenceRunner {
    fn chat_complete(
        &mut self,
        prompt: &str,
        system_prompt: Option<&str>,
        sampling: Option<&SamplingParams>,
        stream: bool,
        item_id: Option<&str>,
        task_name: Option<&str>,
    ) -> CompletionResponse;

    fn completion_logprobs(
        &mut self,
        prompt: &str,
        item_id: Option<&str>,
        use_native_endpoint: bool,
    ) -> CompletionResponse;
}
