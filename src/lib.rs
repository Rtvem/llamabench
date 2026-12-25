//! `llamabench` : orchestrateur CLI Rust pur (zéro crate externe) + assembleur x86_64.

pub mod cli;
pub mod config;
pub mod http_client;
pub mod json;
pub mod metrics;
pub mod mock_server;
pub mod orchestrator;
pub mod report;
pub mod report_charts;
pub mod runner;
pub mod sha256;
pub mod storage;
pub mod sys_asm;
pub mod tasks;
pub mod toml_lite;
pub mod types;
pub mod yaml;
