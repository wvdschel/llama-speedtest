use anyhow::Result;
use clap::Parser;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

const WARMUP_PROMPT: &str = "How many R's are in the word Strawberry?";

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Cli {
    #[arg(short, long, help = "Path to configuration file")]
    config: PathBuf,
}

#[derive(Debug, Serialize, Deserialize)]
struct Config {
    openai_base_url: String,
    auth_token: String,
    models: Option<Vec<String>>,
    prompt_directory: PathBuf,
    warmup_rounds: usize,
    iterations: usize,
    retries: Option<usize>,
    retry_delay: Option<u64>,
    cooldown_delay: Option<u64>,
    max_tokens: Option<u32>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct BenchmarkResult {
    model: String,
    prompt: String,
    token_count: usize,
    time_to_first_token_ms: f64,
    total_time_ms: f64,
    avg_tokens_per_second: f64,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    println!("Llama Speed Test - Benchmarking OpenAI-compatible models");
    println!("Config file: {:?}", cli.config);

    // Load configuration
    let config = load_config(&cli.config)?;
    println!("Configuration loaded successfully");

    // Create OpenAI client
    let (client, base_url) = create_openai_client(&config.openai_base_url, &config.auth_token)?;

    // Get available models if not specified in config
    let models = match &config.models {
        Some(models) => models.clone(),
        None => {
            println!("No models specified in config, fetching available models...");
            list_models(&client, &base_url).await?
        }
    };

    if models.is_empty() {
        return Err(anyhow::anyhow!("No models available for testing"));
    }

    println!("Available models: {}", models.join(", "));

    // For now, use all models - in a real implementation, we'd let the user select
    let selected_models = models;

    // Load prompts
    let prompts = load_prompts(&config.prompt_directory)?;
    println!("Loaded {} prompts", prompts.len());

    // Load config values
    let retries = config.retries.unwrap_or(1);
    let retry_delay = config.retry_delay.unwrap_or(1);
    let cooldown_delay = config.cooldown_delay.unwrap_or(10);

    let warmup = &Prompt {
        name: String::from("warmup"),
        content: String::from(WARMUP_PROMPT),
    };

    // Run actual benchmarks
    println!("Running benchmarks...");
    let mut all_results = Vec::new();

    for model in &selected_models {
        println!("Testing model: {}", model);
        let mut model_results = Vec::new();

        // Run warmup rounds
        println!("  Running {} warmup rounds...", config.warmup_rounds);
        for _ in 0..config.warmup_rounds {
            let result = run_benchmark_with_retry(
                &client,
                &config.openai_base_url,
                model,
                warmup,
                retries,
                retry_delay,
                config.max_tokens.unwrap_or(4000),
            )
            .await?;
            println!(
                "    Warmup duration: {:0.2}s",
                result.total_time_ms / 1000.0
            );
        }
        println!("  Warmup completed");

        for iteration in 0..config.iterations {
            println!("  Iteration {}/{}", iteration + 1, config.iterations);
            for prompt in &prompts {
                match run_prompt(model, prompt, &config).await {
                    Ok(result) => {
                        // TODO write result to file
                        model_results.push(result)
                    }
                    Err(_) => {
                        println!(
                            "Failed to run {}, it will not be included in results",
                            model
                        );
                        break;
                    }
                }
                tokio::time::sleep(tokio::time::Duration::from_secs(cooldown_delay)).await;
            }
        }

        let avg_result = calculate_aggregate_metrics(model_results, Some("all"));
        display_results(&vec![avg_result.clone()]);

        all_results.push(avg_result)
    }

    display_results(&all_results);

    Ok(())
}

async fn run_prompt(model: &str, prompt: &Prompt, config: &Config) -> Result<BenchmarkResult> {
    print!("      Prompt: {}", prompt.name);

    // Create OpenAI client
    let (client, _base_url) = create_openai_client(&config.openai_base_url, &config.auth_token)?;

    // Override config with CLI arguments if provided
    let retries = config.retries.unwrap_or(1);
    let retry_delay = config.retry_delay.unwrap_or(1);

    let result = run_benchmark_with_retry(
        &client,
        &config.openai_base_url,
        model,
        prompt,
        retries,
        retry_delay,
        config.max_tokens.unwrap_or(4000),
    )
    .await?;

    println!(
        " - {} tokens in {:0.2}s - {:0.2} tokens/s",
        result.token_count,
        result.total_time_ms / 1000.0,
        result.token_count as f64 / (result.total_time_ms as f64 / 1000.0)
    );
    Ok(result)
}

fn load_config(config_path: &PathBuf) -> Result<Config> {
    let content = std::fs::read_to_string(config_path)?;
    let config: Config = serde_json::from_str(&content)?;
    Ok(config)
}

fn create_openai_client(base_url: &str, auth_token: &str) -> Result<(reqwest::Client, String)> {
    let client = reqwest::Client::builder()
        .default_headers(reqwest::header::HeaderMap::from_iter(vec![(
            "Authorization".parse().unwrap(),
            format!("Bearer {}", auth_token).parse().unwrap(),
        )]))
        .build()?;
    Ok((client, base_url.to_string()))
}

async fn list_models(client: &reqwest::Client, base_url: &str) -> Result<Vec<String>> {
    let response = client.get(format!("{}/models", base_url)).send().await?;

    if !response.status().is_success() {
        return Err(anyhow::anyhow!(
            "Failed to list models: {}",
            response.status()
        ));
    }

    let models_response: ModelsResponse = response.json().await?;
    Ok(models_response
        .data
        .into_iter()
        .map(|model| model.id)
        .collect())
}

async fn run_benchmark_with_retry(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    prompt: &Prompt,
    max_retries: usize,
    retry_delay: u64,
    max_tokens: u32,
) -> Result<BenchmarkResult> {
    let mut attempts = 0;

    loop {
        match send_request_with_timing(client, base_url, model, &prompt.content, max_tokens).await {
            Ok((time_to_first_token_ms, total_time_ms, token_count)) => {
                let tokens_per_second = (token_count as f64 / total_time_ms) * 1000.0;

                return Ok(BenchmarkResult {
                    model: model.to_string(),
                    prompt: prompt.name.clone(),
                    token_count,
                    time_to_first_token_ms,
                    total_time_ms,
                    avg_tokens_per_second: tokens_per_second,
                });
            }
            Err(e) => {
                attempts += 1;
                if attempts > max_retries {
                    return Err(anyhow::anyhow!(
                        "Failed after {} retries: {}",
                        max_retries,
                        e
                    ));
                }
                println!(
                    "    Request failed (attempt {}/{}): {}. Retrying in {}s...",
                    attempts,
                    max_retries + 1,
                    e,
                    retry_delay
                );
                tokio::time::sleep(tokio::time::Duration::from_secs(retry_delay)).await;
            }
        }
    }
}

async fn send_request(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    content: &str,
    max_tokens: u32,
) -> Result<ChatResponse> {
    let request = ChatRequest {
        model: model.to_string(),
        messages: vec![Message {
            role: "user".to_string(),
            content: content.to_string(),
        }],
        temperature: Some(0.8),
        max_tokens: Some(max_tokens),
    };

    let response = client
        .post(format!("{}/chat/completions", base_url))
        .json(&request)
        .send()
        .await?;

    if !response.status().is_success() {
        return Err(anyhow::anyhow!("Request failed: {}", response.status()));
    }

    let chat_response: ChatResponse = response.json().await?;
    Ok(chat_response)
}

async fn send_request_with_timing(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    content: &str,
    max_tokens: u32,
) -> Result<(f64, f64, usize)> {
    let start_time = std::time::Instant::now();
    let time_to_first_token = std::time::Instant::now();

    // This is a simplified version - in a real implementation, we'd use streaming
    // to measure time to first token accurately
    let response = send_request(client, base_url, model, content, max_tokens).await?;

    let total_time = start_time.elapsed().as_millis() as f64;
    let time_to_first_token_ms = time_to_first_token.elapsed().as_millis() as f64;
    let tokens_received = response.usage.completion_tokens as usize;

    Ok((time_to_first_token_ms, total_time, tokens_received))
}

fn calculate_aggregate_metrics(
    results: Vec<BenchmarkResult>,
    prompt: Option<&str>,
) -> BenchmarkResult {
    if results.is_empty() {
        panic!("Cannot calculate average of empty results");
    }

    let avg_time_to_first = results
        .iter()
        .map(|r| r.time_to_first_token_ms)
        .sum::<f64>()
        / results.len() as f64;
    let total_time = results.iter().map(|r| r.total_time_ms).sum();
    let total_tokens = results.iter().map(|r| r.token_count).sum();
    let avg_tokens_per_sec = total_tokens as f64 / total_time * 1000f64;

    BenchmarkResult {
        model: results[0].model.clone(),
        prompt: String::from(prompt.unwrap_or(results[0].prompt.as_str())),
        time_to_first_token_ms: avg_time_to_first,
        token_count: total_tokens,
        total_time_ms: total_time,
        avg_tokens_per_second: avg_tokens_per_sec,
    }
}

fn display_results(results: &[BenchmarkResult]) {
    println!("\n=== BENCHMARK RESULTS ===");

    for result in results {
        println!("\nModel: {}", result.model);
        println!("Prompt: {}", result.prompt);
        println!(
            "Time to first token: {:.2} ms",
            result.time_to_first_token_ms
        );
        println!("Total output tokens: {:.2}", result.token_count);
        println!("Total time: {:.2}s", result.total_time_ms / 1000f64);
        println!("Tokens per second: {:.2}\n", result.avg_tokens_per_second);
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelsResponse {
    data: Vec<Model>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Model {
    id: String,
    #[serde(rename = "object")]
    object_type: String,
    created: u64,
    owned_by: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChatResponse {
    id: String,
    object: String,
    created: u64,
    model: String,
    choices: Vec<Choice>,
    usage: Usage,
}

#[derive(Debug, Serialize, Deserialize)]
struct Choice {
    index: u32,
    message: Message,
    finish_reason: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[derive(Debug)]
struct Prompt {
    name: String,
    content: String,
}

fn load_prompts(directory: &PathBuf) -> Result<Vec<Prompt>> {
    let mut prompts = Vec::new();

    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();

        if path.is_file() {
            let name = path.file_stem().unwrap().to_string_lossy().to_string();
            let content = std::fs::read_to_string(&path)?;

            // Try to parse as JSON first, if it fails, treat as plain text
            let prompt_content = if content.trim().starts_with('{') {
                let json: serde_json::Value = serde_json::from_str(&content)?;
                json.get("prompt")
                    .unwrap_or(&serde_json::Value::String(content.clone()))
                    .to_string()
            } else {
                content
            };

            prompts.push(Prompt {
                name,
                content: prompt_content,
            });
        }
    }

    if prompts.is_empty() {
        return Err(anyhow::anyhow!(
            "No prompt files found in directory: {}",
            directory.display()
        ));
    }

    Ok(prompts)
}
