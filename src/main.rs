use anyhow::Result;
use base64::Engine;
use clap::Parser;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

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
}

#[derive(Debug)]
struct BenchmarkResult {
    model: String,
    prompt: String,
    time_to_first_token_ms: f64,
    total_time_ms: f64,
    tokens_per_second: f64,
    throughput_tokens_per_second: f64,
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
    let models = match config.models {
        Some(models) => models,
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

    // Run actual benchmarks
    println!("Running benchmarks...");
    let mut all_results = Vec::new();

    for model in &selected_models {
        println!("Testing model: {}", model);
        for prompt in &prompts {
            println!("  Testing prompt: {}", prompt.name);
            // Run warmup rounds
            println!("    Running {} warmup rounds...", config.warmup_rounds);
            for _ in 0..config.warmup_rounds {
                run_benchmark_warmup(&client, &base_url, model, prompt).await?;
            }
            println!("    Warmup completed");

            let mut prompt_results = Vec::new();
            for iteration in 0..config.iterations {
                println!("    Iteration {}/{}", iteration + 1, config.iterations);
                let result = run_benchmark(&client, &base_url, model, prompt).await?;
                prompt_results.push(result);
            }

            // Calculate average metrics for this prompt
            let avg_result = calculate_average_metrics(prompt_results);
            all_results.push(avg_result);
        }
    }

    // Display results
    display_results(&all_results);

    Ok(())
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

async fn run_benchmark_warmup(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    prompt: &Prompt,
) -> Result<()> {
    // Simple warmup - just send the request without detailed timing
    let _ = send_request(client, base_url, model, &prompt.content).await?;
    Ok(())
}

async fn run_benchmark(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    prompt: &Prompt,
) -> Result<BenchmarkResult> {
    let (time_to_first_token_ms, total_time_ms, tokens_generated) =
        send_request_with_timing(client, base_url, model, &prompt.content).await?;

    let tokens_per_second = (tokens_generated as f64 / total_time_ms) * 1000.0;
    let throughput_tokens_per_second = (tokens_generated as f64 / total_time_ms) * 1000.0;

    Ok(BenchmarkResult {
        model: model.to_string(),
        prompt: prompt.name.clone(),
        time_to_first_token_ms,
        total_time_ms,
        tokens_per_second,
        throughput_tokens_per_second,
    })
}

async fn send_request(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    content: &str,
) -> Result<String> {
    let request = ChatRequest {
        model: model.to_string(),
        messages: vec![Message {
            role: "user".to_string(),
            content: content.to_string(),
        }],
        temperature: Some(0.0), // For deterministic results
        max_tokens: Some(100),  // Limit response size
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
    Ok(chat_response.choices[0].message.content.clone())
}

async fn send_request_with_timing(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    content: &str,
) -> Result<(f64, f64, usize)> {
    let start_time = std::time::Instant::now();
    let time_to_first_token = std::time::Instant::now();

    // This is a simplified version - in a real implementation, we'd use streaming
    // to measure time to first token accurately
    let response = send_request(client, base_url, model, content).await?;

    let total_time = start_time.elapsed().as_millis() as f64;
    let time_to_first_token_ms = time_to_first_token.elapsed().as_millis() as f64;
    let tokens_received = response.split_whitespace().count();

    Ok((time_to_first_token_ms, total_time, tokens_received))
}

fn calculate_average_metrics(results: Vec<BenchmarkResult>) -> BenchmarkResult {
    if results.is_empty() {
        panic!("Cannot calculate average of empty results");
    }

    let avg_time_to_first = results
        .iter()
        .map(|r| r.time_to_first_token_ms)
        .sum::<f64>()
        / results.len() as f64;
    let avg_total_time =
        results.iter().map(|r| r.total_time_ms).sum::<f64>() / results.len() as f64;
    let avg_tokens_per_sec =
        results.iter().map(|r| r.tokens_per_second).sum::<f64>() / results.len() as f64;
    let avg_throughput = results
        .iter()
        .map(|r| r.throughput_tokens_per_second)
        .sum::<f64>()
        / results.len() as f64;

    BenchmarkResult {
        model: results[0].model.clone(),
        prompt: results[0].prompt.clone(),
        time_to_first_token_ms: avg_time_to_first,
        total_time_ms: avg_total_time,
        tokens_per_second: avg_tokens_per_sec,
        throughput_tokens_per_second: avg_throughput,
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
        println!("Total time: {:.2} ms", result.total_time_ms);
        println!("Tokens per second: {:.2}", result.tokens_per_second);
        println!(
            "Throughput: {:.2} tokens/sec",
            result.throughput_tokens_per_second
        );
    }

    // Generate and display throughput graph using kitty image protocol
    if let Err(e) = display_throughput_graph(results) {
        eprintln!("Warning: Could not display throughput graph: {}", e);
    }
}

fn display_throughput_graph(results: &[BenchmarkResult]) -> Result<()> {
    if results.is_empty() {
        return Ok(());
    }

    // Find max throughput for scaling
    let max_throughput = results
        .iter()
        .map(|r| r.throughput_tokens_per_second)
        .fold(0.0, f64::max);

    let width = 60;
    let height = 20;

    // Create ASCII art graph
    let mut graph = vec![vec![' '; width]; height];

    // Plot data points
    for (i, result) in results.iter().enumerate() {
        if i >= width {
            break;
        }

        let normalized = result.throughput_tokens_per_second / max_throughput;
        let y_pos = ((1.0 - normalized) * (height - 1) as f64).round() as usize;

        if y_pos < height {
            graph[y_pos][i] = '█';
        }
    }

    // Convert to string and encode for kitty protocol
    let graph_str = graph
        .iter()
        .map(|row| row.iter().collect::<String>())
        .collect::<Vec<_>>()
        .join("\n");

    let base64_graph = base64::engine::general_purpose::STANDARD.encode(graph_str.as_bytes());

    // Display using kitty protocol
    println!("\n[ASCII Graph: Throughput Comparison]");
    println!("\x1b_Gf=100,a=T,t=ASCII;{}\x1b\\", base64_graph);

    Ok(())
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
