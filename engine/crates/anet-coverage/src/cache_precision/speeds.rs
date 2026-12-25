//! What eight-bit cells cost in speed (specs/0173, KVC-16): reading a
//! prompt and writing an answer after it, at both precisions, with a chart.

use super::answers::start_engine;
use crate::CoverageError;
use crate::speed::{
    CONTEXT_MARGIN, DECODED_TOKENS, PLAIN_INSTRUCTION, RUNS_PER_FIGURE, Summary, prompt_of_depth,
    site_error, summary, timed_run,
};
use anet_explain::llm::Model;
use anet_explain::memory::precision::CachePrecision;
use anet_explain::template_clock::RenderingTime;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::sync::Arc;

const DEPTHS: [u32; 2] = [8_192, 32_768];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct SpeedFigure {
    precision: CachePrecision,
    prompt_tokens: u32,
    depth: u32,
    read_tokens_per_second: Summary,
    written_tokens_per_second: Summary,
}

pub(super) fn measure(
    model: &Arc<Model>,
    time: RenderingTime,
) -> Result<Vec<SpeedFigure>, CoverageError> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|error| site_error("runtime", error))?;
    let mut figures = Vec::new();
    for depth in DEPTHS {
        for precision in [CachePrecision::Full, CachePrecision::EightBit] {
            let cells = depth + 2 * CONTEXT_MARGIN + DECODED_TOKENS;
            let engine = start_engine(model, cells, DECODED_TOKENS, precision, time)?;
            let timings = runtime.block_on(async {
                let prompt = prompt_of_depth(&engine, depth, PLAIN_INSTRUCTION).await?;
                let mut timings = Vec::with_capacity(RUNS_PER_FIGURE);
                for _ in 0..RUNS_PER_FIGURE {
                    timings.push(timed_run(&engine, prompt.clone(), None).await?);
                }
                Ok::<_, CoverageError>(timings)
            })?;
            let of = |rates: Vec<f64>| {
                (rates.len() == RUNS_PER_FIGURE)
                    .then(|| summary(&rates))
                    .flatten()
                    .ok_or_else(|| site_error("speed", "an answer ended too early to be timed"))
            };
            let prompt_tokens = timings
                .first()
                .ok_or_else(|| site_error("speed", "no run was timed"))?
                .prompt_tokens;
            figures.push(SpeedFigure {
                precision,
                prompt_tokens,
                depth,
                read_tokens_per_second: of(timings
                    .iter()
                    .map(|timing| timing.prompt_tokens_per_second)
                    .collect())?,
                written_tokens_per_second: of(timings
                    .iter()
                    .filter_map(|timing| timing.decode_tokens_per_second)
                    .collect())?,
            });
            eprintln!(
                "anet-coverage: speed at {depth} tokens, {} precision, is done",
                precision.as_str()
            );
        }
    }
    Ok(figures)
}

const WIDTH: f64 = 760.0;
const PANEL_TOP: f64 = 84.0;
const ROW: f64 = 30.0;
const PANEL_HEIGHT: f64 = 40.0 + 4.0 * ROW + 24.0;
const BAR_LEFT: f64 = 210.0;
const LONGEST_BAR: f64 = 420.0;

/// One panel for reading and one for writing, a bar for each precision and
/// depth from nought, with the lowest and highest run as a thin line.
pub(super) fn chart(model: &str, machine: &str, figures: &[SpeedFigure]) -> String {
    let height = PANEL_TOP + 2.0 * PANEL_HEIGHT;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {WIDTH} {height}\" font-family=\"system-ui, sans-serif\" fill=\"#1f1e1d\">\
<rect width=\"{WIDTH}\" height=\"{height}\" fill=\"#faf9f5\"/>\
<text x=\"24\" y=\"34\" font-size=\"18\" font-weight=\"600\">Cache in full precision and in eight bits</text>\
<text x=\"24\" y=\"56\" font-size=\"13\" fill=\"#6b6a66\">{} on {}. Tokens per second, median of {RUNS_PER_FIGURE} runs, more is better.</text>",
        escaped(model),
        escaped(machine)
    );
    type Rate = fn(&SpeedFigure) -> Summary;
    let panels: [(&str, Rate); 2] = [
        ("Reading the prompt", |figure| figure.read_tokens_per_second),
        ("Writing the answer", |figure| {
            figure.written_tokens_per_second
        }),
    ];
    for (number, (title, rate)) in panels.into_iter().enumerate() {
        let top = PANEL_TOP + number as f64 * PANEL_HEIGHT;
        let most = figures
            .iter()
            .map(|figure| rate(figure).highest)
            .fold(f64::MIN_POSITIVE, f64::max);
        let _ = write!(
            svg,
            "<text x=\"24\" y=\"{}\" font-size=\"14\" font-weight=\"600\">{title}</text>",
            top + 20.0
        );
        for (row, figure) in figures.iter().enumerate() {
            let y = top + 34.0 + row as f64 * ROW;
            let rate = rate(figure);
            let at = |value: f64| BAR_LEFT + LONGEST_BAR * value / most;
            let (colour, precision) = match figure.precision {
                CachePrecision::Full => ("#2a5caa", "full"),
                CachePrecision::EightBit => ("#7aa0cf", "eight bits"),
            };
            let _ = write!(
                svg,
                "<text x=\"{}\" y=\"{}\" font-size=\"13\" text-anchor=\"end\">{} tokens, {precision}</text>\
<rect x=\"{BAR_LEFT}\" y=\"{y}\" width=\"{:.1}\" height=\"20\" fill=\"{colour}\"/>\
<line x1=\"{:.1}\" x2=\"{:.1}\" y1=\"{}\" y2=\"{}\" stroke=\"#1f1e1d\"/>\
<text x=\"{:.1}\" y=\"{}\" font-size=\"13\">{:.1}</text>",
                BAR_LEFT - 10.0,
                y + 15.0,
                figure.depth,
                at(rate.median) - BAR_LEFT,
                at(rate.lowest),
                at(rate.highest),
                y + 10.0,
                y + 10.0,
                at(rate.highest) + 8.0,
                y + 15.0,
                rate.median
            );
        }
    }
    svg.push_str("</svg>\n");
    svg
}

fn escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_bar_belongs_to_the_fastest_run() {
        let of = |median| Summary {
            median,
            lowest: median,
            highest: median,
            runs: RUNS_PER_FIGURE,
        };
        let figures = [
            (CachePrecision::Full, 200.0),
            (CachePrecision::EightBit, 100.0),
        ]
        .map(|(precision, rate)| SpeedFigure {
            precision,
            prompt_tokens: 8_200,
            depth: 8_192,
            read_tokens_per_second: of(rate),
            written_tokens_per_second: of(rate),
        });
        let svg = chart("a & b", "machine", &figures);
        assert!(svg.contains("a &amp; b"));
        assert_eq!(svg.matches("width=\"420.0\"").count(), 2);
        assert_eq!(svg.matches("width=\"210.0\"").count(), 2);
    }
}
