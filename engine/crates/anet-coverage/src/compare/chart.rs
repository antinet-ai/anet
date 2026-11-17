//! The comparison's chart (specs/0064, CMP-9): one panel for each
//! workload, its engines as horizontal bars from best to worst, each with
//! its logo, its name and its figure. Logos are read from a `logos` folder
//! beside the results and embedded, so the chart is one file.

use super::CompareError;
use super::record::{Better, Cell, EngineRecord};
use std::fmt::Write as _;
use std::path::Path;

const BACKGROUND: &str = "#faf9f5";
const INK: &str = "#1f1e1d";
const MUTED_INK: &str = "#6b6a66";
/// The bar of the best engine first, each later place a lighter blue.
const PLACE_COLOURS: [&str; 6] = [
    "#2a5caa", "#4f7fbd", "#7aa0cf", "#a3bde0", "#c4d5ec", "#dbe5f3",
];

const CHART_WIDTH: f64 = 920.0;
const PANEL_WIDTH: f64 = 460.0;
const PANELS_IN_A_LINE: usize = 2;
const HEADER_HEIGHT: f64 = 64.0;
const PANEL_TITLE_HEIGHT: f64 = 46.0;
const BAR_STEP: f64 = 38.0;
const BAR_HEIGHT: f64 = 26.0;
const PANEL_BOTTOM_SPACE: f64 = 22.0;
const NAME_RIGHT_EDGE: f64 = 118.0;
const LOGO_LEFT: f64 = 126.0;
const LOGO_SIDE: f64 = 26.0;
const BAR_LEFT: f64 = 160.0;
const LONGEST_BAR: f64 = 200.0;

/// The name an engine is shown under.
fn shown_name(engine: &str) -> &str {
    match engine {
        "anet" => "Antinet",
        "llama-server" => "llama.cpp",
        "ollama" => "Ollama",
        other => other,
    }
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let first = group[0];
        let second = group.get(1).copied().unwrap_or(0);
        let third = group.get(2).copied().unwrap_or(0);
        text.push(ALPHABET[usize::from(first >> 2)] as char);
        text.push(ALPHABET[usize::from(((first & 0b11) << 4) | (second >> 4))] as char);
        text.push(if group.len() > 1 {
            ALPHABET[usize::from(((second & 0b1111) << 2) | (third >> 6))] as char
        } else {
            '='
        });
        text.push(if group.len() > 2 {
            ALPHABET[usize::from(third & 0b11_1111)] as char
        } else {
            '='
        });
    }
    text
}

/// An engine's logo as a data address, where the logos folder has a file
/// named after the engine.
fn logo_address(logos: &Path, engine: &str) -> Result<Option<String>, CompareError> {
    for (extension, media_type) in [("svg", "image/svg+xml"), ("png", "image/png")] {
        let path = logos.join(format!("{engine}.{extension}"));
        if path.is_file() {
            let bytes = std::fs::read(&path).map_err(CompareError::Records)?;
            return Ok(Some(format!("data:{media_type};base64,{}", base64(&bytes))));
        }
    }
    Ok(None)
}

fn escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// A figure as it is written at the end of its bar.
fn shown_figure(value: f64, unit: &str) -> String {
    match unit {
        "bytes" => format!("{:.1} GiB", value / f64::from(1u32 << 30)),
        "tokens/s" => format!("{value:.0}"),
        "s" if value < 10.0 => format!("{value:.2} s"),
        "s" => format!("{value:.1} s"),
        other => format!("{value:.0} {other}"),
    }
}

struct Bar<'record> {
    engine: &'record str,
    value: f64,
    unit: &'record str,
}

/// What a panel says under its title.
struct Panel<'record> {
    bars: Vec<Bar<'record>>,
    without_a_figure: Vec<&'record str>,
    direction: &'static str,
}

fn panel_of<'record>(records: &'record [EngineRecord], row: &str) -> Panel<'record> {
    let mut bars = Vec::new();
    let mut without_a_figure = Vec::new();
    let mut better = Better::Higher;
    for record in records {
        match record.cells.get(row) {
            Some(Cell::Measured {
                median,
                unit,
                better: row_better,
                ..
            }) => {
                better = *row_better;
                bars.push(Bar {
                    engine: &record.engine.name,
                    value: *median,
                    unit,
                });
            }
            Some(Cell::Unavailable { .. }) | None => {
                without_a_figure.push(record.engine.name.as_str())
            }
        }
    }
    bars.sort_by(|one, other| match better {
        Better::Higher => other.value.total_cmp(&one.value),
        Better::Lower => one.value.total_cmp(&other.value),
    });
    let unit = bars.first().map_or("", |bar| bar.unit);
    let direction = match (better, unit) {
        (Better::Higher, "tokens/s") => "tokens per second, higher is better",
        (Better::Higher, _) => "higher is better",
        (Better::Lower, "s") => "seconds, lower is better",
        (Better::Lower, _) => "lower is better",
    };
    Panel {
        bars,
        without_a_figure,
        direction,
    }
}

fn write_logo(
    svg: &mut String,
    logos: &Path,
    engine: &str,
    left: f64,
    top: f64,
) -> Result<(), CompareError> {
    writeln!(
        svg,
        "<rect x=\"{left}\" y=\"{top}\" width=\"{LOGO_SIDE}\" height=\"{LOGO_SIDE}\" rx=\"4\" fill=\"#ffffff\" stroke=\"#d9d7cf\" stroke-width=\"1\"/>"
    )?;
    match logo_address(logos, engine)? {
        Some(address) => writeln!(
            svg,
            "<image x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" preserveAspectRatio=\"xMidYMid meet\" href=\"{address}\"/>",
            left + 4.0,
            top + 4.0,
            LOGO_SIDE - 8.0,
            LOGO_SIDE - 8.0
        )?,
        // An engine without a logo of its own gets its first letters.
        None => {
            let letters: String = shown_name(engine).chars().take(2).collect();
            writeln!(
                svg,
                "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" font-size=\"12\" font-weight=\"600\" fill=\"{MUTED_INK}\">{}</text>",
                left + LOGO_SIDE / 2.0,
                top + LOGO_SIDE / 2.0 + 4.0,
                escaped(&letters)
            )?;
        }
    }
    Ok(())
}

fn write_panel(
    svg: &mut String,
    logos: &Path,
    label: &str,
    panel: &Panel<'_>,
    left: f64,
    top: f64,
) -> Result<(), CompareError> {
    writeln!(
        svg,
        "<text x=\"{}\" y=\"{}\" font-size=\"14\" font-weight=\"600\" fill=\"{INK}\">{}</text>\n<text x=\"{}\" y=\"{}\" font-size=\"11\" fill=\"{MUTED_INK}\">{}</text>",
        left + 16.0,
        top + 18.0,
        escaped(label),
        left + 16.0,
        top + 34.0,
        panel.direction
    )?;
    let longest = panel
        .bars
        .iter()
        .map(|bar| bar.value)
        .fold(0.0_f64, f64::max);
    let mut line_top = top + PANEL_TITLE_HEIGHT;
    for (place, bar) in panel.bars.iter().enumerate() {
        let width = if longest > 0.0 {
            (LONGEST_BAR * bar.value / longest).max(2.0)
        } else {
            2.0
        };
        let is_ours = bar.engine == super::table::OUR_ENGINE;
        writeln!(
            svg,
            "<text x=\"{}\" y=\"{}\" text-anchor=\"end\" font-size=\"13\" font-weight=\"{}\" fill=\"{INK}\">{}</text>",
            left + NAME_RIGHT_EDGE,
            line_top + BAR_HEIGHT / 2.0 + 4.5,
            if is_ours { 700 } else { 400 },
            escaped(shown_name(bar.engine))
        )?;
        write_logo(svg, logos, bar.engine, left + LOGO_LEFT, line_top)?;
        writeln!(
            svg,
            "<rect x=\"{}\" y=\"{line_top}\" width=\"{width:.1}\" height=\"{BAR_HEIGHT}\" rx=\"2\" fill=\"{}\"/>\n<text x=\"{:.1}\" y=\"{}\" font-family=\"ui-monospace, Menlo, monospace\" font-size=\"12\" fill=\"{INK}\">{}</text>",
            left + BAR_LEFT,
            PLACE_COLOURS[place.min(PLACE_COLOURS.len() - 1)],
            left + BAR_LEFT + width + 8.0,
            line_top + BAR_HEIGHT / 2.0 + 4.5,
            shown_figure(bar.value, bar.unit)
        )?;
        line_top += BAR_STEP;
    }
    for engine in &panel.without_a_figure {
        writeln!(
            svg,
            "<text x=\"{}\" y=\"{}\" text-anchor=\"end\" font-size=\"13\" fill=\"{MUTED_INK}\">{}</text>",
            left + NAME_RIGHT_EDGE,
            line_top + BAR_HEIGHT / 2.0 + 4.5,
            escaped(shown_name(engine))
        )?;
        write_logo(svg, logos, engine, left + LOGO_LEFT, line_top)?;
        writeln!(
            svg,
            "<text x=\"{}\" y=\"{}\" font-size=\"12\" fill=\"{MUTED_INK}\">no figure</text>",
            left + BAR_LEFT,
            line_top + BAR_HEIGHT / 2.0 + 4.5
        )?;
        line_top += BAR_STEP;
    }
    Ok(())
}

/// The chart of one model: `rows` are the workloads' keys and labels in
/// the order they are shown, and `settings` is the line under the title.
pub fn model_chart(
    model: &str,
    settings: &str,
    rows: &[(&str, &str)],
    records: &[EngineRecord],
    logos: &Path,
) -> Result<String, CompareError> {
    let panel_height = PANEL_TITLE_HEIGHT + BAR_STEP * records.len() as f64 + PANEL_BOTTOM_SPACE;
    let lines = rows.len().div_ceil(PANELS_IN_A_LINE);
    let height = HEADER_HEIGHT + panel_height * lines as f64 + 8.0;
    let mut svg = String::new();
    writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {CHART_WIDTH} {height}\" font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\">\n<rect width=\"{CHART_WIDTH}\" height=\"{height}\" fill=\"{BACKGROUND}\"/>\n<text x=\"16\" y=\"28\" font-size=\"18\" font-weight=\"700\" fill=\"{INK}\">{}</text>\n<text x=\"16\" y=\"48\" font-size=\"12\" fill=\"{MUTED_INK}\">{}</text>",
        escaped(model),
        escaped(settings)
    )?;
    for (index, (row, label)) in rows.iter().enumerate() {
        let left = PANEL_WIDTH * (index % PANELS_IN_A_LINE) as f64;
        let top = HEADER_HEIGHT + panel_height * (index / PANELS_IN_A_LINE) as f64;
        write_panel(&mut svg, logos, label, &panel_of(records, row), left, top)?;
    }
    writeln!(svg, "</svg>")?;
    Ok(svg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_pads_what_does_not_fill_a_group() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn figures_are_written_in_their_own_units() {
        assert_eq!(shown_figure(139.4, "tokens/s"), "139");
        assert_eq!(shown_figure(4.523, "s"), "4.52 s");
        assert_eq!(shown_figure(12.74, "s"), "12.7 s");
        assert_eq!(
            shown_figure(4.0 * f64::from(1u32 << 30), "bytes"),
            "4.0 GiB"
        );
        assert_eq!(shown_figure(100.0, "% valid"), "100 % valid");
    }
}
