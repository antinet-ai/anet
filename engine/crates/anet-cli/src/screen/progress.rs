//! A download as it goes (TCH-25): on a terminal one line redrawn in place
//! with a bar, the bytes, the speed and the time left; elsewhere a plain line
//! at each tenth.

use super::terminal::Output;
use std::io::{self, Write};
use std::time::{Duration, Instant};

const BAR_CELLS: u64 = 24;
/// A download that is not shown on a terminal says how far it is at each
/// tenth.
const PLAIN_STEPS: u64 = 10;
const REDRAW_INTERVAL: Duration = Duration::from_millis(100);
/// How much each new speed reading moves the shown speed, so it settles
/// instead of jumping with every network burst.
const SPEED_SMOOTHING: f64 = 0.3;
const ERASE_LINE: &str = "\r\x1b[2K";

pub struct DownloadProgress<W: Write> {
    out: W,
    output: Output,
    name: String,
    /// The terminal's width, so the line never wraps and breaks the redraw.
    columns: Option<usize>,
    last_drawn: Option<Instant>,
    last_reading: Option<(Instant, u64)>,
    bytes_per_second: Option<f64>,
    /// Without escapes, a redrawn line is padded to cover the last one.
    last_length: usize,
    /// The next step a plain line is written at.
    next_step: u64,
    /// How many plain lines a whole download gets: one at each tenth, or
    /// one at each percent where the screen reads them (specs/0199,
    /// TSC-12).
    plain_steps: u64,
    drew_on_terminal: bool,
}

impl<W: Write> DownloadProgress<W> {
    pub fn new(out: W, output: Output, name: &str, columns: Option<usize>) -> Self {
        Self {
            out,
            output,
            name: super::printable(name).into_owned(),
            columns,
            last_drawn: None,
            last_reading: None,
            bytes_per_second: None,
            last_length: 0,
            next_step: 0,
            plain_steps: PLAIN_STEPS,
            drew_on_terminal: false,
        }
    }

    /// Writes a plain line at each of `steps` equal parts of the download.
    pub fn in_plain_steps(mut self, steps: u64) -> Self {
        self.plain_steps = steps.max(1);
        self
    }

    pub fn advanced(&mut self, received: u64, total: u64) -> io::Result<()> {
        self.advanced_at(Instant::now(), received, total)
    }

    fn advanced_at(&mut self, now: Instant, received: u64, total: u64) -> io::Result<()> {
        let received = received.min(total);
        self.read_speed(now, received);
        if !self.output.terminal {
            return self.write_plain_tenth(received, total);
        }
        let finished = received == total;
        let due = self
            .last_drawn
            .is_none_or(|drawn| now.saturating_duration_since(drawn) >= REDRAW_INTERVAL);
        if !due && !finished {
            return Ok(());
        }
        self.last_drawn = Some(now);
        let line = self.fitted_line(received, total);
        if self.output.styled {
            write!(self.out, "{ERASE_LINE}{}", line.styled)?;
        } else {
            let padding = self.last_length.saturating_sub(line.length);
            write!(self.out, "\r{}{:padding$}", line.plain, "")?;
        }
        self.last_length = line.length;
        self.drew_on_terminal = true;
        self.out.flush()
    }

    /// The line ends, so what follows starts on a line of its own.
    pub fn finish(&mut self) -> io::Result<()> {
        if self.drew_on_terminal {
            self.out.write_all(b"\n")?;
            self.drew_on_terminal = false;
        }
        self.out.flush()
    }

    fn read_speed(&mut self, now: Instant, received: u64) {
        match self.last_reading {
            None => self.last_reading = Some((now, received)),
            Some((then, bytes_then)) => {
                let seconds = now.saturating_duration_since(then).as_secs_f64();
                if seconds < REDRAW_INTERVAL.as_secs_f64() {
                    return;
                }
                let reading = received.saturating_sub(bytes_then) as f64 / seconds;
                self.bytes_per_second = Some(match self.bytes_per_second {
                    Some(shown) => shown + SPEED_SMOOTHING * (reading - shown),
                    None => reading,
                });
                self.last_reading = Some((now, received));
            }
        }
    }

    fn write_plain_tenth(&mut self, received: u64, total: u64) -> io::Result<()> {
        let step = received.saturating_mul(self.plain_steps) / total.max(1);
        if step < self.next_step {
            return Ok(());
        }
        self.next_step = step + 1;
        writeln!(
            self.out,
            "anet: pulling {}  {:>3}%  {} / {}",
            self.name,
            step * 100 / self.plain_steps,
            size(received),
            size(total)
        )?;
        self.out.flush()
    }

    /// The whole line, or as much as the terminal's width holds: the time
    /// left goes first, then the speed, then the bar.
    fn fitted_line(&self, received: u64, total: u64) -> Line {
        let room = self.columns.map(|columns| columns.saturating_sub(1));
        let candidates = [
            (true, true, true),
            (true, true, false),
            (true, false, false),
            (false, false, false),
        ];
        let mut line = Line::default();
        for (with_bar, with_speed, with_time_left) in candidates {
            line = self.line(received, total, with_bar, with_speed, with_time_left);
            if room.is_none_or(|room| line.length <= room) {
                break;
            }
        }
        line
    }

    fn line(
        &self,
        received: u64,
        total: u64,
        with_bar: bool,
        with_speed: bool,
        with_time_left: bool,
    ) -> Line {
        let mut line = Line::default();
        line.push_plain(&format!("{}  ", self.name));
        if with_bar {
            let done_cells = received.saturating_mul(BAR_CELLS) / total.max(1);
            let done = "━".repeat(usize::try_from(done_cells).unwrap_or(0));
            let rest = "─".repeat(usize::try_from(BAR_CELLS - done_cells).unwrap_or(0));
            line.push_bold(&done);
            line.push_dim(&rest);
            line.push_plain("  ");
        }
        let percent = received.saturating_mul(100) / total.max(1);
        line.push_plain(&format!(
            "{percent:>3}%  {} / {}",
            size(received),
            size(total)
        ));
        let speed = self.bytes_per_second.filter(|speed| *speed > 0.0);
        if with_speed && let Some(speed) = speed {
            line.push_dim(&format!("  {}/s", size(speed as u64)));
        }
        if with_time_left
            && received < total
            && let Some(speed) = speed
        {
            let seconds = (total - received) as f64 / speed;
            line.push_dim(&format!("  {} left", duration(seconds as u64)));
        }
        line
    }
}

/// One progress line, plain and styled, and its width in characters.
#[derive(Default)]
struct Line {
    plain: String,
    styled: String,
    length: usize,
}

impl Line {
    fn push_plain(&mut self, text: &str) {
        self.plain.push_str(text);
        self.styled.push_str(text);
        self.length += text.chars().count();
    }

    fn push_bold(&mut self, text: &str) {
        self.push_with(text, "\x1b[1m");
    }

    fn push_dim(&mut self, text: &str) {
        self.push_with(text, "\x1b[2m");
    }

    fn push_with(&mut self, text: &str, style: &str) {
        if text.is_empty() {
            return;
        }
        self.plain.push_str(text);
        self.styled.push_str(&format!("{style}{text}\x1b[0m"));
        self.length += text.chars().count();
    }
}

/// Bytes as a download page shows them: decimal megabytes below a
/// gigabyte, then gigabytes with one decimal.
fn size(bytes: u64) -> String {
    const MEGABYTE: f64 = 1e6;
    const GIGABYTE: f64 = 1e9;
    let bytes = bytes as f64;
    if bytes >= GIGABYTE {
        format!("{:.1} GB", bytes / GIGABYTE)
    } else if bytes >= MEGABYTE {
        format!("{:.0} MB", bytes / MEGABYTE)
    } else if bytes >= 1e3 {
        format!("{:.0} kB", bytes / 1e3)
    } else {
        format!("{bytes:.0} B")
    }
}

fn duration(seconds: u64) -> String {
    match seconds {
        0..60 => format!("{seconds} s"),
        60..3600 => format!("{} min", seconds.div_ceil(60)),
        _ => format!("{} h {} min", seconds / 3600, (seconds % 3600) / 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STYLED: Output = Output {
        terminal: true,
        styled: true,
    };
    const PIPE: Output = Output {
        terminal: false,
        styled: false,
    };

    fn text(bytes: &[u8]) -> String {
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[test]
    fn a_terminal_gets_one_redrawn_line_with_bar_bytes_speed_and_time_left() {
        let mut out = Vec::new();
        let mut progress = DownloadProgress::new(&mut out, STYLED, "qwen3-4b", Some(120));
        let start = Instant::now();
        let total = 2_400_000_000;
        progress.advanced_at(start, 0, total).unwrap();
        progress
            .advanced_at(start + Duration::from_secs(1), 30_000_000, total)
            .unwrap();
        progress
            .advanced_at(start + Duration::from_millis(1050), 31_000_000, total)
            .unwrap();
        progress
            .advanced_at(start + Duration::from_secs(40), 1_200_000_000, total)
            .unwrap();
        progress.finish().unwrap();
        let shown = text(&out);
        assert_eq!(
            shown.matches(ERASE_LINE).count(),
            3,
            "the 50 ms update waits: {shown:?}"
        );
        let last = shown.rsplit(ERASE_LINE).next().unwrap();
        let plain = last
            .replace("\x1b[1m", "")
            .replace("\x1b[2m", "")
            .replace("\x1b[0m", "");
        assert!(
            plain.starts_with(&format!(
                "qwen3-4b  {}{}   50%  1.2 GB / 2.4 GB",
                "━".repeat(12),
                "─".repeat(12)
            )),
            "{plain:?}"
        );
        assert!(
            plain.contains(" MB/s  ") && plain.ends_with(" left\n"),
            "{plain:?}"
        );
        assert!(last.contains(&format!("\x1b[1m{}\x1b[0m", "━".repeat(12))));
        assert!(last.contains(&format!("\x1b[2m{}\x1b[0m", "─".repeat(12))));
    }

    #[test]
    fn the_last_update_is_always_drawn_and_a_narrow_terminal_loses_the_extras_first() {
        let mut out = Vec::new();
        let mut progress = DownloadProgress::new(&mut out, STYLED, "qwen3-4b", Some(40));
        let start = Instant::now();
        progress.advanced_at(start, 10, 100).unwrap();
        progress.advanced_at(start, 100, 100).unwrap();
        let shown = text(&out);
        let last = shown.rsplit(ERASE_LINE).next().unwrap();
        assert_eq!(last, "qwen3-4b  100%  100 B / 100 B");
    }

    #[test]
    fn a_pipe_gets_a_plain_line_at_each_tenth() {
        let mut out = Vec::new();
        let mut progress = DownloadProgress::new(&mut out, PIPE, "qwen3-0.6b", None);
        let start = Instant::now();
        for step in 0..=100u64 {
            progress
                .advanced_at(
                    start + Duration::from_millis(step * 10),
                    step * 6_090_000,
                    609_000_000,
                )
                .unwrap();
        }
        progress.finish().unwrap();
        let shown = text(&out);
        assert_eq!(shown.lines().count(), 11, "{shown}");
        assert!(!shown.contains('\x1b') && !shown.contains('\r'));
        assert_eq!(
            shown.lines().last().unwrap(),
            "anet: pulling qwen3-0.6b  100%  609 MB / 609 MB"
        );
    }

    #[test]
    fn a_terminal_without_escapes_pads_over_the_last_line() {
        let plain_terminal = Output {
            terminal: true,
            styled: false,
        };
        let mut out = Vec::new();
        let mut progress = DownloadProgress::new(&mut out, plain_terminal, "m", Some(200));
        let start = Instant::now();
        progress.advanced_at(start, 0, 2_000_000_000).unwrap();
        progress
            .advanced_at(start + Duration::from_secs(1), 1_000_000_000, 2_000_000_000)
            .unwrap();
        progress
            .advanced_at(start + Duration::from_secs(2), 2_000_000_000, 2_000_000_000)
            .unwrap();
        let shown = text(&out);
        assert!(!shown.contains('\x1b'), "{shown:?}");
        let lines: Vec<&str> = shown.split('\r').skip(1).collect();
        assert!(lines[2].chars().count() >= lines[1].trim_end().chars().count());
    }

    #[test]
    fn sizes_and_times_read_as_people_say_them() {
        assert_eq!(size(2_496_000_000), "2.5 GB");
        assert_eq!(size(238_000_000), "238 MB");
        assert_eq!(size(512_000), "512 kB");
        assert_eq!(duration(40), "40 s");
        assert_eq!(duration(61), "2 min");
        assert_eq!(duration(3_900), "1 h 5 min");
    }
}
