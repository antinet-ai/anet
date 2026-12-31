//! Answers made up for the property test (specs/0199, TSC-28, TSC-29):
//! Markdown of every kind a model writes, well formed and not, from one
//! seed, so that a failure can be run again.

pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, limit: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(limit).unwrap()).unwrap()
    }

    fn one_in(&mut self, chances: usize) -> bool {
        self.below(chances) == 0
    }

    fn pick<'item>(&mut self, items: &[&'item str]) -> &'item str {
        items[self.below(items.len())]
    }
}

const WORDS: [&str; 30] = [
    "the",
    "model",
    "answers",
    "with",
    "a",
    "table",
    "and",
    "lists",
    "über",
    "日本語",
    "naïve",
    "snake_case",
    "2*3",
    "a|b",
    "C:\\path",
    "<tag>",
    "&amp;",
    "&#42;",
    "$5",
    "100%",
    "`tick",
    "*star",
    "_under_",
    "[bracket]",
    "(paren)",
    "http://example.test/a_b",
    "✓",
    "\\*",
    "it's",
    "1.",
];
const LANGUAGES: [&str; 5] = ["", "python", "sh", "rust title=\"x\"", "c++"];
const CODE_LINES: [&str; 8] = [
    "import antinet",
    "",
    "\tclient = antinet.connect()",
    "# not a heading",
    "**not bold** | not | a table",
    "let long = \"a line of code that is longer than a narrow terminal is wide, by a good deal\";",
    "    indented more",
    "- not a list",
];
const ODD_LINES: [&str; 12] = [
    "|",
    "#",
    "- ",
    ">",
    "1.",
    "```",
    "***",
    "| a",
    "[ref]: http://example.test/ref",
    "<div>",
    "===",
    "*",
];

fn words(random: &mut Random, most: usize) -> String {
    let count = 1 + random.below(most);
    let chosen: Vec<&str> = (0..count).map(|_| random.pick(&WORDS)).collect();
    chosen.join(" ")
}

fn inline(random: &mut Random) -> String {
    let mut text = String::new();
    for index in 0..1 + random.below(4) {
        if index > 0 {
            text.push_str(random.pick(&[" ", " ", " ", "\n", "  \n", ", "]));
        }
        let inner = words(random, 3);
        let piece = match random.below(14) {
            0 => format!("**{inner}**"),
            1 => format!("*{inner}*"),
            2 => format!("`{inner}`"),
            3 => format!("[{inner}](http://example.test/{})", random.below(100)),
            4 => format!("![{inner}](http://example.test/p.png \"a title\")"),
            5 => format!("**{inner}"),
            6 => format!("`{inner}"),
            7 => format!("[{inner}](http://example.test/open"),
            8 => format!("***{inner}***"),
            9 => format!("__{inner}__ _{inner}_"),
            10 => format!("<b>{inner}</b>"),
            _ => inner,
        };
        text.push_str(&piece);
    }
    text
}

fn list(random: &mut Random, depth: usize) -> String {
    let ordered = random.one_in(2);
    let bullet = random.pick(&["-", "*", "+"]);
    let first_number = if random.one_in(4) { 9 } else { 1 };
    let loose = random.one_in(3);
    let mut text = String::new();
    for index in 0..1 + random.below(3) {
        let marker = if ordered {
            format!("{}.", first_number + index)
        } else {
            bullet.to_string()
        };
        let indent = " ".repeat(marker.len() + 1);
        let item = match random.below(8) {
            0 if depth < 2 => {
                let nested = list(random, depth + 1);
                format!("{}\n{}", inline(random), indented(&nested, &indent))
            }
            1 => format!("{}\n\n{indent}{}", inline(random), words(random, 6)),
            2 => {
                let code = code_block(random, true);
                format!("{}\n\n{}", words(random, 5), indented(&code, &indent))
            }
            3 => String::new(),
            _ => inline(random).replace('\n', " "),
        };
        text.push_str(&format!("{marker} {item}\n"));
        if loose {
            text.push('\n');
        }
    }
    text.trim_end().to_string()
}

fn indented(text: &str, indent: &str) -> String {
    let lines: Vec<String> = text
        .lines()
        .map(|line| {
            if line.is_empty() {
                String::new()
            } else {
                format!("{indent}{line}")
            }
        })
        .collect();
    lines.join("\n")
}

fn code_block(random: &mut Random, closed: bool) -> String {
    let fence = random.pick(&["```", "```", "~~~", "````"]);
    let mut text = format!("{fence}{}\n", random.pick(&LANGUAGES));
    for _ in 0..random.below(4) {
        text.push_str(random.pick(&CODE_LINES));
        text.push('\n');
    }
    if closed {
        text.push_str(fence);
    }
    text
}

fn table(random: &mut Random) -> String {
    let columns = 1 + random.below(4);
    let outer_bars = !random.one_in(4);
    let line = |cells: Vec<String>| {
        if outer_bars {
            format!("| {} |", cells.join(" | "))
        } else {
            cells.join(" | ")
        }
    };
    let mut lines = vec![line((0..columns).map(|_| words(random, 2)).collect())];
    lines.push(line(
        (0..columns)
            .map(|_| random.pick(&["---", ":--", "--:", ":-:", "-"]).to_string())
            .collect(),
    ));
    for _ in 0..random.below(4) {
        let cells_in_row = match random.below(6) {
            0 => columns + 1,
            1 => columns.saturating_sub(1).max(1),
            _ => columns,
        };
        lines.push(line(
            (0..cells_in_row)
                .map(|_| match random.below(5) {
                    0 => format!("**{}**", words(random, 2)),
                    1 => format!("`{}`", words(random, 2)),
                    2 => String::new(),
                    _ => words(random, 3),
                })
                .collect(),
        ));
    }
    lines.join("\n")
}

fn block(random: &mut Random) -> String {
    match random.below(16) {
        0 => format!(
            "{} {}",
            random.pick(&["#", "##", "###"]),
            inline(random).replace('\n', " ")
        ),
        1 => format!(
            "{}\n{}",
            words(random, 5),
            random.pick(&["===", "---", "-"])
        ),
        2 | 3 => list(random, 0),
        4 => {
            let quoted = inline(random);
            let lines: Vec<String> = quoted.lines().map(|line| format!("> {line}")).collect();
            format!("{}\nand a lazy line", lines.join("\n"))
        }
        5 => code_block(random, true),
        6 => format!(
            "    {}\n    {}",
            random.pick(&CODE_LINES),
            random.pick(&CODE_LINES)
        ),
        7 | 8 => table(random),
        9 => random.pick(&["---", "***", "___"]).to_string(),
        10 => format!("<div>\n{}\n</div>", words(random, 4)),
        11 => random.pick(&ODD_LINES).to_string(),
        _ => inline(random),
    }
}

/// One answer: a few blocks, mostly a blank line apart, sometimes ending
/// in the middle of code.
pub fn generated_answer(random: &mut Random) -> String {
    let mut answer = String::new();
    for _ in 0..1 + random.below(3) {
        answer.push_str(&block(random));
        answer.push_str(random.pick(&["\n\n", "\n\n", "\n\n", "\n", "\n\n\n"]));
    }
    match random.below(6) {
        0 => answer.push_str(&code_block(random, false)),
        1 => answer.push_str(random.pick(&ODD_LINES)),
        2 => answer.truncate(answer.trim_end().len()),
        _ => {}
    }
    answer
}

/// `answer` with about one in four of its marks taken out, so that marks
/// no longer close and tables no longer line up (TSC-29).
pub fn with_marks_removed(answer: &str, random: &mut Random) -> String {
    answer
        .chars()
        .filter(|character| {
            let is_a_mark = matches!(
                character,
                '*' | '_' | '`' | '[' | ']' | '(' | ')' | '|' | '#' | '>' | '-' | '~' | '<'
            );
            !(is_a_mark && random.one_in(4))
        })
        .collect()
}
