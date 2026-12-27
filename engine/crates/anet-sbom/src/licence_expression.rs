//! Whether the terms of Apache-2.0 alone satisfy a crate's licence
//! expression (specs/0181, OPR-3).

const APACHE_2: &str = "Apache-2.0";

/// Reads the SPDX expressions Cargo manifests hold: `OR`, `AND`, `WITH`,
/// parentheses, and the older slash that Cargo documents as a choice. An
/// expression this does not read is not met, so its crate needs a text.
pub fn is_met_by_apache_2(expression: &str) -> bool {
    let spaced = expression
        .replace('/', " OR ")
        .replace('(', " ( ")
        .replace(')', " ) ");
    let mut parser = Parser {
        words: spaced.split_whitespace().collect(),
        position: 0,
    };
    let met = parser.choice();
    met == Some(true) && parser.position == parser.words.len()
}

struct Parser<'expression> {
    words: Vec<&'expression str>,
    position: usize,
}

impl Parser<'_> {
    fn take(&mut self, word: &str) -> bool {
        let is_next = self.words.get(self.position) == Some(&word);
        if is_next {
            self.position += 1;
        }
        is_next
    }

    fn choice(&mut self) -> Option<bool> {
        let mut met = self.combination()?;
        while self.take("OR") {
            met |= self.combination()?;
        }
        Some(met)
    }

    fn combination(&mut self) -> Option<bool> {
        let mut met = self.licence()?;
        while self.take("AND") {
            met &= self.licence()?;
        }
        Some(met)
    }

    fn licence(&mut self) -> Option<bool> {
        if self.take("(") {
            let met = self.choice()?;
            return self.take(")").then_some(met);
        }
        let name = *self.words.get(self.position)?;
        if matches!(name, "OR" | "AND" | "WITH" | ")") {
            return None;
        }
        self.position += 1;
        if self.take("WITH") {
            // The exception's own text is not in the Apache-2.0 text.
            self.words.get(self.position)?;
            self.position += 1;
            return Some(false);
        }
        Some(name == APACHE_2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_choice_that_offers_apache_2_is_met() {
        for expression in [
            "Apache-2.0",
            "MIT OR Apache-2.0",
            "MIT/Apache-2.0",
            "Apache-2.0 / MIT",
            "(MIT OR Apache-2.0) AND (Apache-2.0 OR ISC)",
            "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT",
        ] {
            assert!(is_met_by_apache_2(expression), "{expression}");
        }
    }

    #[test]
    fn other_terms_beside_or_instead_of_apache_2_are_not_met() {
        for expression in [
            "MIT",
            "MIT AND Apache-2.0",
            "(MIT OR Apache-2.0) AND Unicode-3.0",
            "Apache-2.0 WITH LLVM-exception",
            "MIT OR Apache-2.0 AND ISC",
        ] {
            assert!(!is_met_by_apache_2(expression), "{expression}");
        }
    }

    #[test]
    fn an_expression_that_does_not_read_is_not_met() {
        for expression in [
            "",
            "Apache-2.0 OR",
            "(Apache-2.0",
            "Apache-2.0 MIT",
            "OR Apache-2.0",
        ] {
            assert!(!is_met_by_apache_2(expression), "{expression:?}");
        }
    }
}
