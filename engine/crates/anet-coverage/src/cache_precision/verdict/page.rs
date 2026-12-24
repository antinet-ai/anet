//! The verdict as a page a person reads.

use super::{Outcome, Verdict};
use anet_explain::memory::precision::{AttentionKind, ModelKind};
use std::fmt::Write as _;

fn name_of(kind: ModelKind) -> String {
    let attention = match kind.attention {
        AttentionKind::Dense => "dense",
        AttentionKind::SlidingWindow => "sliding window",
        AttentionKind::Hybrid => "hybrid",
    };
    let experts = if kind.has_experts {
        " with experts"
    } else {
        ""
    };
    format!("{attention}{experts}")
}

pub(super) fn page_of(verdict: &Verdict) -> String {
    let told = |outcome: Outcome| match outcome {
        Outcome::Passes => "passes",
        Outcome::Fails => "does not pass",
        Outcome::NotJudged => "is not judged, because something is missing",
    };
    let yes = |holds: bool| if holds { "yes" } else { "no" };
    let mut page = String::from("# Eight-bit cache cells: the verdict\n\n");
    let _ = writeln!(
        page,
        "The default limit {}. The choice limit for all models together {}.\n",
        told(verdict.default),
        told(verdict.choice)
    );
    for missing in &verdict.missing {
        let _ = writeln!(page, "- Still to measure: {missing}.");
    }
    for failed in &verdict.failed_on_first_items {
        let _ = writeln!(
            page,
            "- Below its own default limit over the first items: {failed}."
        );
    }
    for changed in &verdict.changed {
        let _ = writeln!(
            page,
            "- Of the first {} answers to {}, {} changed between right and wrong, so the test has {} documents or problems for each model.",
            changed.answers,
            changed.task.name(),
            changed.changed,
            changed.documents_needed
        );
    }
    page.push_str("\n| Kind | Model | Parameters | May be automatic | To be excluded | SHA-256 of the records |\n|---|---|---|---|---|---|\n");
    for figure in &verdict.kinds {
        let parameters = figure.parameters.map_or_else(
            || "not recorded".to_string(),
            |count| format!("{:.1} billion", count as f64 / 1e9),
        );
        let _ = writeln!(
            page,
            "| {} | {} | {parameters} | {} | {} | {} |",
            name_of(figure.kind),
            figure.model,
            yes(figure.may_be_automatic),
            yes(figure.is_to_be_excluded),
            figure.records_sha256.join(", ")
        );
    }
    page.push_str("\n| Model | Figure | Measured | Default limit | Holds | Choice limit | Holds |\n|---|---|---|---|---|---|---|\n");
    for limit in &verdict.limits {
        let check = &limit.check;
        let choice = check
            .choice_limit
            .map_or_else(|| "recorded".to_string(), |choice| choice.to_string());
        let _ = writeln!(
            page,
            "| {} | {} | {:.4} | {:.4} | {} | {choice} | {} |",
            limit.model.as_deref().unwrap_or("all together"),
            check.name,
            check.figure,
            check.default_limit,
            yes(check.default_holds),
            yes(check.choice_holds)
        );
    }
    page.push_str("\n| Task | Model | Items | Full precision right | Eight bits right | Difference in points | 95% interval | Unreadable answers, full and eight bits |\n|---|---|---|---|---|---|---|---|\n");
    for figure in &verdict.tasks {
        let _ = writeln!(
            page,
            "| {} | {} | {} | {:.1}% | {:.1}% | {:+.2} | {:+.2} to {:+.2} | {} and {} |",
            figure.task.name(),
            figure.model.as_deref().unwrap_or("all together"),
            figure.items,
            figure.full_right * 100.0,
            figure.eight_bit_right * 100.0,
            figure.difference,
            figure.lowest,
            figure.highest,
            figure.full_unreadable,
            figure.eight_bit_unreadable
        );
    }
    page
}
