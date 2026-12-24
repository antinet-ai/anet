//! The verdict as a page a person reads.

use super::Verdict;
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
    let passes = |passes: bool| if passes { "passes" } else { "does not pass" };
    let yes = |holds: bool| if holds { "yes" } else { "no" };
    let mut page = String::from("# Eight-bit cache cells: the verdict\n\n");
    let _ = writeln!(
        page,
        "The default limit {}. The choice limit for all models together {}.\n",
        passes(verdict.default_passes),
        passes(verdict.choice_passes)
    );
    for missing in &verdict.missing {
        let _ = writeln!(page, "- Still to measure: {missing}.");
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
    page.push_str("\n| Task | Model | Items | Full precision right | Eight bits right | Difference in points | 95% interval |\n|---|---|---|---|---|---|---|\n");
    for figure in &verdict.tasks {
        let _ = writeln!(
            page,
            "| {} | {} | {} | {:.1}% | {:.1}% | {:+.2} | {:+.2} to {:+.2} |",
            figure.task.name(),
            figure.model.as_deref().unwrap_or("all together"),
            figure.items,
            figure.full_right * 100.0,
            figure.eight_bit_right * 100.0,
            figure.difference,
            figure.lowest,
            figure.highest
        );
    }
    page
}
