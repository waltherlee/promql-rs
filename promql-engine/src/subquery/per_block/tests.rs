//! Which subqueries are answered block by block, and what the store is asked
//! for then. `tests/subquery.rs` checks that the answers do not depend on it.

use promql_parser::ParserOptions;

use super::*;

const MIN: i64 = 60_000;
const HOUR: i64 = 60 * MIN;

const RANGE: Params = Params {
    start_ms: 0,
    // Not a step: the last one is at 9h.
    end_ms: 10 * HOUR - 1,
    step_ms: 3 * HOUR,
    window_ms: 0,
    offset_ms: 0,
    at_ms: None,
    reach: crate::params::Reach::NONE,
};

fn per_block(query: &str, window: Params, delayed: bool) -> Option<PerBlock> {
    let expr = promql_parser::Parser::new(ParserOptions::all())
        .parse_expr(query)
        .unwrap();
    let Expr::Subquery(sq) = &expr else {
        panic!("{query} is not a subquery");
    };
    PerBlock::new(sq, &window, delayed)
}

#[test]
fn a_chain_of_range_functions_down_to_a_selector_is_answered_block_by_block() {
    for query in [
        "x[1h:1m]",
        "(x)[1h:1m]",
        "x[1h:1m] @ 100 offset 5m",
        "rate(x[5m] offset 1m)[1h:1m]",
        "predict_linear(x[5m], 60)[1h:1m]",
        "quantile_over_time(0.5, x[5m])[1h:1m]",
        "max_over_time(rate(x[5m])[30m:1m] offset 1m)[1h:1m]",
        r#"rate({__name__="x"}[5m])[1h:1m]"#,
    ] {
        assert!(per_block(query, RANGE, false).is_some(), "{query}");
    }
    for query in [
        // More than one row per stored series and block, or rows of several.
        "sum(x)[1h:1m]",
        "(-x)[1h:1m]",
        "absent_over_time(x[5m])[1h:1m]",
        "vector(1)[1h:1m]",
        // One block answers every step of these.
        "(x @ 100)[1h:1m]",
        "rate(x[5m] @ end())[1h:1m]",
        "max_over_time(x[5m:1m] @ 100)[1h:1m]",
        "max_over_time(x[5m:1m] @ start())[1h:1m]",
        // The samples past a step are in the next block.
        "rate(x[5m] smoothed)[1h:1m]",
        "rate(x[5m] anchored)[1h:1m]",
        "(x smoothed)[1h:1m]",
    ] {
        assert!(per_block(query, RANGE, false).is_none(), "{query}");
    }
}

/// `rate` drops the names that tell the series of two metrics apart. A
/// selector keeps them, and so does `rate` if removal is delayed.
#[test]
fn series_of_several_names_are_collected_once_the_name_is_dropped() {
    let named = r#"{__name__=~"x|y"}"#;
    let plain = format!("{named}[1h:1m]");
    let last = format!("last_over_time({named}[5m])[1h:1m]");
    let rate = format!("last_over_time(rate({named}[5m])[5m:1m])[1h:1m]");
    assert!(per_block(&plain, RANGE, false).is_some());
    assert!(per_block(&last, RANGE, false).is_some());
    assert!(per_block(&rate, RANGE, false).is_none());
    assert!(per_block(&rate, RANGE, true).is_some());
}

#[test]
fn a_reach_past_the_limit_is_for_a_single_window_end_only() {
    let at_limit = "max_over_time(x[30m:1m])[90m:1m]";
    let past_it = "max_over_time(x[30m:1m])[91m:1m]";
    assert!(per_block(at_limit, RANGE, false).is_some());
    assert!(per_block(past_it, RANGE, false).is_none());
    let instant = Params { end_ms: 1, ..RANGE };
    assert!(per_block(past_it, instant, false).is_some());
    let at = Params {
        at_ms: Some(0),
        ..RANGE
    };
    assert!(per_block(past_it, at, false).is_some());
}

/// `max_over_time(rate(x[5m] offset 3m)[30m:1m] offset 2m)[1h:1m] offset 1m`,
/// from the outside in.
#[test]
fn the_store_is_asked_to_cover_every_outer_step_and_all_its_windows_reach() {
    let blocks = per_block("x[1h:1m]", RANGE, false).unwrap();
    let blocks = blocks.enter(HOUR, MIN).enter(30 * MIN, 2 * MIN);
    let offsets = 6 * MIN;
    let window = HOUR + 30 * MIN + 5 * MIN;
    assert_eq!(
        blocks.select(5 * MIN, 3 * MIN),
        (-offsets - window, 9 * HOUR - offsets, window)
    );
    assert_eq!(blocks.lead(3 * MIN).ms, HOUR + 30 * MIN);
}

#[test]
fn only_the_first_block_has_the_lead_of_steps_that_are_collected() {
    let labels = ["__name__", "__type__", "pod"].map(String::from);
    let mut blocks = per_block("rate(x[5m])[1h:1m]", RANGE, false).unwrap();
    blocks.observe(&labels[2..]);
    blocks.observe(&labels[..1]);
    assert!(!blocks.collects);
    let block = |start_ms| Block {
        start_ms,
        end_ms: 9 * HOUR,
    };
    let lead = blocks.enter(HOUR, 0).lead(MIN);
    assert_eq!(lead.widen(block(2 * HOUR)), block(HOUR));

    blocks.observe(&labels);
    assert!(blocks.collects);
    let lead = blocks.enter(HOUR, 0).lead(MIN);
    // The first may start before the first window end, at -1m.
    assert_eq!(lead.widen(block(-2 * MIN)), block(-HOUR - 2 * MIN));
    assert_eq!(lead.widen(block(-MIN)), block(-HOUR - MIN));
    assert_eq!(lead.widen(block(0)), block(0));
    // One that ends by then answers nothing: `[-1m, -1m)`.
    let before = Block {
        start_ms: -HOUR,
        end_ms: -MIN,
    };
    let nothing = Block {
        start_ms: -MIN,
        end_ms: -MIN,
    };
    assert_eq!(lead.widen(before), nothing);
    assert_eq!(RANGE.for_block(nothing).steps().count(), 0);

    // A selector keeps the type, and so does `rate` if removal is delayed.
    for (query, delayed) in [("x[1h:1m]", false), ("rate(x[5m])[1h:1m]", true)] {
        let mut blocks = per_block(query, RANGE, delayed).unwrap();
        blocks.observe(&labels);
        assert!(!blocks.collects, "{query}");
    }
}
