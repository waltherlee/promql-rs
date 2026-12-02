//! `label_replace` and `label_join` reject colliding label sets where they
//! happen (`mergeSeriesWithSameLabelset`), so an enclosing aggregation
//! cannot hide the collision.

use promql_engine::{series, Engine, EngineError, MemorySeriesSource, RangeQuery, Series};
use promql_parser::SeriesDescription;

fn load(lines: &[&str]) -> Vec<SeriesDescription> {
    lines
        .iter()
        .map(|l| promql_parser::parse_series_desc(l).expect("series line parses"))
        .collect()
}

fn run(
    source: &MemorySeriesSource,
    query: &str,
    range: &RangeQuery,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let batches = Engine::blocking()
        .unwrap()
        .range_query(source, query, range)?;
    Ok(series::decode(&batches)
        .expect("decodes")
        .iter()
        .map(|s| s.values().to_vec())
        .collect())
}

fn same_labelset(source: &MemorySeriesSource, query: &str, range: &RangeQuery) {
    match run(source, query, range) {
        Err(EngineError::Query(m)) => {
            assert_eq!(
                m, "vector cannot contain metrics with the same labelset",
                "{query}"
            )
        }
        other => panic!("{query}: expected a query error, got {other:?}"),
    }
}

#[test]
fn collisions_are_rejected_with_or_without_an_aggregation() {
    let source =
        MemorySeriesSource::from_descriptions(&load(&[r#"m{job="a"} 1"#, r#"m{job="b"} 2"#]), 30.0);
    let range = RangeQuery::new(0, 0, 30_000);
    for query in [
        r#"count(label_replace(m, "job", "x", "job", ".*"))"#,
        r#"sum(label_join(m, "job", "", "nope"))"#,
        r#"max(label_replace(m, "job", "x", "job", ".*"))"#,
        r#"group(label_replace(m, "job", "x", "job", ".*"))"#,
        r#"sum by (job) (label_replace(m, "job", "x", "job", ".*"))"#,
        // The aggregation took the name the `abs` was to drop.
        r#"count(label_replace(sum by (job) (abs(m)), "job", "x", "job", ".*"))"#,
        r#"label_replace(m, "job", "x", "job", ".*")"#,
    ] {
        same_labelset(&source, query, &range);
    }
}

/// Delayed name removal keeps `__name__` on these rows until the root, so
/// upstream's check at the call sees `a{...}` and `b{...}` as distinct.
#[test]
fn rows_that_differ_only_in_a_dropped_name_do_not_collide_at_the_call() {
    let source =
        MemorySeriesSource::from_descriptions(&load(&[r#"a{job="x"} 1"#, r#"b{job="x"} 2"#]), 30.0);
    let range = RangeQuery::new(0, 0, 30_000);
    for (query, want) in [
        (
            r#"count(label_replace(abs({__name__=~"a|b"}), "foo", "bar", "", ""))"#,
            2.0,
        ),
        (
            r#"sum(label_join(-{__name__=~"a|b"}, "foo", "-", "job"))"#,
            -3.0,
        ),
        (
            r#"count(label_replace(sum by (__name__, job) ({__name__=~"a|b"}), "foo", "bar", "", ""))"#,
            2.0,
        ),
    ] {
        let rows = run(&source, query, &range).unwrap_or_else(|e| panic!("{query}: {e:?}"));
        assert_eq!(rows, [vec![want]], "{query}");
    }
}

/// Upstream compares the name `abs` is still to drop, and both rows carry
/// `m`. The planner cannot tell that name from `a` and `b` above once it is
/// gone, so it leaves the check to the root, and `count` hides it.
#[test]
#[ignore = "the planner does not yet track which name a row is still to drop"]
fn rows_that_share_a_dropped_name_collide_at_the_call() {
    let source =
        MemorySeriesSource::from_descriptions(&load(&[r#"m{job="a"} 1"#, r#"m{job="b"} 2"#]), 30.0);
    let range = RangeQuery::new(0, 0, 30_000);
    same_labelset(
        &source,
        r#"count(label_replace(abs(m), "job", "x", "job", ".*"))"#,
        &range,
    );
}

#[test]
fn collision_that_only_exists_at_later_steps() {
    let source = MemorySeriesSource::try_new(vec![
        Series::new(
            &[("__name__", "n"), ("inst", "x"), ("job", "a")],
            vec![120_413],
            vec![97.0],
        )
        .unwrap(),
        Series::new(
            &[("__name__", "n"), ("inst", "x"), ("job", "b")],
            vec![290_425],
            vec![108.5],
        )
        .unwrap(),
    ])
    .unwrap();
    let range = RangeQuery::new(150_000, 330_000, 15_000);
    let result = run(
        &source,
        r#"stdvar(label_replace(n, "job", "$2-$1", "inst", "(.*)"))"#,
        &range,
    );
    match result {
        Err(EngineError::Query(m)) => assert!(m.contains("same labelset"), "{m}"),
        other => panic!("expected a query error, got {other:?}"),
    }
}

#[test]
fn equal_label_sets_without_a_shared_timestamp_are_merged() {
    let source = MemorySeriesSource::try_new(vec![
        Series::new(&[("__name__", "o"), ("job", "a")], vec![0], vec![1.0]).unwrap(),
        Series::new(&[("__name__", "o"), ("job", "b")], vec![600_000], vec![2.0]).unwrap(),
    ])
    .unwrap();
    let range = RangeQuery::new(0, 600_000, 600_000);
    let rows = run(
        &source,
        r#"sum(label_replace(o, "job", "x", "job", ".*"))"#,
        &range,
    )
    .expect("disjoint samples merge");
    assert_eq!(rows, [vec![1.0, 2.0]]);
}

/// Upstream hands vector matching one merged `o{job="x"}`. Here it is two
/// rows, and matching must neither pair them with each other nor count them
/// as two series on the one side of `group_left`.
#[test]
fn vector_matching_sees_a_merged_label_set_as_one_series() {
    let source = MemorySeriesSource::try_new(vec![
        Series::new(&[("__name__", "o"), ("job", "a")], vec![0], vec![1.0]).unwrap(),
        Series::new(&[("__name__", "o"), ("job", "b")], vec![600_000], vec![2.0]).unwrap(),
        Series::new(
            &[("__name__", "p"), ("i", "1"), ("job", "x")],
            vec![0, 600_000],
            vec![10.0, 10.0],
        )
        .unwrap(),
        Series::new(
            &[("__name__", "p"), ("i", "2"), ("job", "x")],
            vec![0, 600_000],
            vec![10.0, 10.0],
        )
        .unwrap(),
    ])
    .unwrap();
    let range = RangeQuery::new(0, 600_000, 600_000);
    let merged = r#"label_replace(o, "job", "x", "job", ".*")"#;
    for (query, want) in [
        (format!("{merged} - {merged}"), vec![vec![0.0, 0.0]]),
        (
            format!("p * on(job) group_left {merged}"),
            vec![vec![10.0, 20.0], vec![10.0, 20.0]],
        ),
    ] {
        let rows = run(&source, &query, &range).unwrap_or_else(|e| panic!("{query}: {e:?}"));
        assert_eq!(rows, want, "{query}");
    }
}
