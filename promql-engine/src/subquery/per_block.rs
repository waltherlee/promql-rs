//! A subquery that each block of the store answers by itself, so that its
//! inner result is never held.
//!
//! A block of the store already holds what its steps read before its start.
//! If that also covers the subquery's range, the block holds every inner step
//! the windows of its outer steps read. [`SeriesEval`] then evaluates those
//! steps in each block, [`Lead`] of them before the block starts, and leaves
//! one row per series and block, which is the input the function over the
//! subquery wants. Steps near an edge are evaluated in both blocks: time is
//! paid for memory, up to [`MAX_LEAD_MS`].
//!
//! [`SeriesEval`]: crate::series_eval::SeriesEval

use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, RecordBatch, UInt64Array};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::Result;
use datafusion::error::DataFusionError;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{
    EquivalenceProperties, OrderingRequirements, PhysicalExpr, PhysicalSortExpr,
};
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
};
use futures::StreamExt;
use promql_parser::ast::{Expr, MatchOp, SubqueryExpr, VectorSelector};

use super::eval::{column, with_series_id, CANONICAL};
use crate::matcher::{effective_matchers, METRIC_NAME};
use crate::params::Params;
use crate::plan::{duration_ms, unwrap_arg};
use crate::range::Func;
use crate::series::{Block, BLOCK_START};
use crate::series_eval::exec::block_ordering;

#[cfg(test)]
mod tests;

/// The longest reach before a block that is evaluated again in every block.
///
/// The planner does not know how long the blocks are. This is the shortest
/// block Prometheus writes (`DefaultBlockDuration` in `tsdb/db.go`), and with
/// blocks no shorter than it, no more than half of the inner steps are
/// repeats. A longer range is collected instead.
pub(crate) const MAX_LEAD_MS: i64 = 2 * 60 * 60 * 1000;

/// The steps before its start that a block answers too. The evaluation then
/// moves its blocks by its offset, to where the steps are: the function over
/// the subquery reads the steps, and has to find its windows in the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Hash)]
pub(crate) struct Lead {
    pub(crate) ms: i64,
    /// Only the block that holds this time has the lead, and those before it
    /// answer nothing. Every step is then answered once, as [`EvalSubquery`]
    /// wants it if it collects them after all.
    ///
    /// [`EvalSubquery`]: super::eval::EvalSubquery
    pub(crate) first_block_ms: Option<i64>,
}

impl Lead {
    /// `block`, moved back to where its first step may be.
    pub(crate) fn widen(self, block: Block) -> Block {
        match self.first_block_ms {
            Some(first) if block.start_ms > first => return block,
            // A store may send blocks that end before the first outer window
            // does. The lead of the next one covers their steps too.
            Some(first) if block.end_ms <= first => {
                return Block {
                    start_ms: block.end_ms,
                    ..block
                }
            }
            _ => {}
        }
        Block {
            start_ms: block.start_ms.saturating_sub(self.ms),
            ..block
        }
    }

    /// The times of the steps at `offset_ms` that `block` answers.
    pub(crate) fn steps(block: Block, offset_ms: i64) -> Block {
        Block {
            start_ms: block.start_ms.saturating_add(offset_ms),
            end_ms: block.end_ms.saturating_add(offset_ms),
        }
    }
}

/// What the planner knows while it plans the inside of such a subquery.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PerBlock {
    /// The window ends of the first and the last outermost step, less every
    /// offset on the way in. The blocks have to cover these, and not the
    /// steps of the inner grid: it can end before the last outer step does,
    /// and no block would answer that step.
    first_ms: i64,
    last_ms: i64,
    /// The ranges of the subquery and of those around it.
    lead_ms: i64,
    /// Series that differ only in `__type__` or `__unit__` become one here.
    drops_metadata: bool,
    /// Set once the store's labels show that they do.
    pub(crate) collects: bool,
}

impl PerBlock {
    /// For the outermost subquery `sq`, read by the steps of `window`.
    /// `None` if it has to be collected.
    pub(crate) fn new(
        sq: &SubqueryExpr,
        window: &Params,
        delayed_name_removal: bool,
    ) -> Option<Self> {
        let chain = Chain::of(sq)?;
        let (first_ms, last_ms) = match window.at_ms {
            Some(at) => (at, at),
            None => {
                let steps = (window.end_ms - window.start_ms) / window.step_ms;
                (window.start_ms, window.start_ms + steps * window.step_ms)
            }
        };
        // One window end is in one block, and nothing is evaluated twice.
        if first_ms != last_ms && chain.lead_ms > MAX_LEAD_MS {
            return None;
        }
        let drops_metadata = chain.drops_metadata && !delayed_name_removal;
        if drops_metadata && !chain.one_name {
            return None;
        }
        Some(Self {
            first_ms,
            last_ms,
            lead_ms: 0,
            drops_metadata,
            collects: false,
        })
    }

    /// Inside a subquery with this range and offset.
    pub(crate) fn enter(self, range_ms: i64, offset_ms: i64) -> Self {
        Self {
            first_ms: self.first_ms.saturating_sub(offset_ms),
            last_ms: self.last_ms.saturating_sub(offset_ms),
            lead_ms: self.lead_ms.saturating_add(range_ms),
            ..self
        }
    }

    /// The start, the end and the window to ask the store for, for a
    /// selector that reads `read_ms` back from each step.
    pub(crate) fn select(&self, read_ms: i64, offset_ms: i64) -> (i64, i64, i64) {
        let window_ms = read_ms.saturating_add(self.lead_ms);
        (
            self.first_ms
                .saturating_sub(offset_ms)
                .saturating_sub(window_ms),
            self.last_ms.saturating_sub(offset_ms),
            window_ms,
        )
    }

    /// Looks at the labels of the selection. The store has been asked by
    /// then, and is not asked twice.
    pub(crate) fn observe(&mut self, label_names: &[String]) {
        self.collects = self.drops_metadata
            && label_names
                .iter()
                .any(|name| name != METRIC_NAME && crate::drop_name::is_metadata(name));
    }

    /// The lead of an evaluation inside, at `offset_ms`.
    pub(crate) fn lead(&self, offset_ms: i64) -> Lead {
        Lead {
            ms: self.lead_ms,
            first_block_ms: self
                .collects
                .then(|| self.first_ms.saturating_sub(offset_ms)),
        }
    }
}

/// A subquery whose inner expression maps each stored series to one series:
/// a selector, or range functions down to one.
struct Chain {
    /// The ranges of the subquery and of those inside it.
    lead_ms: i64,
    drops_metadata: bool,
    /// Every series has the same `__name__`.
    one_name: bool,
}

impl Chain {
    fn of(sq: &SubqueryExpr) -> Option<Self> {
        if sq.range_expr.is_some() || sq.step_expr.is_some() || sq.original_offset_expr.is_some() {
            return None;
        }
        // A value out of range is reported where the subquery is planned.
        let range_ms = duration_ms("the range", sq.range_secs).ok()?;
        let mut chain = Self::inside(&sq.expr)?;
        chain.lead_ms = chain.lead_ms.saturating_add(range_ms);
        Some(chain)
    }

    fn inside(expr: &Expr) -> Option<Self> {
        let call = match unwrap_arg(expr) {
            Expr::VectorSelector(vs) => return Self::selector(vs),
            Expr::Call(call) => call,
            _ => return None,
        };
        let (arg, drops) = match call.func.name.as_str() {
            "predict_linear" => (call.args.first()?, true),
            "quantile_over_time" => (call.args.get(1)?, true),
            name => (call.args.first()?, Func::parse(name)?.drops_metric_name()),
        };
        let mut chain = match unwrap_arg(arg) {
            Expr::MatrixSelector(ms) => match ms.vector_selector.as_ref() {
                Expr::VectorSelector(vs) => Self::selector(vs)?,
                _ => return None,
            },
            // Under `@` all steps read one window, which one block answers.
            // The outer steps of the other blocks would not find them.
            Expr::Subquery(sq) if sq.timestamp.is_none() && sq.start_or_end.is_none() => {
                Self::of(sq)?
            }
            _ => return None,
        };
        chain.drops_metadata |= drops;
        Some(chain)
    }

    fn selector(vs: &VectorSelector) -> Option<Self> {
        // `@` as above. The reach of `anchored` and `smoothed` moves the
        // block that answers a step.
        if vs.timestamp.is_some() || vs.start_or_end.is_some() || vs.anchored || vs.smoothed {
            return None;
        }
        Some(Self {
            lead_ms: 0,
            drops_metadata: false,
            one_name: effective_matchers(vs)
                .iter()
                .any(|m| m.name == METRIC_NAME && m.op == MatchOp::Equal),
        })
    }
}

/// [`EvalSubquery`](super::eval::EvalSubquery) for an inner result with one
/// row per series and block: gives each row an ID. Holds no batch back and keeps
/// the partitions.
#[derive(Debug)]
pub(crate) struct EvalSubqueryPerBlockExec {
    input: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl EvalSubqueryPerBlockExec {
    pub(crate) fn try_new(input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let schema = Arc::new(with_series_id(&input.schema())?);
        let ordering = [PhysicalSortExpr::new_default(Arc::new(
            Column::new_with_schema(BLOCK_START, &schema)?,
        ))];
        let inner = input.properties();
        let properties = PlanProperties::new(
            EquivalenceProperties::new_with_orderings(schema, [ordering]),
            Partitioning::UnknownPartitioning(inner.partitioning.partition_count()),
            inner.emission_type,
            inner.boundedness,
        )
        .with_scheduling_type(inner.scheduling_type)
        .into();
        Ok(Self {
            input,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for EvalSubqueryPerBlockExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EvalSubqueryPerBlockExec")
    }
}

impl ExecutionPlan for EvalSubqueryPerBlockExec {
    fn name(&self) -> &str {
        "EvalSubqueryPerBlockExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        vec![Some(block_ordering(&self.input.schema()))]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        // Rows of one block may not come after those of the next.
        vec![false]
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children.try_into().map_err(|_| {
            DataFusionError::Internal("EvalSubqueryPerBlockExec takes exactly one child".into())
        })?;
        Ok(Arc::new(Self::try_new(input)?))
    }
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let schema = self.schema();
        let baseline = BaselineMetrics::new(&self.metrics, partition);
        let mut rows = 0;
        let out = Arc::clone(&schema);
        let batches = input.map(move |batch| {
            let _timer = baseline.elapsed_compute().timer();
            let batch = batch?;
            // No two rows are one series of one block, so a row number tells
            // the reader where a series ends, which is all it asks of an ID.
            let ids = UInt64Array::from_iter_values(rows..rows + batch.num_rows() as u64);
            rows += batch.num_rows() as u64;
            baseline.record_output(batch.num_rows());
            let mut columns: Vec<ArrayRef> = CANONICAL
                .into_iter()
                .map(|name| Arc::clone(column(&batch, name)))
                .collect();
            columns.push(Arc::new(ids));
            Ok(RecordBatch::try_new(Arc::clone(&out), columns)?)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
    }
}
