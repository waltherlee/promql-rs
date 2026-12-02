//! `evaluator.mergeSeriesWithSameLabelset` (`promql/engine.go`), which
//! `evalLabelReplace` and `evalLabelJoin` (`promql/functions.go`) run on
//! their result.
//!
//! Unlike the name-dropping checks that `labelset` postpones to the query
//! root, this one is not gated by delayed name removal. Left to the root, an
//! enclosing aggregation would already have summed the colliding rows.
//! Rows stay as they are: equal label sets with disjoint timestamps are
//! what upstream merges, and consumers treat equal label sets as one
//! series. Only the error is raised here.
//!
//! The check needs every row of a label set at once, so the node is a
//! pipeline breaker: it gathers its input into one partition and holds all
//! of it, under the memory pool, until the check has passed. The planner
//! leaves the node out where a row's label set here lacks a `__name__`
//! upstream still compares; see `Planned::name_dropped`.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::common::utils::memory::RecordBatchMemoryTracker;
use datafusion::common::{internal_err, DFSchema, DFSchemaRef, Result};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::MemoryConsumer;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion::logical_expr::{
    Expr, Extension, LogicalPlan, UserDefinedLogicalNode, UserDefinedLogicalNodeCore,
};
use datafusion::physical_expr::equivalence::ProjectionMapping;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::EmissionType;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, InputDistributionRequirements,
    Partitioning, PlanProperties, ReplaceChildrenOptions,
};
use datafusion::physical_planner::{ExtensionPlanner, PhysicalPlanner};
use futures::{stream, StreamExt, TryStreamExt};

use crate::error::EngineError;
use crate::labelset;
use crate::series::{BLOCK_END, BLOCK_START, LABELS, SAMPLES};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct MergeSeriesWithSameLabelset {
    input: LogicalPlan,
    schema: DFSchemaRef,
}

impl MergeSeriesWithSameLabelset {
    /// The output is the four canonical columns by name: the optimizer may
    /// push speculative columns into the input, and they must not leak out.
    fn try_new(input: LogicalPlan) -> Result<Self> {
        let fields = CANONICAL
            .into_iter()
            .map(|name| input.schema().field_with_unqualified_name(name).cloned())
            .collect::<Result<Vec<_>>>()?;
        let schema = Arc::new(DFSchema::from_unqualified_fields(
            fields.into(),
            input.schema().metadata().clone(),
        )?);
        Ok(Self { input, schema })
    }

    pub(crate) fn into_plan(input: LogicalPlan) -> Result<LogicalPlan> {
        Ok(LogicalPlan::Extension(Extension {
            node: Arc::new(Self::try_new(input)?),
        }))
    }
}

const CANONICAL: [&str; 4] = [LABELS, SAMPLES, BLOCK_START, BLOCK_END];

impl PartialOrd for MergeSeriesWithSameLabelset {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.input.partial_cmp(&other.input)
    }
}

impl UserDefinedLogicalNodeCore for MergeSeriesWithSameLabelset {
    fn name(&self) -> &str {
        "MergeSeriesWithSameLabelset"
    }
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.input]
    }
    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }
    fn expressions(&self) -> Vec<Expr> {
        Vec::new()
    }
    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "MergeSeriesWithSameLabelset")
    }
    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> Result<Self> {
        if !exprs.is_empty() || inputs.len() != 1 {
            return internal_err!(
                "MergeSeriesWithSameLabelset takes no expressions and exactly one input"
            );
        }
        Self::try_new(inputs.swap_remove(0))
    }
}

#[derive(Debug)]
pub(crate) struct MergeSeriesWithSameLabelsetPlanner;

#[async_trait]
impl ExtensionPlanner for MergeSeriesWithSameLabelsetPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        _session: &dyn Session,
        _planning_ctx: &PhysicalPlanningContext,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        if node
            .as_any()
            .downcast_ref::<MergeSeriesWithSameLabelset>()
            .is_none()
        {
            return Ok(None);
        }
        let [input] = physical_inputs else {
            return internal_err!("MergeSeriesWithSameLabelset requires one physical input");
        };
        Ok(Some(Arc::new(MergeSeriesWithSameLabelsetExec::try_new(
            Arc::clone(input),
        )?)))
    }
}

#[derive(Debug)]
pub(crate) struct MergeSeriesWithSameLabelsetExec {
    input: Arc<dyn ExecutionPlan>,
    properties: Arc<PlanProperties>,
    columns: Vec<usize>,
}

impl MergeSeriesWithSameLabelsetExec {
    fn try_new(input: Arc<dyn ExecutionPlan>) -> Result<Self> {
        let input_schema = input.schema();
        let columns = CANONICAL
            .into_iter()
            .map(|name| input_schema.index_of(name))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let schema = Arc::new(input_schema.project(&columns)?);
        // Batches leave in the order they arrived, so one input partition's
        // order holds here, and an aggregation above keeps streaming on the
        // block prefix. Several partitions are claimed unordered until
        // distribution enforcement merges them below this node and these
        // properties are recomputed over the merge.
        let eq_properties = if input.properties().partitioning.partition_count() == 1 {
            let mapping = ProjectionMapping::from_indices(&columns, &input_schema)?;
            input
                .properties()
                .eq_properties
                .project(&mapping, Arc::clone(&schema))
        } else {
            EquivalenceProperties::new(schema)
        };
        let properties = PlanProperties::new(
            eq_properties,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            input.properties().boundedness,
        )
        .into();
        Ok(Self {
            input,
            properties,
            columns,
        })
    }
}

impl DisplayAs for MergeSeriesWithSameLabelsetExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MergeSeriesWithSameLabelsetExec")
    }
}

impl ExecutionPlan for MergeSeriesWithSameLabelsetExec {
    fn name(&self) -> &str {
        "MergeSeriesWithSameLabelsetExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        InputDistributionRequirements::new(vec![Distribution::SinglePartition])
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions {
                children_properties: datafusion::physical_plan::ChildrenPropertiesMode::Recompute,
            },
        )
    }
    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children.try_into().map_err(|_| {
            DataFusionError::Internal(
                "MergeSeriesWithSameLabelsetExec takes exactly one child".into(),
            )
        })?;
        Ok(Arc::new(Self::try_new(input)?))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let mut input = self.input.execute(partition, Arc::clone(&context))?;
        let schema = Arc::clone(self.properties.eq_properties.schema());
        let columns = self.columns.clone();
        let reservation =
            MemoryConsumer::new(format!("MergeSeriesWithSameLabelsetExec[{partition}]"))
                .register(&context.runtime_env().memory_pool);
        let checked = async move {
            // Input batches can be slices of one buffer; each buffer is
            // reserved once, not once per slice.
            let mut held = RecordBatchMemoryTracker::new();
            let mut input_batches = Vec::new();
            while let Some(batch) = input.next().await {
                let batch = batch?.project(&columns)?;
                reservation.try_grow(held.count_batch(&batch))?;
                input_batches.push(batch);
            }
            let batches = labelset::reject_same_labelset(&input_batches)
                .map_err(|e: EngineError| DataFusionError::External(Box::new(e)))?;
            drop(input_batches);
            // Dropping empty rows can rebuild a batch, so the reservation
            // follows what is emitted and shrinks as it leaves.
            let mut held = RecordBatchMemoryTracker::new();
            reservation.resize(batches.iter().map(|b| held.count_batch(b)).sum());
            Ok::<_, DataFusionError>(stream::iter(batches).map(move |batch| {
                reservation.shrink(held.uncount_batch(&batch));
                Ok(batch)
            }))
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::once(checked).try_flatten(),
        )))
    }
}
