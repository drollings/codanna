//! Renderer adapter: JSON/Markdown twins over the same answer.

use fluent_grounding::grounded::{GroundedAnswer, RenderFormat};

/// Render a generic answer in both formats; twins must agree on facts.
#[must_use]
pub fn render_twins(answer: &GroundedAnswer) -> (String, String) {
    let renderer = fluent_grounding::grounded::DefaultRenderer;
    use fluent_grounding::grounded::Renderer;
    let json = renderer
        .render_answer(answer, RenderFormat::Json)
        .unwrap_or_else(|_| "{}".to_string());
    let markdown = renderer
        .render_answer(answer, RenderFormat::Markdown)
        .unwrap_or_default();
    (json, markdown)
}

/// Render a plan in both formats for twin comparison.
#[must_use]
pub fn render_plan_twins(plan: &fluent_grounding::grounded::Plan) -> (String, String) {
    (
        fluent_grounding::grounded::render_plan_json(plan).unwrap_or_else(|_| "{}".to_string()),
        fluent_grounding::grounded::render_plan_text(plan),
    )
}

/// Map a generic plan onto the native `ExplainPlan` fields.
#[must_use]
pub fn native_plan(
    plan: &fluent_grounding::grounded::Plan,
) -> crate::cli::commands::explain::plan::ExplainPlan {
    crate::cli::commands::explain::plan::ExplainPlan {
        query: plan.query.clone(),
        intent: plan.route.clone(),
        confidence: plan.confidence as f32,
        subject: plan.terms.clone(),
        planned_searches: plan
            .lookups
            .iter()
            .map(|lookup| lookup.name.clone())
            .collect(),
    }
}

/// Render a generic plan as the native `ExplainPlan` JSON/text twins.
///
/// Maps route back to intent, terms to subject, and lookup names to planned
/// searches, then reuses the native renderers so bytes stay identical.
#[must_use]
pub fn render_native_plan_twins(plan: &fluent_grounding::grounded::Plan) -> (String, String) {
    let native = native_plan(plan);
    render_native_plan_twins_from(&native)
}

/// Render with explicit presentation searches; the executable generic plan
/// may carry one composite acquisition lookup while advertised searches stay
/// presentation facts.
#[must_use]
pub fn render_native_plan_twins_with_searches(
    plan: &fluent_grounding::grounded::Plan,
    planned_searches: &[String],
) -> (String, String) {
    let native = crate::cli::commands::explain::plan::ExplainPlan {
        query: plan.query.clone(),
        intent: plan.route.clone(),
        confidence: plan.confidence as f32,
        subject: plan.terms.clone(),
        planned_searches: planned_searches.to_vec(),
    };
    render_native_plan_twins_from(&native)
}

fn render_native_plan_twins_from(
    native: &crate::cli::commands::explain::plan::ExplainPlan,
) -> (String, String) {
    let json = crate::cli::commands::explain::plan::render_json(native).to_string();
    let text = crate::cli::commands::explain::plan::render_text(native);
    (json, text)
}

/// Renderer adapter over the generic default twins (serving parity).
pub struct CodannaRenderer;

impl fluent_grounding::grounded::Renderer for CodannaRenderer {
    fn render_answer(
        &self,
        answer: &fluent_grounding::grounded::GroundedAnswer,
        format: fluent_grounding::grounded::RenderFormat,
    ) -> Result<String, fluent_grounding::grounded::RenderError> {
        fluent_grounding::grounded::DefaultRenderer.render_answer(answer, format)
    }

    fn render_plan(
        &self,
        plan: &fluent_grounding::grounded::Plan,
        format: fluent_grounding::grounded::RenderFormat,
    ) -> Result<String, fluent_grounding::grounded::RenderError> {
        fluent_grounding::grounded::DefaultRenderer.render_plan(plan, format)
    }
}
