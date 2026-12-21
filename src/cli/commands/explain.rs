//! CLI adapter for the shared explain pipeline.

use crate::explain::{
    ExplainArgs, ExplainBody, ExplainOutput, answer_generic_blocking,
    answer_generic_without_vector_precondition_blocking,
};
use crate::indexing::IndexFacade;
use crate::io::ExitCode;

/// Run explain and render its structured response to stdout/stderr.
pub fn run(args: ExplainArgs, indexer: &IndexFacade) -> ExitCode {
    render_outcome(&args, answer_generic_blocking(&args, indexer))
}

/// Deterministic CLI fixture runner without the embeddings precondition.
#[doc(hidden)]
pub fn run_without_vector_precondition(args: ExplainArgs, indexer: &IndexFacade) -> ExitCode {
    render_outcome(
        &args,
        answer_generic_without_vector_precondition_blocking(&args, indexer),
    )
}

fn render_outcome(args: &ExplainArgs, outcome: Result<ExplainOutput, String>) -> ExitCode {
    match outcome {
        Err(detail) => {
            eprintln!("Error: {detail}");
            ExitCode::GeneralError
        }
        Ok(out) => {
            for note in &out.notes {
                eprintln!("{note}");
            }
            match out.body {
                ExplainBody::Json(body) => println!("{body}"),
                ExplainBody::Markdown(body) if args.plan_only => println!("{body}"),
                ExplainBody::Markdown(body) => print!("{body}"),
            }
            ExitCode::Success
        }
    }
}
