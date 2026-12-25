//! Docs adapter: admission and substantiation.

/// Docs are admitted exactly when they qualify as an answer: store-verified
/// or a heading hit grounding every required atom. Reuses the native
/// `qualifies` rule so live grep and the generic admission agree.
#[must_use]
pub fn admits_doc(section: &crate::explain::docs::DocSection, terms: &[String]) -> bool {
    crate::explain::docs::admits_section_policy(
        section.coverage,
        section.heading_hit,
        section.heading_focus,
        section.store_verified,
        terms,
    )
}

/// Adapter admission with the optional gated structural expansion path.
#[must_use]
pub fn admits_doc_with_expansion(
    section: &crate::explain::docs::DocSection,
    terms: &[String],
    expansion_enabled: bool,
) -> bool {
    crate::explain::docs::admits_section_policy_with_expansion(section, terms, expansion_enabled)
}

/// Docs admission adapter: store-verified or term-naming sections qualify.
pub struct CodannaDocsAdmission {
    terms: Vec<String>,
    document_path: bool,
    explain_section_expansion: bool,
}

impl CodannaDocsAdmission {
    /// Build with caller-declared subject terms.
    #[must_use]
    pub fn new(terms: Vec<String>) -> Self {
        Self {
            terms,
            document_path: false,
            explain_section_expansion: false,
        }
    }

    pub(crate) fn for_document_path(mut self, document_path: bool) -> Self {
        self.document_path = document_path;
        self
    }

    /// Enable the gated structural admission expansion path.
    pub(crate) fn with_section_expansion(mut self, expansion_enabled: bool) -> Self {
        self.explain_section_expansion = expansion_enabled;
        self
    }
}

impl fluent_grounding::grounded::DocsAdmissionPolicy for CodannaDocsAdmission {
    fn qualifies(&self, doc: &fluent_grounding::grounded::DocRecord) -> bool {
        // Reuses the native qualification over scored fields carried in the
        // typed payload so docs-only substantiation twins serving bytes.
        // Purpose payloads carry the same scored shape under their own
        // variant; unreviewed purpose metadata qualifies only on the
        // heading-plus-coverage bar, never on freshness alone.
        if let Some(payload) =
            crate::explain::adapter::payload::CodannaPayloadCodec::decode_doc(&doc.payload)
        {
            if self.document_path || payload.store_verified {
                return true;
            }
            if !self.explain_section_expansion {
                return crate::explain::docs::admits_section_policy(
                    payload.coverage,
                    payload.heading_hit,
                    payload.heading_focus,
                    payload.store_verified,
                    &self.terms,
                );
            }
            let Some(section) =
                crate::explain::adapter::payload::CodannaPayloadCodec::doc_section_for_record(doc)
            else {
                return false;
            };
            return crate::explain::docs::admits_section_policy_with_expansion(
                &section,
                &self.terms,
                true,
            );
        }
        let Some(payload) =
            crate::explain::adapter::payload::CodannaPayloadCodec::decode_purpose(&doc.payload)
        else {
            return false;
        };
        if self.document_path {
            return true;
        }
        let need = self.terms.len().max(1);
        payload.heading_hit && payload.coverage >= need
    }
}
