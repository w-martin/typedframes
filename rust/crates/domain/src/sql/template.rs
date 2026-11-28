//! SQL kept in `.sql` files is often a template filled in before it runs. Placeholders are
//! swapped for one identifier so the rest still parses; a select list that names that
//! identifier depends on the template's values, so its columns are not known.

/// What every placeholder becomes.
pub(crate) const TEMPLATE_PLACEHOLDER: &str = "typedframes_template_value";

/// `text` with Jinja (`{{ x }}`, `{% ... %}`, `{# ... #}`), `${x}`, `{x}` and `%(x)s`
/// placeholders replaced: a value by [`TEMPLATE_PLACEHOLDER`], a tag or comment by nothing.
pub(crate) fn neutralise_template(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(['{', '$', '%']) {
        out.push_str(&rest[..start]);
        let tail = &rest[start..];
        match placeholder_at(tail) {
            Some((len, value)) => {
                if value {
                    out.push_str(TEMPLATE_PLACEHOLDER);
                } else {
                    out.push(' ');
                }
                rest = &tail[len..];
            }
            None => {
                let c = tail.chars().next().unwrap_or_default();
                out.push(c);
                rest = &tail[c.len_utf8()..];
            }
        }
    }
    out.push_str(rest);
    out
}

// The length of the placeholder `tail` starts with, and whether it stands for a value.
fn placeholder_at(tail: &str) -> Option<(usize, bool)> {
    let closed = |open: &str, close: &str, value: bool| {
        let body = tail.strip_prefix(open)?;
        let end = body.find(close)?;
        Some((open.len() + end + close.len(), value))
    };
    closed("{{", "}}", true)
        .or_else(|| closed("{%", "%}", false))
        .or_else(|| closed("{#", "#}", false))
        .or_else(|| closed("${", "}", true))
        .or_else(|| closed("%(", ")s", true))
        .or_else(|| {
            let (len, value) = closed("{", "}", true)?;
            let name = &tail[1..len - 1];
            name.chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '.')
                .then_some((len, value))
        })
}

/// Whether a column read from a parsed select list came from a placeholder.
pub(crate) fn is_placeholder_column(column: &str) -> bool {
    column.eq_ignore_ascii_case(TEMPLATE_PLACEHOLDER)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_replace_each_kind_of_placeholder() {
        let sql = "{# note #}SELECT a, b FROM {{ schema }}.t {% if x %}WHERE d > ${start} \
                   AND e = {flag} AND f = %(g)s{% endif %}";

        let out = neutralise_template(sql);

        assert_eq!(
            out,
            " SELECT a, b FROM typedframes_template_value.t  WHERE d > typedframes_template_value \
             AND e = typedframes_template_value AND f = typedframes_template_value "
        );
    }

    #[test]
    fn test_should_leave_plain_sql_and_json_braces_alone() {
        assert_eq!(
            neutralise_template("SELECT a FROM t WHERE x = '{\"k\": 1}' AND y % 2 = 0"),
            "SELECT a FROM t WHERE x = '{\"k\": 1}' AND y % 2 = 0"
        );
    }
}
