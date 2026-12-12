//! SQL kept in `.sql` files is often a template filled in before it runs. Placeholders are
//! swapped for one identifier so the rest still parses; a select list that names that
//! identifier depends on the template's values, so its columns are not known.

/// What every placeholder becomes.
pub(crate) const TEMPLATE_PLACEHOLDER: &str = "typedframes_template_value";

/// `text` with Jinja (`{{ x }}`, `{% ... %}`, `{# ... #}`), `${x}`, `{x}` and `%(x)s`
/// placeholders replaced: a value by [`TEMPLATE_PLACEHOLDER`], a tag or comment by nothing.
/// Empty, so that no columns are read, when the template shapes a select list.
pub(crate) fn neutralise_template(text: &str) -> String {
    // Columns a template may add, drop or rename cannot be read off the text.
    if shapes_select_list(text) {
        return String::new();
    }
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

// Tags that only choose among parts of the text; any other (`extends`, `include`, `import`,
// `macro`, `call`) brings in text the checker does not read.
const PLAIN_TAGS: &[&str] = &[
    "if", "elif", "else", "endif", "for", "endfor", "set", "endset",
];

// Whether what the template renders may choose its columns: a placeholder or tag in a comment
// (a value with a line break ends a `--` comment), a tag other than `PLAIN_TAGS`, or a select
// list (`SELECT` to the `FROM` at its own depth) holding a tag or a placeholder joined to a name
// or quote (`{{ prefix }}_tier`).
fn shapes_select_list(text: &str) -> bool {
    let Some(parts) = parts(text) else {
        return true;
    };
    let code = |at: usize| parts.get(at).is_some_and(|p| p.0 == Part::Code);
    let mut from = 0;
    while let Some(start) = find_word(text, "select", from, &code) {
        let depth = parts[start].1;
        let mut end = text.len();
        let mut at = start + 6;
        while at < text.len() {
            if parts[at].1 < depth {
                end = at;
                break;
            }
            match find_word(text, "from", at, &code) {
                Some(found) if parts[found].1 == depth => {
                    end = found;
                    break;
                }
                Some(found) => at = found + 4,
                None => break,
            }
        }
        if end > start + 6
            && text[start..end].contains(['{', '$', '%'])
            && shapes(&text[start..end])
        {
            return true;
        }
        from = start + 6;
    }
    false
}

#[derive(Clone, Copy, PartialEq)]
enum Part {
    Code,
    Quoted,
    Comment,
}

// What each byte of `text` is part of, and its bracket depth; `None` when a placeholder or tag
// sits in a comment or a tag is not one of `PLAIN_TAGS`.
fn parts(text: &str) -> Option<Vec<(Part, u32)>> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let (mut part, mut depth, mut at) = (Part::Code, 0u32, 0);
    let mut quote = 0u8;
    while at < bytes.len() {
        let b = bytes[at];
        if matches!(b, b'{' | b'$' | b'%') {
            if let Some((len, _)) = placeholder_at(&text[at..]) {
                if part == Part::Comment || !plain_tag(&text[at..at + len]) {
                    return None;
                }
                out.extend(std::iter::repeat_n((part, depth), len));
                at += len;
                continue;
            }
        }
        match (part, b) {
            (Part::Code, b'\'' | b'"' | b'`') => {
                quote = b;
                part = Part::Quoted;
            }
            (Part::Quoted, _) if b == quote => part = Part::Code,
            (Part::Code, b'-') if bytes.get(at + 1) == Some(&b'-') => {
                part = Part::Comment;
                quote = b'\n';
            }
            (Part::Code, b'/') if bytes.get(at + 1) == Some(&b'*') => {
                part = Part::Comment;
                quote = b'*';
            }
            (Part::Comment, b'\n') if quote == b'\n' => part = Part::Code,
            (Part::Comment, b'/') if quote == b'*' && at > 0 && bytes[at - 1] == b'*' => {
                part = Part::Code;
            }
            (Part::Code, b'(') => depth += 1,
            (Part::Code, b')') => depth = depth.saturating_sub(1),
            _ => {}
        }
        out.push((part, depth));
        at += 1;
    }
    Some(out)
}

fn plain_tag(placeholder: &str) -> bool {
    let Some(body) = placeholder.strip_prefix("{%") else {
        return true;
    };
    let word = body.trim_start_matches(['-', '+', ' ', '\t', '\n']);
    let word = word
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next();
    word.is_some_and(|w| PLAIN_TAGS.contains(&w))
}

fn shapes(list: &str) -> bool {
    let joined = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || "_\"'`]".contains(c));
    let mut rest = list;
    while let Some(start) = rest.find(['{', '$', '%']) {
        let tail = &rest[start..];
        match placeholder_at(tail) {
            Some(_) if tail.starts_with("{%") => return true,
            Some((len, true)) => {
                let before = rest[..start].chars().next_back();
                let after = tail[len..].chars().next();
                if joined(before) || joined(after) {
                    return true;
                }
                rest = &tail[len..];
            }
            Some((len, false)) => rest = &tail[len..],
            None => rest = &tail[1..],
        }
    }
    false
}

// Where `word` next stands alone, any case, in code at or after `from`.
fn find_word(text: &str, word: &str, from: usize, code: &dyn Fn(usize) -> bool) -> Option<usize> {
    let ident = |c: Option<&u8>| c.is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_');
    let bytes = text.as_bytes();
    let mut at = from;
    while at + word.len() <= bytes.len() {
        let end = at + word.len();
        let here = bytes[at..end].eq_ignore_ascii_case(word.as_bytes());
        if here && code(at) && (at == 0 || !ident(bytes.get(at - 1))) && !ident(bytes.get(end)) {
            return Some(at);
        }
        at += 1;
    }
    None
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

    #[test]
    fn test_should_give_no_select_list_where_the_template_shapes_it() {
        for sql in [
            "SELECT a, b{% if x %} AS c{% endif %} FROM t",
            "SELECT a, b{% include \"more.sql\" %} FROM t",
            "SELECT a, b AS {{ prefix }}_c FROM t",
            "SELECT a, b{{ more }} FROM t",
            "SELECT a, b -- {{ more }}\nFROM t",
            "SELECT a, b /* {{ more }} */ FROM t",
            "SELECT EXTRACT(YEAR FROM d) AS y, a{{ more }} FROM t",
            "SELECT (SELECT 1 FROM u) AS y, a{{ more }} FROM t",
            "{% extends \"base.sql\" %}SELECT a FROM t",
        ] {
            assert_eq!(neutralise_template(sql), "", "{sql}");
        }
    }

    #[test]
    fn test_should_keep_a_select_list_the_template_leaves_alone() {
        let out =
            neutralise_template("SELECT a, b FROM {{ schema }}.t {% if x %}WHERE a > 1{% endif %}");

        assert_eq!(
            out,
            "SELECT a, b FROM typedframes_template_value.t  WHERE a > 1 "
        );
    }
}
