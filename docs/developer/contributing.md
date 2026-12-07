# Contributing

## Change the docs with the code

When you change a keyword, a default or an output file, update the matching
page in the same commit.

| You changed | Update |
|---|---|
| A keyword or default | the table in `docs/user_guide/input/` |
| An equation | the page in `docs/user_guide/methodology/` |
| An output file | `docs/user_guide/outputs.md` |
| An error message | `docs/user_guide/troubleshooting.md` |
| An example input | nothing: the docs include `examples/` directly |

## Preview the docs

```bash
pip install -r requirements-docs.txt
mkdocs serve            # live preview at http://127.0.0.1:8000
mkdocs build --strict   # the same build as Read the Docs; fails on broken links
```

## Add a page

1. Create a Markdown file in `docs/`, for example `docs/tutorials/mos2.md`.
2. Add it to `nav:` in `mkdocs.yml`.
3. Run `mkdocs build --strict`.

## Add a keyword

Copy a row of the right table and fill in the four columns:
keyword, values, default, what it does.

## Include a file

To show a file from the source, include it instead of copying it:

```text
--8<-- "examples/hbn/CustomTB/pymex_tb.yaml"
```

Add `:1:8` after the file name to include lines 1 to 8 only.

## Writing style

- Write short sentences in plain English.
- Use the active voice: "PyMEX computes", not "is computed".
- Say what to do: "Set `kgrid` to …", not "It may be useful to …".
- Put one idea in each paragraph.
- Use tables for keywords and lists for steps.
- Keep equations out of headings.
- Link to the theory from the input pages, and back.

## Boxes

```text
!!! note "Title"
    Text, indented by four spaces.
```

Use `note` for extra facts, `tip` for advice, `warning` for traps, and
`??? failure` for a collapsible error message.
