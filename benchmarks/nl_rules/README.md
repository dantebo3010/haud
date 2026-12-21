# English rule paraphrases (issue #7)

Hand-written English safety rules, each with the ASP denials it is meant to
become, for measuring how well haud's English-to-ASP translation copes with
phrasing it was not written for.

- `sealed.jsonl`: 100 rules, frozen in the commit that added this directory,
  before any translator was run on them. Never used to change templates or
  prompts.
- `dev.jsonl`: 20 rules for developing and checking the scorer, templates or
  prompts.

One JSON object per line: `id`, `domain`, `kind`, `text` and `asp` (the
intended denials; an empty list means the rule cannot be said with the
domain's vocabulary, so the right outcome is no rule).

Domains (the vocabulary a translator is given):

- `warehouse`: the WarehouseSafe world, robots `r1..r3`, locations
  `depot, a, b, c, d`, packages `p1..p4`; `at/2`, `pkgat/2`,
  `carrying/2`, `free/1`.
- `grid`: a 6x6 grid robot, `at((X,Y))` for cells `(0,0)..(5,5)`,
  `carrying/1` for packages `p1, p2`, `battery/1` for levels `0..5`.

Kinds cover rules the templates were written for (`never_enter`,
`never_carry`, `cell`, `battery`) in new words, and rules they cannot express
(package placement, stay-at, same place, conditions, several rules in one
sentence, `inexpressible`).
