# Website Agent Guidelines

This file defines how future agents should write, revise, and publish articles for this GitHub Pages site.

## Core Style

- All published technical article content must be in English by default.
- Exception: the `life.html`, `mind.html`, `life/`, `cognition.html`, and `cognition/` pages form an intentionally Chinese-language “生活记录” section for daily life and personal reflection.
- Outside academic/technical article content, default all public-facing site text to Chinese, including lifestyle pages, personal notes, captions, section labels, and newly added interface copy.
- Keep a consistent academic and technical style across articles: restrained, clear, reproducible, and not promotional.
- Keep titles compact and consistent with the existing pattern:
  - Series articles: `DVR VII: Excited-Ground Kubo Population Correlation`
  - Standalone articles: short technical title without decorative wording.
- Keep typography and layout consistent with the current site. Do not introduce article-specific fonts, oversized headings, bright palettes, or decorative layouts unless the whole site style is intentionally revised.
- Use the existing HTML article structure: header metadata, `series-nav` when applicable, lead paragraph, clear `h2` sections, figures with captions, code links, and footer navigation.

## 生活记录 Section

- The “生活记录” section is a Chinese-language public section for recording daily life. Its modules include “精神世界”, “日常”, “反思”, “认知”, “感情”, “与人”, “出游”, “美食”, “探索未知”, “Skill”, “正反馈”, “回忆”, “社论”, “阅读”, “梦与创造”, “Coffee Talk”, and “和 GPT 的深度聊天”.
- Treat `life.html` as the section landing page. Treat `mind.html` as the “精神世界” module, not as a separate top-level site category. Put additional lifestyle module pages under `life/`.
- When publishing any new life-note page, update the hand-maintained “最新十篇” list in `life.html` so it contains the newest ten life records in reverse chronological order.
- When adding the first note to an empty module, replace its placeholder with an `archive-list` under “记录索引”. Locate that heading explicitly so new records do not enter a separate pinned list.
- When removing pinned lists, move entries found only there into the module's formal “记录索引” in date order before removing the pinned section. Preserve existing article URLs and check that every former pinned article remains reachable.
- Notes from the “不断更新” source folder should update their existing canonical pages when available. Preserve the original publication date and show the latest update date in metadata; create a new page only for a new note.
- Do not force this section into the technical-article requirements for benchmark results, code links, or reproducible computational workflows.
- Keep agent-authored introductions, summaries, and interface copy restrained, sincere, precise, and non-performative. This style guidance does not authorize editing, toning down, or summarizing the user's own life-note text; for user-authored notes, the preservation rules under “Editing Existing Articles” take priority.
- Future notes in this section should stay in Chinese unless the user explicitly asks for bilingual or English text.
- When importing daily-record folders, normally read every non-dream note, correct only clear typographical errors, and choose a compact title that reflects the actual content. Do not extend typo correction into stylistic rewriting.
- Check source hashes when the same life note appears in multiple dated folders. Publish byte-identical copies once, record all source paths privately, and report which date was used without changing the source files.
- For an update through a dated daily-record folder, check intervening dates since the last synchronized date as well as the endpoint folder. Build one source inventory and compare existing pages before importing; preserve earlier explicit edits to titles, pins, media, and lyrics.
- A request not to inspect TXT content applies only to notes under “梦与创造” unless the user explicitly broadens it. For those dream notes, perform a blind mechanical conversion without displaying or reviewing the body, and use a neutral date-based title.
- Daily-life notes should normally preserve: date, module, one concrete public-safe fact, one real feeling or observation, and one judgment or question that can be revisited later.
- Every published life-note article should have a compact, specific title, preferably in the form `YYYY.MM.DD 具体主题`. Do not leave article titles as generic module names such as “每日记录” or “精神状态”; keep module names in section labels, indexes, or metadata instead.
- Reading has its own module at `life/reading.html`, linked from `life.html`. Put reading notes, bookshelves and book-series directories there. The art-review index groups music, film and other entries under `data-art-category`; keep links to the reading module and former reading anchors usable. Repeated notes on one book belong to a reading series (`data-reading-series`), ordered by reading progress; update every part's previous/next links and complete series directory while preserving original bodies, titles and canonical URLs. List each note only once in latest-ten.
- Maintain the reading bookshelf in the reading module from explicit source evidence. Mark a book as finished only when the notes say so; otherwise show the latest documented reading progress. Link to canonical notes or series anchors, keep film reviews out of the book list, and do not invent titles from ambiguous mentions. A series chapter range describes documented notes, not a claim that every intervening chapter has its own summary.
- Preserve public-site safety especially carefully here. The user has explicitly confirmed that life-note material submitted through their daily-record directories is approved for verbatim public publication, including personal incidents, health or emotional details, and contextual references to other people; do not repeatedly request confirmation or silently anonymize, generalize, or rewrite it. Credentials, secrets, and direct personal identifiers must not be published.
- For “感情” and other relationship notes, explicit confirmation is required before publishing another person's identifiable private words. Do not automatically generalize or rewrite the passage. The user's own words may be published verbatim when the user explicitly submits or confirms them for publication.

## Fixed song display template

- All future song showcases in the Chinese life section use `scripts/templates/song-display.html`, extracted from `life/art-photograph-2026-10-29.html`. This is the user's fixed default, including songs submitted under 艺术评论. Change its visual direction only when explicitly requested.
- Preserve the full-page cream-toned composition: large vinyl record and song metadata, unframed scrolling lyrics, a real audio-driven spectrum spanning the stage, compact playback controls, and the original note, credits, and per-page comments below. Keep responsive layout, reduced motion, native audio controls, and complete static lyrics as fallbacks.
- Render new standalone HTML with `scripts/new-song-page.py` and reuse `assets/css/music-visualizer.css` / `assets/js/music-visualizer.js`. This is an authoring helper, not a site build dependency. See `scripts/templates/README.md` for the input format and publication checklist.
- Supply each song's title, performer, actual duration, inspected audio format, original lyrics, note, and credits separately. Playback labels and duration fallbacks must come from that page, never from Photograph. Use only a matching real lyric time axis; without one, keep static lyrics and do not invent timings. Retain shared timestamps in one cue.
- When a submitted song lacks a separate lyric file, handle lyrics, matching cue acquisition, and the real spectrum autonomously using the supplied recording and attributable sources. Do not ask the user to prepare routine playback materials; check the recording version and duration, preserve source provenance, and disclose any timing uncertainty in the existing adjustment area.
- `life/playlist.html` is the public song collection, linked from the life landing page. Add every new published playable song to its static track rows with the correct title, performer, canonical page, media URL, duration, and date; update its count and first-player fallback when needed. Preserve original media and song-page URLs. The playlist is a module landing page, so exclude it from both Giscus article detection and random-life-note selection, and do not put it in “最新十篇”.
- Preserve the Photograph reference's existing title, note, lyrics, timing JSON, 4:16 trimmed media, media URL version, and page pathname. Do not copy its song-specific information into another showcase. Follow the normal life-note index, latest-ten, sitemap, privacy, browser, and publication checks for every new song page.
- Serve generated previews at their intended `life/` pathname during browser QA so pathname-based comments and navigation are exercised. Run visual detectors on rendered HTML with resolved asset URLs; unresolved template placeholders cannot provide a valid stylesheet or typography audit.

## Public-Site Safety

- Treat the website as fully public. Do not publish private local filesystem paths, absolute machine paths, usernames, email addresses beyond the intentional public contact already in the site chrome, account names, tokens, API keys, internal URLs, or other personal information.
- Article text, captions, code snippets, and linked example scripts must avoid machine-specific paths such as local workspace directories. Use repository-relative paths, published URLs, or generic placeholders when a path is necessary.
- Before publishing, scan new article text and code blocks for private paths, personal identifiers, raw terminal prompts, environment dumps, and accidental credentials.
- Credential scans must inspect the matched token and nearby context before reporting a leak. Do not treat ordinary page slugs such as `sk-list-...` as API keys merely because they begin with `sk-`; use a sufficiently specific secret pattern and separately verify every hit.
- Private-path scans must distinguish Windows drive prefixes from URL schemes. A bare drive-letter pattern can falsely match `s:/` inside `https://`; use an appropriate token boundary and inspect each match before blocking publication.
- A user's explicit approval to publish their own display nickname permits preserving that nickname verbatim. Distinguish an approved display nickname from a login ID, contact identifier, or credential; do not repeatedly ask about the same approved nickname.

## Article Shape

Each article should be useful and self-contained. It may be moderately long when needed, but the length should clarify the science or workflow rather than reproduce raw source material.

Every article should normally contain:

1. Background: what problem the note addresses and why it matters.
2. Principle: the central mathematical, physical, or computational idea.
3. Workflow: how the calculation or method is actually carried out.
4. Result: at least one staged result, benchmark, diagnostic, or test.
5. Code: links to the executable or source files used in the note.

The background, principle, and workflow sections should be explicit enough that a reader can understand the motivation, the governing idea, and the successful computational path without needing private notes or trial logs.

For each benchmark, describe the workflow actually used by its runner: preparation and sampling weights, parameter conventions, propagation and output cadence, nuclear feedback, observable basis, and estimator normalization. A final window filter alone must not be presented as a complete window-sampled method; prescribed nuclear paths and coupled trajectories test different claims.

Articles are not lab notebooks or experiment reports. Do not include tuning history, failed attempts, debugging records, environment mishaps, or chronological error logs unless they are essential to a scientific conclusion. Present a cleaned, complete, successful path with the final choices and enough rationale to reproduce it.

Avoid purely theoretical articles with no result. If the source material is theoretical, add a minimal benchmark, numerical check, derivation check, or reproducible toy example.

## Equations And Figures

- Do not publish equations or explanatory text as screenshots.
- Long inline MathJax formulas can overflow the whole mobile page even when every display block is contained and there are no MathJax errors. Inspect paragraph widths as well; move lengthy identities into scrollable display blocks and recheck with derivation disclosures expanded.
- Include 320px in mobile checks and inspect MathJax assistive MathML when tracing overflow; hidden accessibility content can also increase document width. Hide sticky site chrome only for isolated figure screenshots, then restore it for ordinary page checks.
- For interactive scientific figures, verify real control changes as well as the initial drawing, including complex observable conventions and an independent numerical control. Compact result tables must explicitly override inherited technical-table minimum widths; audit the complete widget and document width on mobile.
- Wrap wide technical tables in the existing `table-scroll` class, not an unstyled new wrapper. During mobile QA, expand derivation disclosures and verify document width as well as MathJax errors; internal formula/table scrolling is acceptable, whole-page horizontal overflow is not.
- Convert equations to MathJax/LaTeX text inside the HTML article.
- Figures should show actual numerical, conceptual, or workflow results, not decorative filler.
- For HefeiNAMD articles, prefer the authors' official tutorial/example results. Do not invent toy-model figures merely to meet the result requirement. When using official results, cite the exact source, preserve the original figure, distinguish displayed results from a new reproduction, and check packaged inputs against the tutorial's illustrative parameters.
- In browser QA, trigger lazy-loaded figures by scrolling them into view or setting their loading attribute to eager before awaiting image decoding. Awaiting decode on offscreen lazy images can leave the audit pending without checking any figures.
- For embedded local video, use a responsive native player with controls and inline mobile playback. Validate actual playback, audio-track presence, seeking, MIME type, and published asset bytes; a rendered player alone does not prove the media works.
- Inspect MP4 tracks before choosing the player: an MP4 can contain only audio. Use an audio player for audio-only MP4 files, preserve the original bytes, and verify decoded audio and seeking instead of requiring nonzero video dimensions.
- Determine media containers and codecs from the actual file, not its extension: a file named `.mp3` may contain AAC/MP4. Publish an unchanged byte copy with the matching extension and MIME type, and keep the original source intact.
- Music visualizers must use real audio analysis and retain native playback when Web Audio cannot start. Check resume failures before an analyser exists, pause/background animation shutdown, reduced motion, and no-JavaScript fallback. Keep lyric lines sharing a timestamp in one cue; do not invent evenly spaced timings. For native-control browser tests, use stable locator clicks rather than viewport coordinates captured during smooth scrolling.
- When the user requests a whole-page artistic composition, integrate the elements at that scale instead of boxing each widget separately; scope the theme to the requested page and keep comments reachable below. Custom playback controls must resume an existing AudioContext independently of visual-effect toggles; test suspension followed by playback with effects off.
- For tail-only audio cuts, keep the original source, verify that the retained decoded audio and lyric timings are unchanged, update duration fallbacks, and version the player media URL so a cached full-length file is not reused.
- Every figure must have a precise caption explaining:
  - what the axes mean,
  - what each curve/color/line style represents,
  - what units or scaling factors are used,
  - what conclusion the reader should draw.
- If a supplied figure contains UI overlays, cropping artifacts, or irrelevant marks, clean it before publishing when this can be done without changing the data.
- After regenerating or replacing figures, check captions against the actual rendered colors, line styles, markers, uncertainty ranges, and tolerance guides; remove descriptions of features absent from the final images.
- Verify the MIME type and image signature of downloaded paper figures; a browser-challenge HTML response is not an image even if its URL ends in `.jpg` or `.png`. When original images are unavailable, use explicitly reported scalar results with attribution and label any new artwork as a summary; do not reconstruct unreported trajectory curves or claim an unchanged figure reproduction.

## Code Links

- All code used by an article must be linked inside the article.
- Prefer compact, executable scripts under `assets/code/` for published examples.
- When publishing code copied from another repository, test it from the website repository context. Vendor or document the minimal reusable dependencies instead of assuming the source repository package remains importable.
- Keep raw notebooks, PDFs, drafts, and large binary files in `articles/`; this folder is ignored by git and should not be published wholesale.
- Do not publish huge dumps such as `.npz`, cache folders, or notebook outputs unless they are intentionally cleaned, documented, and small enough for GitHub Pages.
- When adapting code from a notebook, make a clean script that can run from the repository root or from its own path.

## Series Logic

- Articles in the same series must progress step by step. Avoid logical jumps.
- The first article of a new technical series must establish why the series exists before entering taxonomy or formalism: introduce the scientific background, the motivating confusion or source, the questions the series will answer, and a compact roadmap. Use a more narrative opening than a standalone methods note while keeping claims precise.
- Do not force a synthetic benchmark, figure, or code attachment into a conceptual series opener when it interrupts the narrative. A concrete comparison framework or validation checklist can provide the required practical result when that better serves the article's purpose.
- Each series article should briefly say how it depends on previous parts and what new idea it adds.
- Before drafting a technical article, inspect the site-wide article index and the relevant existing article bodies, including other series. Map planned derivations to their existing homes. Prefer a brief equation recall, notation/assumption alignment, and a nearby link over rederiving established material. Retain genuinely new steps and benchmarks; if an older foundation lacks necessary derivation steps, propose consolidating them there rather than silently discarding them. Do not conflate related but different objects (for example ordinary versus Kubo flux-side correlations, or classical versus centroid PMFs). A request to audit duplication does not by itself authorize rewriting or republishing article bodies.
- For the chemical-reaction computation series, follow historically important questions and explorations without assuming a predetermined endpoint such as NEO or a particular paper. Distinguish overlapping historical strands from a single succession of methods.
- In trajectory-versus-quantum benchmarks, match the Hamiltonian, initial ensemble, and measured outcomes. Check that outgoing channels have separated, report sampling uncertainty separately from discretization error, and scope any use of “exact” to the model and convergence tests actually performed.
- For free-energy benchmarks, distinguish equilibrium reweighting from physical kinetics; do not label Monte Carlo sweeps or biased-trajectory time as reaction time. Separate histogram-bin effects from sampling noise, leave unsupported bins undefined, and label independent-run spread distinctly from uncertainty in the mean.
- For quantum-nuclear rate benchmarks, distinguish ring-polymer discretization convergence from semiclassical or dynamical approximation error. Imaginary-time beads are not real-time snapshots; equilibrium PIMD, a stationary instanton with its prefactor, and RPMD propagation are distinct calculations. Label analytic-path discretization tests as such, and test approximation validity near crossover rather than assuming more beads make the rate exact.
- In method explanations, connect each intermediate quantity back to the requested observable before introducing another representation. A dominant exponent or stationary path alone is not a rate; identify the missing fluctuation/prefactor and reactant normalization. A DVR benchmark must actually construct and solve the discretized quantum problem; an analytic reference is a separate validation, not a relabeled DVR result. Recheck plateau windows, state cutoffs, and finite-box/grid effects whenever extending a benchmark to lower temperatures.
- Update every article in the series when adding a new part:
  - top `series-nav`,
  - bottom `DVR series map`,
  - any text that incorrectly calls an older part the endpoint.
- At the end of each series article, include links to all parts in the same series.

## Editing Existing Articles

- Preserve the existing site tone and structure unless the user explicitly asks for a redesign.
- For text personally submitted by the user for publication on the site, preserve the original wording unless the user explicitly asks for rewriting. For Chinese life notes, do not rewrite, paraphrase, tone down, summarize, or silently correct wording, grammar, or typos unless the user explicitly requests it. Emotional intensity, intimacy, bluntness, or an unpolished style is not by itself a reason to edit the text.
- If a specific passage appears to create a genuine legal, ethical, or public-safety issue, identify the exact passage and ask the user before changing it; do not silently replace it with a paraphrase. Credentials and direct personal identifiers must never be published.
- Except for user-authored life notes governed by the preceding rules, do not simply paste raw source notes into a technical article. Rewrite, compress, and organize them.
- Remove duplicated derivations, unclear commentary, and irrelevant implementation details.
- Keep technical claims grounded in the supplied source files, papers, code, or generated results.
- For permanent source-code citations, pin the commit and derive line numbers from the original source's LF-separated lines. Web extractors may renumber or omit lines; their displayed line numbers are not reliable GitHub anchors.
- When the user specifies an ordered scientific argument and chapter structure, map each requested question to its section before rewriting and verify that order after editing. Keep the required assumptions and intermediate derivations visible; a generic theory catalogue or FAQ is not a substitute for the requested chain.
- Distinguish separate articles from chapters within one article. When the user asks for multiple articles, give each its own page, title, metadata and contents, repair cross-article references, and update every series navigation and index entry.
- If formulas are OCRed from screenshots or PDFs, verify them against source LaTeX or code when possible.

## Publishing Workflow

Generated CSV, JSON, and SVG intended for Git publication must use explicit LF
line endings on Windows. Check actual saved bytes before staging. Capture
validation output and print only a bounded summary on failure; do not flood the
terminal with a generated SVG or a full list of identical CRLF warnings.
Normalize trailing line whitespace in Matplotlib SVG output before staging,
and capture both staged and working-tree diff checks before printing results.

Before committing or pushing article changes:

Deployment verification must distinguish transport failures from stale published content. Use the host's working network/proxy route, preserve per-file results, and retry only failed or mismatched assets while retaining verified hashes.

When concurrent tasks edit a shared index or sitemap, preserve their working-tree changes and stage only the current task's entries from its recorded base. Validate the staged publication bytes separately from the merged working tree; an explicit filename list alone does not isolate unrelated changes within the same file.

1. Confirm that technical articles are English-only; the `life.html`, `mind.html`, `life/`, `cognition.html`, and `cognition/` pages are the explicit Chinese-language exceptions.
2. Confirm that no absolute local paths, private personal information, credentials, or raw private environment details appear in published article text, captions, or code snippets.
3. Check that all local links and image paths resolve.
4. Run any compact scripts linked from the article when feasible.
5. Verify that each article has at least one result, benchmark, or diagnostic.
6. Update `index.html` and `sitemap.xml` when adding a new published page. Update `README.md` only when general project documentation changes; do not maintain a file-tree inventory or list individual published articles and life notes there.
7. Check desktop and mobile layout for long titles, formulas, figures, and code blocks.
8. Commit with a clear message and push to `origin/main` after validation by default, unless the user explicitly asks to keep the change local or not to publish.

## Site Boundaries

- “认知” is a module of “生活记录” linked from `life.html`. Keep `cognition.html` and `cognition/` URLs stable, highlight 生活记录 in the main navigation, and add only new notes written for these subjects. Include individual notes in latest-ten, random selection and pathname-based Giscus discussions. Exclude the module and subject indexes. Keep technical archives separate.
- Check shared navigation changes on both full headers with a menu button and compact headers with inline links only. Collapse only menus that have an opener. Preserve the dedicated song headers.
- Individual pages under `posts/` and individual life-note pages under `life/` and `cognition/` have separate public Giscus discussion threads, keyed by page pathname. Module landing pages do not create discussion threads.
- Keep every lifestyle module landing filename in `lifeModulePages` in `assets/js/main.js`, including `art-reviews.html` and `reading.html`, so module pages do not accidentally receive article discussion threads.
- `posts/` contains published HTML articles.
- `life.html` is the public Chinese landing page for the “生活记录” section.
- `mind.html` is the public Chinese “精神世界” module within “生活记录”.
- `life/` contains public Chinese lifestyle module pages such as daily life, reflection, relationship, people, travel, food, exploration of the unknown, Skill, positive-feedback notes, memories, editorial notes, dreams and creation, Coffee Talk, and deep GPT chats.
- `assets/img/` contains published images.
- `assets/code/` contains published code attachments.
- `articles/` contains local raw materials and should stay unpublished.
- Keep the site static and GitHub Pages friendly; do not add a build system unless the user asks for one.

## MathJax text and article structure

- MathJax delimiters do not protect raw HTML characters. Write comparisons with LaTeX commands such as \lt or escape the HTML text; an unescaped less-than sign in a sum can create an unknown element and silently break article nesting. Check the parsed DOM as well as MathJax errors: article navigation must remain a direct child of the article so comments insertion works.
- Generate a new article from a frozen template snapshot. Rebuilding from an already updated predecessor can duplicate series navigation and footer entries; require exactly one link per part and one current-page marker.
