<!-- docusaurus
title: Writing, building and verifying documentation
sidebar_position: 90
-->

# Writing, building and verifying documentation

Treat documentation as part of the public interface. Give readers an observable result, describe the actual supported inputs and link to the current implementation or canonical example.

## Information architecture

- **Tutorial:** lead with the outcome, prerequisites and a short sequence of actions. Show how to recognize success before explaining internals.
- **Reference:** start with what the call returns and why a reader would choose it. Compare alternatives in a compact table; put shared rules at the family level and keep behavior-changing cases near the relevant entry.
- **Architecture and development:** lead with the question the page answers, the responsible boundary and where to go next. Use a diagram for a genuine flow or lifecycle, not to repeat the surrounding prose.

Keep the main path usable in Markdown on GitHub and link to the source of injected examples. Label runnable programs, fragments and symbolic results. Put warnings at the step where they change the reader's decision.

Give each page a discoverable index entry and relevant links. The sidebar, breadcrumbs and on-page headings provide the website's navigation; keep existing URLs and stable heading IDs when reorganizing a page. Define shared terms in the [glossary](../appendix/glossary.md), without making readers leave the page for every parameter.

## An API entry is more than a signature

Describe the receiver, explicit parameters and type parameters, valid ranges, units, conventions, dtype and shape relationships, defaults, optionality and callback timing. Say what the call returns or changes, who owns resources and what can fail. Group overloads by the cases that matter, such as no arguments versus an explicit empty array; keep all supported contracts reachable.

For mathematical operations and layers, give an initialized example, define symbols near the equation, and describe derivative behavior and backend qualifications. Keep ideal mathematics, finite-precision behavior and actual admission separate. Link to exact signatures and source rather than copying the same definitions into every page. Do not promise bit-exact results or universal backend support without evidence.

## Canonical Java snippets

Shared topic classes live in `examples/src/documentation/java/io/github/pho001/synaptik/examples/docs`. Their methods are ordinary Java and contain standard Javadoc snippet regions. A region starts with `// @start region="name"` and ends with `// @end region="name"`. Required initialization and comments about before/after values belong inside the region. Common imports and a single topic verification method surround the regions.

The website's `ApiExample` element selects a source file and region. Its build-time Markdown transform replaces that element with a Java code block. Javadocs select the same class and region through the standard `{@snippet}` tag. This prevents two independent copies of a parameter example from drifting apart.

```mermaid
flowchart TD
    Java[Shared topic Java source] --> Regions[Named snippet regions]
    Regions --> Manual[Website Java fragments]
    Regions --> Javadoc[Standard Javadoc snippets]
    Java --> Compile[Compile the documentation source set]
    Compile --> Verify[Run the combined consumer examples]
    Manual --> Site[Build the linked documentation website]
    Javadoc --> Site
```

Comments about symbolic Tensor contents must say that they describe represented values or expected values after evaluation. Do not pretend a numerical result has already been read. Execution snippets explicitly show the compiler/runtime selection, input values, execution and requested readback. Resource-owning snippets show appropriate close scopes. A separate `main` for each method would obscure these ideas; only the combined verification runner is an application entrypoint.

## Build and verify

Use JDK 27 and the native prerequisites in [Build from source](build-from-source.md). To build or preview the website, use Node.js 26 or newer, Node 24.15+ within the 24.x line, or Node 22.22.2+ within the 22.x line. `website/package.json` defines the precise ranges; `website/package-lock.json` pins the dependencies. Readers of the Markdown and consumers of the SDK or apps do not need this toolchain.

```bash
# Compile and execute the shared fragments against real public APIs.
./gradlew :examples:verifyDocumentationExamples

# Generate one cross-module public Java API tree, including snippet regions.
./gradlew documentationJavadoc

# Check the reviewed public contract and the boundary/inventory tooling.
./gradlew checkPublicApi testPublicApi checkExtensionBoundaries

# Install the locked website dependencies on a clean checkout.
cd website
npm ci

# Check documentation structure and snippet references, then render the site.
npm run check
npm run build

# Preview the built production site.
npm run serve -- --port 3000
```

Use `npm start` in `website/` for a live development preview. Use `npm run build` and `npm run serve` for publication checks.

During a focused edit, `./gradlew :examples:verifyDocumentationExamples --args="nn"` runs the complete NN topic. Main topic ids are `start`, `frontend`, `nn`, `graph`, `backends`, `training`, `data`, and `extensions`. The focused ids `nn-activations`, `nn-reductions`, `nn-branches` and `nn-fluent` run the respective new family examples without repeating unrelated topics. Quote a space-separated list to select several. Without arguments the runner executes all main topics and prints each successfully verified topic. A focused run is useful for diagnosing a fragment, but it does not replace the complete publication checks.

Javadocs are generated into `build/documentation/api/java` and exposed by the site as `/api/java/`. They are generated artifacts, not source files to commit. `documentationJavadoc` uses the standard JDK doclet through a small extension in `tools/documentation/src`: the Java compiler supplies real type/member declarations, not a regular-expression guess at Java syntax. The extension writes `build/documentation/api-coverage.json`, checking authored public/protected declarations for descriptions, nonempty parameter tags, non-void return tags and an example in the member or its enclosing type. Record component descriptions supply their canonical constructor contract; compiler-generated members derive their documentation from the authored declaration.

The inventory distinguishes source-authored members from the implicit accessors and `equals`/`hashCode`/`toString` methods of records. It follows overridden source-method documentation, mapping inherited parameter descriptions by position even when an override renames an argument. Both ordinary `@return` blocks and the standard inline `{@return ...}` form count. These distinctions matter: requiring duplicate comments for compiler-generated or correctly inherited documentation creates noise rather than teaching an API. The implementation uses the public [JDK compiler tree APIs](https://docs.oracle.com/en/java/javase/27/docs/api/jdk.compiler/com/sun/source/util/SourcePositions.html), not inaccessible compiler internals.

The separate [public-contract inventory](public-api.md) deliberately includes generated record/enum members. It checks supported signatures and rejects internal types in exported contracts; the documentation inventory checks authored explanations and examples. Neither automatically updates the reviewed API baseline.

`npm run check` validates this inventory, its freshness, required documentation entrypoints, stable glossary anchors and every published canonical snippet reference. This is a **structural check, not semantic proof**: a snippet's presence does not show that it invokes the advertised overload. Review each example against the actual method, its admitted metadata, input ordering and ownership; a class-level example for a different operation does not satisfy the per-call documentation requirement. The numerical smoke runner exercises actual values, gradients, state and persistence rather than only method existence.

The website fails on broken current-document links/anchors. Its Markdown validation also parses Mermaid definitions and renders every mathematical expression with KaTeX in error-on-invalid mode, so publication does not silently ship a diagram parse error or red formula. Parsing is not a readability check: the production preview still needs the visual checks below.

Mermaid sanitizes diagram labels even during parsing and therefore needs DOM services. The validator supplies a genuine JSDOM document in an isolated Node worker, keeping `window` and `document` out of Docusaurus's server-rendering process. It does not disable sanitization or replace it with a no-op. Diagram definitions are parsed serially in that worker and repeated definitions reuse their result; the actual website still renders diagrams in the reader's browser.

Static Javadoc pages are not Docusaurus routes. The Markdown link plugin checks that each generated `/api/java/*.html` destination exists, then uses Docusaurus's `pathname://` escape so the router does not append a slash to a Java class filename. These links open the generated reference in a separate tab; its footer returns to the manual. This keeps strict broken-link validation enabled instead of hiding errors globally.

Use heading IDs such as `### Term {#term}` for stable glossary and operation targets. An empty HTML `<a id="term">` may exist in the browser DOM without being registered in Docusaurus's build-time anchor inventory. The authored headings, checker and incoming links must agree.

The website package deliberately has no package-wide `"type": "module"`. Authored configuration, sidebar and plugins use explicit `.mjs` extensions; generated Docusaurus registry modules retain the package semantics expected by the server renderer. Mermaid and its ELK layout package are pinned to compatible major versions. Change these decisions only with a production build, not merely a successful development server.

For another publication origin or subpath, set `DOCS_URL` and `DOCS_BASE_URL` while building and test that mounted site. The local default is a root-mounted site. Do not invent a GitHub repository URL or publish links to a developer's `localhost` origin as an official project domain.

## Inspect the rendered surface

A successful Markdown build does not prove that a large diagram is readable or that navigation works. Preview the production output and check desktop and narrow layouts, expanded/collapsed sidebar categories, breadcrumbs, local search, in-page headings, real Java fragments, Mermaid rendering, mathematics and the generated Javadoc links. Inspect the actual rendered page, not just source text.

## What goes in the repository

Version current Markdown, canonical Java examples, Javadoc source, site configuration, the package lock and repeatable verification tooling. Keep generated HTML, npm dependencies, Docusaurus caches, native build outputs and internal planning documents out of the repository. Retain the small test fixtures and resources needed at runtime.

Start each public Markdown chapter with a `<!-- docusaurus` metadata comment followed by its visible level-one heading. This keeps the page title and sidebar position available to Docusaurus without showing a metadata table on GitHub.

## Related topics

- [Adding an operation](./adding-operation.md)
- [Adding a layer](./adding-layer.md)
- [Backend integration](../backends/adding-backend.md)
- [Extension development](../extensions/adding-extension.md)
- [Java API reference](../reference/api/index.md)
