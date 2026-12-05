import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {readRegion} from '../../website/plugins/api-examples.mjs';
import {documentFrontMatter} from '../../website/plugins/document-frontmatter.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const problems = [];
const uses = new Map();
const sourceRoots = [
  'tensor', 'trace', 'state', 'graph', 'checkpoint', 'nn', 'training',
  'data', 'runtime', 'stablehlo', 'artifact', 'execution', 'backends/xla', 'backends/iree',
].map(module => path.join(root, module, 'src/main/java'));
const examplesRoot = path.join(root, 'examples/src/documentation/java/io/github/pho001/synaptik/examples/docs');

function filesBelow(directory, extension) {
  return fs.readdirSync(directory, {withFileTypes: true}).flatMap(entry => {
    const filename = path.join(directory, entry.name);
    return entry.isDirectory() ? filesBelow(filename, extension)
      : entry.name.endsWith(extension) ? [filename] : [];
  }).sort();
}
function problem(filename, message) {
  problems.push(`${path.relative(root, filename)}: ${message}`);
}
function use(filename, example, region) {
  try {
    readRegion(example, region);
    const key = `${example}#${region}`;
    if (!uses.has(key)) uses.set(key, []);
    uses.get(key).push(path.relative(root, filename));
  } catch (failure) { problem(filename, failure.message); }
}
function outsideFences(markdown) {
  let fence;
  return markdown.split(/\r?\n/u).map(line => {
    const delimiter = /^ {0,3}(`{3,}|~{3,})(.*)$/u.exec(line);
    if (delimiter) {
      if (!fence) fence = delimiter[1];
      else if (delimiter[1][0] === fence[0] && delimiter[1].length >= fence.length && !delimiter[2].trim()) fence = undefined;
      return '';
    }
    return fence ? '' : line;
  }).join('\n');
}
function* headingIds(markdown) {
  for (const match of markdown.matchAll(/^#{1,6} .+ \{#([^}]+)\}\s*$/gmu)) yield match[1];
}

const required = [
  'README.md', 'ARCHITECTURE.md', 'docs/index.md',
  'docs/start/index.md', 'docs/start/installation.md', 'docs/start/first-computation.md',
  'docs/start/first-gradient.md', 'docs/start/first-model.md', 'docs/guides/index.md',
  'docs/guides/data.md', 'docs/guides/training.md', 'docs/guides/execution.md',
  'docs/guides/precision.md', 'docs/guides/initialization.md', 'docs/guides/persistence.md',
  'docs/guides/tensors-and-state.md', 'docs/guides/trace.md', 'docs/reference/index.md',
  ...['frontend', 'nn', 'training', 'execution', 'data', 'persistence', 'api'].map(name => `docs/reference/${name}/index.md`),
  'docs/architecture/index.md', 'docs/backends/index.md', 'docs/backends/xla.md',
  'docs/backends/iree.md', 'docs/backends/stablehlo.md', 'docs/backends/adding-backend.md',
  'docs/extensions/index.md', 'docs/extensions/public-api.md', 'docs/extensions/studio.md',
  'docs/extensions/adding-extension.md', 'docs/development/index.md',
  'docs/development/adding-operation.md', 'docs/development/adding-layer.md',
  'docs/development/documentation.md', 'docs/development/verifying-changes.md',
  'docs/appendix/glossary.md', 'docs/appendix/notation.md',
];
for (const relative of required) {
  if (!fs.existsSync(path.join(root, relative))) problems.push(`${relative}: required documentation entry is missing`);
}

const docsRoot = path.join(root, 'docs');
const pages = filesBelow(docsRoot, '.md')
  .filter(filename => !path.relative(docsRoot, filename).startsWith(`history${path.sep}`));
for (const filename of pages) {
  const markdown = fs.readFileSync(filename, 'utf8');
  if (!/^title:[ \t]*\S/mu.test(documentFrontMatter(markdown) ?? ''))
    problem(filename, 'navigation metadata must be in a titled <!-- docusaurus comment');
  const rendered = outsideFences(markdown);
  if (!/^# \S/mu.test(rendered)) problem(filename, 'a visible Markdown title is required');
  for (const match of rendered.matchAll(/<ApiExample\b([^>]*?)\/>/gsu)) {
    const file = /\bfile="([^"]+)"/u.exec(match[1])?.[1];
    const region = /\bregion="([^"]+)"/u.exec(match[1])?.[1];
    if (!file || !region) problem(filename, 'ApiExample requires literal file and region attributes');
    else use(filename, file, region);
  }
  const ids = new Set();
  for (const id of headingIds(rendered)) {
    if (ids.has(id)) problem(filename, `duplicate explicit anchor #${id}`);
    ids.add(id);
  }
}

const glossaryFile = path.join(root, 'docs/appendix/glossary.md');
if (fs.existsSync(glossaryFile)) {
  const glossary = fs.readFileSync(glossaryFile, 'utf8');
  const terms = new Set(headingIds(outsideFences(glossary)));
  const requiredTerms = `tensor scalar shape rank axis broadcasting dtype promotion parameter state gradient autograd vjp jacobian graph capture specialization lowering ir stablehlo backend runtime device buffer host compiler kernel fusion precision autocast checkpoint artifact resume batch epoch step rng seed api spi extension profile autotuning abi pjrt hal vmfb ffm lease donation training inference model layer loss optimizer activation layout initialization fan-in fan-out trace javadoc`.split(' ');
  for (const term of requiredTerms) {
    if (!terms.has(term)) problem(glossaryFile, `missing stable terminology anchor #${term}`);
  }
}

const apiSources = sourceRoots.flatMap(directory => filesBelow(directory, '.java'))
  .filter(filename => !filename.split(path.sep).includes('internal'));
for (const filename of apiSources) {
  const java = fs.readFileSync(filename, 'utf8');
  for (const match of java.matchAll(/\{@snippet\s+class="io\.github\.pho001\.synaptik\.examples\.docs\.([^"]+)"\s+region="([^"]+)"/gu))
    use(filename, `${match[1]}.java`, match[2]);
}
const exampleSources = filesBelow(examplesRoot, '.java');
for (const filename of exampleSources) {
  const java = fs.readFileSync(filename, 'utf8');
  const names = new Set();
  for (const match of java.matchAll(/\/\/\s*@start\s+region="([^"]+)"/gu)) {
    if (names.has(match[1])) problem(filename, `duplicate snippet region ${match[1]}`);
    names.add(match[1]);
    if (!uses.has(`${path.basename(filename)}#${match[1]}`)) problem(filename, `snippet ${match[1]} is not published in the manual or Javadocs`);
  }
}

const coverageFile = path.join(root, 'build/documentation/api-coverage.json');
if (!fs.existsSync(coverageFile)) {
  problem(coverageFile, 'run ./gradlew documentationJavadoc with JDK 27 first; the public API inventory is generated by the Javadoc compiler');
} else {
  const coverage = JSON.parse(fs.readFileSync(coverageFile, 'utf8'));
  if (coverage.schema !== 1 || !Array.isArray(coverage.inventory) || !Array.isArray(coverage.issues))
    problem(coverageFile, 'unrecognized public API inventory schema');
  else {
    for (const issue of coverage.issues) problem(coverageFile, `${issue.api}: missing ${issue.missing.join(', ')}`);
    const inputs = [...apiSources, ...exampleSources, ...filesBelow(path.join(root, 'tools/documentation/src'), '.java')];
    const generatedAt = fs.statSync(coverageFile).mtimeMs;
    for (const filename of inputs) {
      if (fs.statSync(filename).mtimeMs > generatedAt) problem(filename, 'changed after the generated Javadocs; rebuild documentationJavadoc');
    }
    console.log(`Compiler-resolved public API inventory: ${coverage.authored_api} authored declarations, ${coverage.issues.length} structural documentation gaps.`);
  }
}
console.log(`Documentation: ${pages.length} current pages; ${uses.size} published canonical example regions.`);
if (problems.length) {
  console.error(problems.join('\n'));
  process.exitCode = 1;
} else {
  console.log('Source structure, required terminology, canonical references and Javadoc inventory passed.');
  console.log('Numerical example execution, site link validation and browser rendering are separate required checks.');
}
