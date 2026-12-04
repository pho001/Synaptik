import katex from 'katex';
import {Worker} from 'node:worker_threads';

let worker;
let terminalFailure;
let requestId = 0;
const pending = new Map();
const parsed = new Map();

function failParser(failure) {
  terminalFailure = failure;
  for (const request of pending.values()) request.reject(failure);
  pending.clear();
  worker?.unref();
}

function parserWorker() {
  if (!worker) {
    worker = new Worker(new URL('./mermaid-parser-worker.mjs', import.meta.url));
    worker.on('message', ({id, error}) => {
      const request = pending.get(id);
      if (!request) return failParser(new Error(`Unexpected Mermaid parser response ${id}`));
      pending.delete(id);
      if (pending.size === 0) worker.unref();
      if (error) request.reject(new Error(error));
      else request.resolve();
    });
    worker.once('error', failParser);
    worker.once('exit', code => failParser(new Error(`Mermaid parser exited with code ${code}`)));
    worker.unref();
  }
  return worker;
}

function validateDiagram(source) {
  if (!parsed.has(source)) {
    parsed.set(source, new Promise((resolve, reject) => {
      if (terminalFailure) return reject(terminalFailure);
      const parser = parserWorker();
      const id = requestId++;
      pending.set(id, {resolve, reject});
      parser.ref();
      parser.postMessage({id, source});
    }));
  }
  return parsed.get(source);
}

/** Fail publication rather than shipping a red equation or a diagram with a parse error. */
export default function validateDiagramsAndMath() {
  return async function transform(tree, file) {
    async function visit(node) {
      try {
        if (node.type === 'math' || node.type === 'inlineMath') {
          katex.renderToString(node.value, {
            displayMode: node.type === 'math',
            throwOnError: true,
            strict: 'error',
          });
        } else if (node.type === 'code' && node.lang === 'mermaid') {
          await validateDiagram(node.value);
        }
      } catch (failure) {
        file.fail(`Invalid ${node.lang === 'mermaid' ? 'Mermaid diagram' : 'LaTeX formula'}: ${failure.message}`, node, 'synaptik:rendering');
      }
      for (const child of node.children ?? []) await visit(child);
    }
    await visit(tree);
  };
}
