import {parentPort} from 'node:worker_threads';
import {JSDOM} from 'jsdom';

// Mermaid's parser sanitizes labels through a real DOM. Keep these globals out of Docusaurus SSR.
const dom = new JSDOM('<!doctype html>');
globalThis.window = dom.window;
globalThis.document = dom.window.document;
const {default: mermaid} = await import('mermaid');
mermaid.initialize({startOnLoad: false, securityLevel: 'strict'});

let queue = Promise.resolve();
parentPort.on('message', ({id, source}) => {
  queue = queue.then(async () => {
    try {
      await mermaid.parse(source);
      parentPort.postMessage({id});
    } catch (failure) {
      parentPort.postMessage({id, error: failure?.message ?? String(failure)});
    }
  });
});
