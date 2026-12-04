import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const prefix = '/api/java/';
const apiRoot = fileURLToPath(new URL('../../build/documentation/api/java/', import.meta.url));

/** Static Javadoc HTML must not receive the manual's trailing-slash or SPA navigation rules. */
export default function staticJavadocLinks() {
  return function transform(tree, file) {
    function visit(node) {
      if (node.type === 'link' && node.url.startsWith(prefix)) {
        const relative = decodeURIComponent(node.url.slice(prefix.length).split(/[?#]/u, 1)[0]);
        const target = path.resolve(apiRoot, relative);
        if (!target.startsWith(apiRoot) || !fs.existsSync(target))
          file.fail(`Missing generated Javadoc target: ${node.url}`, node, 'synaptik:javadoc-link');
        // Docusaurus still adds baseUrl, but preserves .html and performs a full document load.
        node.url = `pathname://${node.url}`;
      }
      for (const child of node.children ?? []) visit(child);
    }
    visit(tree);
  };
}
