import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const examplesRoot = fileURLToPath(new URL('../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/', import.meta.url));
const sources = new Map();

export function readRegion(filename, region) {
  if (!/^[A-Za-z][A-Za-z0-9]*\.java$/.test(filename) || !/^[A-Za-z][A-Za-z0-9_-]*$/.test(region)) {
    throw new Error(`Invalid documentation example: ${filename}#${region}`);
  }
  const absolute = path.join(examplesRoot, filename);
  const stamp = fs.statSync(absolute).mtimeMs;
  let source = sources.get(absolute);
  if (!source || source.stamp !== stamp) {
    source = {stamp, lines: fs.readFileSync(absolute, 'utf8').split(/\r?\n/)};
    sources.set(absolute, source);
  }
  const result = [];
  let active = false;
  let found = false;
  let complete = false;
  for (const line of source.lines) {
    const start = line.match(/\/\/\s*@start\s+region\s*=\s*["']?([\w-]+)["']?/);
    if (start?.[1] === region) {
      if (found) throw new Error(`Duplicate snippet region ${filename}#${region}`);
      active = found = true;
      continue;
    }
    const end = line.match(/\/\/\s*@end(?:\s+region\s*=\s*["']?([\w-]+)["']?)?/);
    if (active && end && (!end[1] || end[1] === region)) {
      active = false;
      complete = true;
      continue;
    }
    if (active) result.push(line);
  }
  if (!found || !complete || !result.some(line => line.trim())) {
    throw new Error(`Missing, unterminated or empty snippet ${filename}#${region}`);
  }
  const indentation = Math.min(...result.filter(line => line.trim()).map(line => line.match(/^\s*/)[0].length));
  return result.map(line => line.slice(indentation)).join('\n').trimEnd();
}

export default function remarkApiExamples() {
  return tree => {
    function expand(node) {
      if (!node.children) return;
      node.children = node.children.map(child => {
        if (child.type === 'mdxJsxFlowElement' && child.name === 'ApiExample') {
          const attributes = Object.fromEntries(child.attributes.map(attribute => {
            if (attribute.type !== 'mdxJsxAttribute' || typeof attribute.value !== 'string') {
              throw new Error('ApiExample accepts literal file and region attributes only');
            }
            return [attribute.name, attribute.value];
          }));
          return {type: 'code', lang: 'java', meta: `title="${attributes.file} · ${attributes.region}"`, value: readRegion(attributes.file, attributes.region)};
        }
        expand(child);
        return child;
      });
    }
    expand(tree);
  };
}
