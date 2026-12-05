const header = /^<!-- docusaurus\r?\n([\s\S]*?)\r?\n-->(?=\r?\n|$)/u;

export function documentFrontMatter(markdown) {
  return header.exec(markdown)?.[1];
}

export default function parseDocumentFrontMatter(params) {
  // Ordinary Markdown renderers hide the comment. Docusaurus still parses its original YAML.
  return params.defaultParseFrontMatter({
    ...params,
    fileContent: params.fileContent.replace(header, '---\n$1\n---'),
  });
}
