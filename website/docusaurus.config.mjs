import {createRequire} from 'node:module';
import {themes as prismThemes} from 'prism-react-renderer';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import remarkApiExamples from './plugins/api-examples.mjs';
import parseDocumentFrontMatter from './plugins/document-frontmatter.mjs';
import validateDiagramsAndMath from './plugins/validate-diagrams-and-math.mjs';
import staticJavadocLinks from './plugins/static-javadoc-links.mjs';

const require = createRequire(import.meta.url);

export default {
  title: 'Synaptik',
  tagline: 'Understand the mathematics. Follow the implementation. Build with the public API.',
  url: process.env.DOCS_URL || 'http://localhost:3000',
  baseUrl: process.env.DOCS_BASE_URL || '/',
  trailingSlash: true,
  staticDirectories: ['../build/documentation'],
  onBrokenLinks: 'throw',
  onBrokenAnchors: 'throw',
  i18n: {defaultLocale: 'en', locales: ['en']},
  markdown: {
    mermaid: true,
    parseFrontMatter: parseDocumentFrontMatter,
    hooks: {onBrokenMarkdownLinks: 'throw'},
  },
  presets: [
    ['classic', {
      docs: {
        path: '../docs',
        routeBasePath: 'docs',
        sidebarPath: './sidebars.mjs',
        exclude: ['history/**'],
        async sidebarItemsGenerator(args) {
          const items = await args.defaultSidebarItemsGenerator(args);
          const categoryIndex = `${args.item.dirName}/index`;
          return items.filter(item => item.type !== 'doc' || item.id !== categoryIndex);
        },
        remarkPlugins: [remarkApiExamples, remarkMath, validateDiagramsAndMath, staticJavadocLinks],
        rehypePlugins: [rehypeKatex],
        showLastUpdateAuthor: false,
        showLastUpdateTime: false,
      },
      blog: false,
      theme: {customCss: ['./src/css/custom.css', require.resolve('katex/dist/katex.min.css')]},
    }],
  ],
  themes: [
    '@docusaurus/theme-mermaid',
    ['@easyops-cn/docusaurus-search-local', {
      hashed: true,
      language: ['en'],
      indexDocs: true,
      indexBlog: false,
      indexPages: true,
      docsDir: '../docs',
      docsRouteBasePath: '/docs',
      highlightSearchTermsOnTargetPage: true,
      searchResultLimits: 12,
    }],
  ],
  plugins: [function sourceAssets() {
    return {
      name: 'synaptik-source-assets',
      configureWebpack() {
        return {module: {rules: [{test: /\.(?:java|kts|py|h|c|txt)$/, type: 'asset/resource'}]}};
      },
    };
  }],
  themeConfig: {
    colorMode: {respectPrefersColorScheme: true},
    navbar: {
      title: 'Synaptik',
      hideOnScroll: false,
      items: [
        {type: 'doc', docId: 'start/index', label: 'Learn', position: 'left'},
        {type: 'doc', docId: 'extensions/index', label: 'Apps', position: 'left'},
        {type: 'doc', docId: 'extensions/onnx', label: 'ONNX', position: 'left'},
        {type: 'doc', docId: 'reference/index', label: 'API', position: 'left'},
        {type: 'doc', docId: 'architecture/index', label: 'Understand', position: 'left'},
        {type: 'doc', docId: 'development/index', label: 'Extend', position: 'left'},
        {type: 'doc', docId: 'appendix/glossary', label: 'Glossary', position: 'right'},
      ],
    },
    docs: {sidebar: {hideable: true, autoCollapseCategories: true}},
    tableOfContents: {minHeadingLevel: 2, maxHeadingLevel: 4},
    prism: {theme: prismThemes.github, darkTheme: prismThemes.dracula, additionalLanguages: ['java', 'bash', 'json', 'python', 'kotlin']},
    mermaid: {theme: {light: 'neutral', dark: 'dark'}},
    footer: {
      style: 'dark',
      links: [
        {title: 'Build a model', items: [{label: 'First computation', to: '/docs/start/first-computation/'}, {label: 'Training', to: '/docs/guides/training/'}]},
        {title: 'Explore', items: [{label: 'Frontend catalogue', to: '/docs/reference/frontend/'}, {label: 'NN layers', to: '/docs/reference/nn/'}, {label: 'Java API', to: '/docs/reference/api/'}]},
        {title: 'Extend', items: [{label: 'New operation', to: '/docs/development/adding-operation/'}, {label: 'New backend', to: '/docs/backends/adding-backend/'}, {label: 'New extension', to: '/docs/extensions/adding-extension/'}]},
      ],
      copyright: 'Synaptik documentation. Compiler and third-party projects retain their respective licenses.',
    },
  },
};
