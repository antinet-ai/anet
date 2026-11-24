import { defineConfig } from 'vitepress'

const guide = [
  { text: 'Companion Projects: Training and Connect', link: '/guide/companion-projects' },
  { text: 'Build Guide', link: '/guide/build' },
  { text: 'CV186X Quick Start', link: '/guide/cv186x-quick-start' },
  { text: 'RK3576 / RKNN Integration', link: '/guide/rk3576-rknn-development' },
  { text: 'macOS Docker Preview', link: '/guide/macos-docker-preview' },
  { text: 'Deployment Guide', link: '/guide/deployment' },
  { text: 'Runtime Configuration', link: '/guide/configuration' },
  { text: 'Image Analysis and Comparison', link: '/guide/image-analysis' },
  { text: 'GB28181 Device Access', link: '/guide/gb28181-access' },
  { text: 'ONVIF Video Access', link: '/guide/onvif-access' },
  { text: 'Troubleshooting', link: '/guide/troubleshooting' },
  { text: 'Architecture Overview', link: '/guide/architecture' },
  { text: 'Test Scope and Cases', link: '/guide/test-cases' }
]

const reference = [
  { text: 'API Overview', link: '/reference/api' },
  { text: 'Image Detection API', link: '/reference/image-detection-api' },
  { text: 'API Fields', link: '/reference/api-fields' },
  { text: 'MQTT Reference', link: '/reference/mqtt' },
  { text: 'HTTP Webhook Reference', link: '/reference/webhook' },
  { text: 'Platform Management API', link: '/reference/management' },
  { text: 'Models and Resources', link: '/reference/models' }
]

const development = [
  { text: 'Contributor Guide', link: '/development/contributing' },
  { text: 'Frontend Development', link: '/development/frontend' },
  { text: 'Backend Development', link: '/development/backend' },
  { text: 'CI and Quality Checks', link: '/development/ci' },
  { text: 'Agent-Assisted Development', link: '/development/agent-assisted-development' }
]

const tutorials = [
  { text: 'Using AnetVision Overview', link: '/tutorials/' },
  {
    text: 'Basic Use',
    items: [
      { text: 'Quick Start: Deployment, Sign-In, and First Detection', link: '/tutorials/01-quickstart/quickstart' },
      { text: 'Scenario Task Configuration: Channels, Regions, Parameters, and Alarms', link: '/tutorials/02-scenario-config/scenario-config' }
    ]
  },
  {
    text: 'AI Capability Configuration',
    items: [
      { text: 'VLM and DINO: Prompt-Driven Vision Tasks', link: '/tutorials/03-vlm-guide/vlm-guide' }
    ]
  },
  {
    text: 'Advanced Extensions',
    items: [
      { text: 'Pipeline Orchestration: Modify and Create Pipelines', link: '/tutorials/04-pipeline-orchestration/pipeline-orchestration' },
      { text: 'Third-Party Model Integration: Convert, Upload, and Validate', link: '/tutorials/05-model-porting/model-porting' }
    ]
  }
]

const benchmarks = [
  { text: 'ScenarioBench v1.1', link: '/benchmarks/scenario-bench/v1.1/report.html' },
  { text: 'ScenarioBench v1.0', link: '/benchmarks/scenario-bench/v1.0/README' },
  { text: 'Current Rolling Refresh', link: '/benchmarks/scenario-bench/current/README' }
]

const community = [
  { text: 'Community Overview', link: '/community/' },
  { text: 'Recipes and Cases', link: '/community/cases/' },
  { text: 'Case Template', link: '/community/cases/template' }
]

export default defineConfig({
  title: 'AnetVision',
  description: 'AnetVision documentation and tutorials',
  lang: 'en-US',
  base: '/anet-vision/',
  cleanUrls: true,
  lastUpdated: true,
  // Benchmark reports are checked in as static HTML files next to their
  // Markdown indexes. VitePress dead-link checking treats them as page routes.
  ignoreDeadLinks: [
    /^(?:\.\/)?(?:(?:\.\.\/)?current\/)?(vlm-77175-npu|vlm-55009-npu|helmet-7463-npu|pedestrian-45626-npu|pedestrian-helmet-mixed-npu|helmet-7463-x86)\/report$/,
    /^\.\/report$/,
    /^\/benchmarks\/scenario-bench\/v1\.1\/report$/,
    /^\.\/results\/(bm1688|cv186x|rk3576)\/(single-detector|dual-detector|vlm-observation)\/report$/
  ],

  themeConfig: {
    nav: [
      { text: 'Using AnetVision', link: '/tutorials/' },
      { text: 'Guide', link: '/guide/build' },
      { text: 'Community', link: '/community/' },
      { text: 'Benchmarks', link: '/benchmarks/scenario-bench/v1.1/report.html' },
      { text: 'Reference', link: '/reference/api' },
      { text: 'Development', link: '/development/frontend' },
      { text: 'GitHub', link: 'https://github.com/antinet-ai/anet-vision' }
    ],
    sidebar: {
      '/guide/': [{ text: 'Guide', items: guide }],
      '/reference/': [{ text: 'Reference', items: reference }],
      '/development/': [{ text: 'Development', items: development }],
      '/tutorials/': [{ text: 'Using AnetVision', items: tutorials }],
      '/community/': [{ text: 'Community', items: community }],
      '/benchmarks/': [{ text: 'Benchmarks', items: benchmarks }],
      '/': [
        { text: 'Start', items: [{ text: 'Documentation Home', link: '/' }, ...guide] },
        { text: 'Using AnetVision', items: tutorials },
        { text: 'Community', items: community },
        { text: 'Benchmarks', items: benchmarks },
        { text: 'Reference', items: reference },
        { text: 'Development', items: development }
      ]
    },
    search: {
      provider: 'local'
    },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/antinet-ai/anet-vision' }
    ],
    outline: {
      level: [2, 3],
      label: 'On This Page'
    },
    docFooter: { prev: 'Previous page', next: 'Next page' },
    lastUpdated: {
      text: 'Last updated',
      formatOptions: {
        dateStyle: 'medium',
        timeStyle: 'short'
      }
    },
    editLink: {
      pattern: 'https://github.com/antinet-ai/anet-vision/edit/main/docs/:path',
      text: 'Edit this page on GitHub'
    }
  }
})
