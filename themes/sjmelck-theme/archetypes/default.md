---
title: "{{ replace .Name "-" " " | title }}"
publishdate: {{ .Date }}
author: dummy-name
description: dummy-description
draft: true
toc: true
tags: ["tag1", "tag2", "tag3"]
categories: ["category1"]
hasMermaid: false
math: true
ai_usage:
  prose: none # none | assisted | co-authored | generated
  code: none # optional: none | assisted | co-authored | generated
  assets: none # optional: none | assisted | co-authored | generated
  # note: "Optional one-line note on how AI was used."
build:
  list: always
  publishResources: true
  render: always
---
