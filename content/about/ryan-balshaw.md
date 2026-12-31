---
title: "Ryan Balshaw"
date: 2023-01-12T12:36:47+02:00
author: ryan-balshaw
description: Ryan Balshaw is an AI scientist with a PhD in mechanical engineering, writing about signal processing, condition monitoring and machine learning.
draft: false
toc: true
build:
  list: always
  publishResources: true
  render: always
---

Welcome to the landing page of Ryan Balshaw.

### Who is Ryan Balshaw?

I'm an AI Scientist and MLOps engineer at [Kriterion](https://kriterion.ai/), where I build and productionise machine learning systems for industrial asset telemetry and predictive maintenance. Day to day that spans latent-variable and anomaly-detection models running daily across tens of thousands of telecom and power assets, time-series forecasting for planned preventative maintenance, internal ML tooling and pipelines on GCP, and interactive dashboards that help operators inspect and trust model decisions.

Before that I did my PhD in Mechanical Engineering at the University of Pretoria, supervised by Prof. Stephan Heyns, Prof. D. Nico Wilke and Dr. Stephan Schmidt. My research focused on unsupervised learning and latent-variable models for vibration-based gearbox fault diagnosis, alongside several years teaching postgraduate condition monitoring, computational mechanics and Python.

What connects the two is the gap between a neat mathematical idea and something that actually holds up on real machines. Whether in research or production, the problems I enjoy most sit where signal processing, statistical learning and pragmatic engineering meet — turning noisy, non-stationary measurements into decisions people can act on.

<!-- TODO(cv-link): Wire up the "Get my CV" download button once the hosted CV URL is ready:
<p class="mt-3">
  <a class="btn btn-accent" href="REPLACE_WITH_CV_URL" target="_blank" rel="noopener noreferrer">
    <i class="bi bi-file-earmark-arrow-down me-2" aria-hidden="true"></i>Get my CV
  </a>
</p>
-->

### What posts have I written?

- **Signal processing and vibration analysis**, starting with an intuitive visual guide to [the Fourier transform and DFT](/sjmelck_pages/blog/the-fourier-transform-explained/) and continuing with [time synchronous averaging and computed order tracking](/sjmelck_pages/blog/the-tsa-and-cot-explained/).
- **Machine learning from first principles**, including a ground-up derivation and Python implementation of [logistic regression](/sjmelck_pages/blog/logistic-regression/), covering log-odds, regularisation, analytical gradients and Hessians, and the multinomial case.

### What are my research contributions?

My research explores unsupervised learning, temporally-preserving latent-variable models and spectral regularisation for vibration-based condition monitoring. Full publication details are also on [Google Scholar](https://scholar.google.com/citations?user=khOBHoIAAAAJ) and [ORCID](https://orcid.org/0000-0001-5684-194X).

- PhD thesis (2023): [Latent approaches for unsupervised learning-based methodologies in gearbox fault diagnosis applications](https://hdl.handle.net/2263/95485)
- Balshaw, Heyns, Wilke and Schmidt (2025): [Spectrally regularised LVMs: A spectral regularisation framework for latent variable models designed for single-channel applications](https://doi.org/10.1016/j.softx.2025.102187) (*SoftwareX*)
- Balshaw, Heyns, Wilke and Schmidt (2024): [Temporally-preserving latent variable models: Offline and online training for reconstruction and interpretation of fault data for gearbox condition monitoring](https://doi.org/10.37965/jdmd.2024.534) (*Journal of Dynamics, Monitoring and Diagnostics*)
- Balshaw, Heyns, Wilke and Schmidt (2023): [Latent indicators for temporal-preserving latent variable models in vibration-based condition monitoring under non-stationary conditions](https://doi.org/10.1016/j.ymssp.2023.110446) (*Mechanical Systems and Signal Processing*)
- Balshaw, Heyns, Wilke and Schmidt (2022): [Importance of temporal preserving latent analysis for latent variable models in fault diagnostics of rotating machinery](https://doi.org/10.1016/j.ymssp.2021.108663) (*Mechanical Systems and Signal Processing*)
- Balshaw, Heyns, Wilke and Schmidt (2022): [Learning-based methods for vibration-based condition monitoring](https://doi.org/10.1007/978-3-030-85584-0_8) (*Modelling and Simulation of Complex Systems for Sustainable Energy Efficiency*, Springer)

### What side-projects are worth mentioning?

Most of my side-projects come from either packaging research into usable code, re-implementing methods to understand them properly, or tinkering with small personal tools:

| Project | What it does |
|---|---|
| [spectrally-regularised-LVMs](https://github.com/RyanBalshaw/spectrally-regularised-LVMs) | Open-source Python package (published in *SoftwareX*) for spectral regularisation of linear latent variable models on single-channel time-series data |
| [sjmelck_pages](https://github.com/RyanBalshaw/sjmelck_pages) | This blog — co-founded with Douw Marx and maintained as a Hugo site with a marimo-to-Markdown publishing workflow |
| [random-paper-implementations](https://github.com/RyanBalshaw/random-paper-implementations) | Paper summaries and code implementations of vibration-based condition monitoring methodologies |
| [NotYourAverageRaspberryPiRepo](https://github.com/RyanBalshaw/NotYourAverageRaspberryPiRepo) | Raspberry Pi tinkering, including a Strava latest-activity map plotter for a visual kiosk display |
| [Nonlinear_ICA_implementations](https://github.com/RyanBalshaw/Nonlinear_ICA_implementations) | PyTorch implementations of nonlinear ICA methods (Permutation Contrastive Learning and iVAE) |
| [my-latex-presentation-template](https://github.com/RyanBalshaw/my-latex-presentation-template) | Customisable LaTeX Beamer presentation template designed to be added to projects as a git submodule |
| [MEV781_Tutorials](https://github.com/RyanBalshaw/MEV781_Tutorials) | Postgraduate vibration-based condition monitoring tutorials in Jupyter notebooks (where several Sjmelck posts started) |

If you spot a mistake in one of my posts, or want to chat about condition monitoring, MLOps, or anything else here, my GitHub, LinkedIn and email are on this page.
