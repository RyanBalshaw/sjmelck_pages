<!-- Begin section: Overview -->

[//]: # (https://raw.githubusercontent.com/jehna/readme-best-practices/master/sample-logo.png&#41;)

[//]: # (![Logo of the project]&#40;https://raw.githubusercontent.com/RyanBalshaw/sjmelck_pages/main/robot_logo.svg&#41;)

# Sjmelck
> Sjmelck just means engineers love computers, k?

<br/>

![GitHub last commit](https://img.shields.io/github/last-commit/RyanBalshaw/sjmelck_pages?color=important)
![GitHub contributors](https://img.shields.io/github/contributors/RyanBalshaw/sjmelck_pages?style=flat-square)
![GitHub issues](https://img.shields.io/github/issues/RyanBalshaw/sjmelck_pages?color=critical&style=flat-square)
![GitHub repo size](https://img.shields.io/github/repo-size/RyanBalshaw/sjmelck_pages?color=blueviolet&style=flat-square)
![GitHub license](https://img.shields.io/github/license/RyanBalshaw/sjmelck_pages?style=flat-square)


The purpose of [Sjmelck](https://ryanbalshaw.github.io/sjmelck_pages/) is to provide an awesome blog for content related to engineering, computing, and everything in-between.

## Installing / Getting started

A quick introduction of the minimal setup you need to get a blog post up and running. As a first step, please make sure the following packages are installed:
1. [Hugo](https://gohugo.io/)
2. [git](https://git-scm.com/)
3. [uv](https://docs.astral.sh/uv/)

Once these have been installed, you are welcome to run the following:
```shell
git clone https://github.com/RyanBalshaw/sjmelck_pages.git
cd sjmelck_pages
hugo server # Creates a local version of the website
```

This will clone the repo and open up a local version of the website. Press `Ctrl + C` in the terminal to stop the local server.

## Configuring python and commits
[uv](https://docs.astral.sh/uv/) is the approach chosen to manage the python environment and setting up the virtual environment is incredibly simple. Once uv is correctly installed, you can set up the virtual environment by running
```shell
cd sjmelck_pages # If you aren't already within the repo directory. Skip otherwise.
uv sync
```

This creates a `.venv` and installs all project and development dependencies. You can then run commands inside the environment using
```shell
uv run <command>
```
or activate the virtual environment directly with
```shell
source .venv/bin/activate
```
to use the packages specified. uv is also supported by many IDEs, so you can easily get it incorporated within your IDE of choice.

[Pre-commit](https://pre-commit.com/) is set up as the default development approach to linting to improve the readability and eligibility of the repository. Setting up pre-commit is simple (it is included as a development dependency in the pyproject.toml file) and can be done via
```code
uv run pre-commit install -t pre-push
```

This ensures that prior to any changes done to the remote repository, pre-commit hooks are run. The changes will occur in
```code
git add ...
git commit -m "Added changes to repo to solve XXX."
git push # Pre-commit hooks are invoked here.
```

## Creating a blog post

If you wish to create a blog post, it is as simple as navigating to the base directory and running:

```shell
hugo new blog/a-new-blog-post.md
```

This will create a new file in the `contents/blog` directory. You can then open the file with any editor of your choosing.

```
---
title: "A Trial Blog Post"
publishdate: 2023-04-20T16:19:31+02:00
author: dummy-name
description: dummy-description
draft: true
toc: true
tags: ["tag1", "tag2", "tag3"]
categories: ["category1"]
build:
  list: always
  publishResources: true
  render: always
---
```

This information will be at the start of the file. Please change the information as necessary. Importantly, if you wish to push your blog post to the main branch you will need to change `draft: false` to `draft: true`. You can then add [markdown](https://commonmark.org/help/) to the post.

Save the file, then start a local server to view the changes you made.
```shell
hugo server --buildDrafts
hugo server -D
```

View the blog post and make changes as necessary.

## Adding equations in markdown

Adding equations is simple, and [Mathjax]() is used to support any equations. Inline equations can be created using
```markdown
\\( ... \\)
```
and equations can be created using
```markdown
\[ ... \]
```
or
```markdown
$$ ... $$
```

More information can be found [here](https://docs.mathjax.org/en/latest/input/tex/delimiters.html).

## Adding figures
Adding figures is relatively simple, some structure was just set up to ensure that everything is consistent. All python scripts used to generate figures are stored in the `C:\...\sjmelck_pages\assets\images\` directory and the assumption is that one would then create a directory within `\assets\images\` with the exact same name as the blog post of interest and store all figures necessary for the blog post in there.

This enables one to simply place
```markdown
![Figure title](figure_file.extension)
```
in the markdown of the relevant blog to render the figure and all paths to the file are handled internally.

## Creating a post with marimo using the CLI

You can write a post as a [marimo](https://marimo.io/) notebook instead of
editing markdown by hand. The notebook is the source of truth: you edit the
notebook and regenerate the post, never the other way round.

```shell
# 1. Scaffold the notebook and its image folder
uv run sjmelck-pages new "An introduction to Kalman filters" --author "Your Name"

# 2. Write the post
uv run marimo edit assets/images/an-introduction-to-kalman-filters/an-introduction-to-kalman-filters.py

# 3. Generate content/blog/<slug>.md
uv run sjmelck-pages convert assets/images/an-introduction-to-kalman-filters/an-introduction-to-kalman-filters.py --run-notebook

# 4. Preview
hugo server -D
```

The notebook lives in `assets/images/<slug>/` beside the figures it generates,
and its front matter sits in the first cell so it survives regeneration.

Three things are worth knowing:

- **Exporting drops cell outputs.** A figure only reaches the post if the
  notebook writes it to disk with `fig.savefig(IMAGE_DIR / "name.png")`. The
  same applies to `mo.ui` widgets and DataFrame reprs, which cannot be
  exported at all. If it is not a file on disk or a literal string, it will
  not appear in the post.
- **Inline maths uses a double backslash.** Write `\\(x^2\\)`, not `$x^2$`,
  exactly as in any other post. Goldmark eats backslash escapes inside single
  dollars, so `$\{x\} \| y \|$` reaches the browser as `${x} \| y \|` and the
  build still passes. `convert` reports an error if the post has equations
  but `math: true` is not set.
- **Cells can be hidden.** A cell whose first line is `# sjmelck: hide` is
  left out of the post, which is how the imports stay out of the article.

`convert` prints a report of anything that still needs attention, such as a
missing figure, a placeholder tag, or a `publishdate` in the future. Pass
`--dry-run` to see the post without writing it, or `--strict` to make
warnings fail.

Posts generated this way carry a comment in their front matter. Edit the
notebook and re-run `convert`; changes made to the markdown directly are
lost on the next run.

## Adding mermaid diagrams

Please ensure that the `hasMermaid` config is enabled in the post
```markdown
---
title: "My Page with Mermaid Diagrams"
hasMermaid: true
---
```

You can then add diagrams in the markdown files using standard markdown syntax:
```mermaid
graph LR
    A[Enter Chart Definition] --> B(Preview)
    B --> C{decide}
    C --> D[Keep]
    C --> E[Edit Definition]
    E --> B
    D --> F[Save Image and Code]
    F --> B
```

## Adding reveal sections

Sections that are clickable with a dropdown to reveal content can be added by including a block of text with the following configuration in the Markdown file:
```markdown
{{< reveal "Click here to reveal" >}}

Markdown text! :v:

{{< /reveal >}}
```

## Agent rules

See [`AGENTS.md`](AGENTS.md) for the blog post workflow, marimo notebook rules, and build checks that AI agents follow in this repository.

Posts can declare AI involvement in an `ai_usage` front matter block. The file [`data/ai_usage.yaml`](data/ai_usage.yaml) defines four fields: `prose`, optional `code`, optional `assets`, and optional `note`. Allowed levels are `none`, `assisted`, `co-authored`, and `generated` (plus `n/a` or omission for `code` and `assets`).

- Report AI involvement accurately in `ai_usage` when an AI tool helps write a post.
- Do not invent `ai_usage` values for posts you did not write without author confirmation.
- Human contributors own Sjmelck's editorial AI rules. AI agents must not author editorial policy pages on AI usage.

## Contributing

If you'd like to contribute, please fork the repository and use a feature
branch. Pull requests are warmly welcome.

[//]: # (## Links)

[//]: # ()
[//]: # (Even though this information can be found inside the project on machine-readable)

[//]: # (format like in a .json file, it's good to include a summary of most useful)

[//]: # (links to humans using your project. You can include links like:)

[//]: # ()
[//]: # (- Project homepage: https://your.github.com/awesome-project/)

[//]: # (- Repository: https://github.com/your/awesome-project/)

[//]: # (- Issue tracker: https://github.com/your/awesome-project/issues)

[//]: # (  - In case of sensitive bugs like security vulnerabilities, please contact)

[//]: # (    my@email.com directly instead of using issue tracker. We value your effort)

[//]: # (    to improve the security and privacy of this project!)

[//]: # (- Related projects:)

[//]: # (  - Your other project: https://github.com/your/other-project/)

[//]: # (  - Someone else's project: https://github.com/someones/awesome-project/)


## Licensing

The code in this project is licensed under MIT license.

<!-- End section: Overview -->
