# Contributing

Follow [development setup and validation](docs/development.md). Start with
affected tests. Tests must not contact live schedulers.
For changes to a [modeled workflow](formal/README.md), review its safety
rules and add a regression test for the corresponding implementation path.

Scientific commands, metrics and success criteria are project-owned.

Maintain [current documentation](docs/README.md) alongside behavior changes;
[automatic checks](docs/development.md#file-length-and-documentation) refuse what they can detect.
Use one primary page per concept; remove obsolete instructions and label known
limitations. Keep credentials and deployment evidence outside Git.
